// GPU option pricing engine: benchmark and validation harness.
//
//   ./pricer <experiment> [key=value ...]
//
// Experiments:
//   bs           batch Black-Scholes: CPU vs GPU AoS vs GPU SoA, bandwidth, PCIe end-to-end
//   mc_eu        Monte Carlo European call: RNG init cost, throughput, checked against Black-Scholes
//   convergence  Monte Carlo error vs number of paths (should shrink like 1/sqrt(N))
//   mc_asian     Asian call: on-the-fly vs stored paths (time-major vs path-major)
//   multi_gpu    Monte Carlo European split across GPUs: scaling vs 1 GPU
//
// Common keys:
//   fp=32|64            path math precision (default 32)
//   acc=double|real     precision of per-thread sums (default double)
//   rng=philox|xorwow   cuRAND generator (default philox)
//   block=256           threads per block
//   blocks_per_sm=16    Monte Carlo grid = SMs * blocks_per_sm
//   cpu_threads=<n>     CPU baseline threads (default: all cores)
// See README.md for the per-experiment keys.

#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "bench/cuda_utils.cuh"
#include "bench/timer_cpu.h"
#include "common/params.h"
#include "cpu/reference.h"
#include "kernels/black_scholes.cuh"
#include "kernels/device_math.cuh"
#include "kernels/mc_asian.cuh"
#include "kernels/mc_european.cuh"

// ----------------------------------------------------------------- arguments
struct Args {
  std::map<std::string, std::string> kv;
  long long get(const std::string& k, long long d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : std::stoll(it->second);
  }
  double getf(const std::string& k, double d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : std::stod(it->second);
  }
  std::string gets(const std::string& k, const std::string& d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
};

template <typename T> const char* tname();
template <> const char* tname<float>() { return "fp32"; }
template <> const char* tname<double>() { return "fp64"; }
template <> const char* tname<curandStatePhilox4_32_10_t>() { return "Philox4_32_10"; }
template <> const char* tname<curandStateXORWOW_t>() { return "XORWOW"; }

static int default_cpu_threads() {
  unsigned n = std::thread::hardware_concurrency();
  return n ? (int)n : 4;
}

// Worst-case relative error; NaN counts as a failure.
static void track_err(double& worst, double gpu, double ref) {
  const double e = std::fabs(gpu - ref) / std::max(1.0, std::fabs(ref));
  if (std::isnan(e) || e > worst) worst = e;
}
static const char* verdict(bool ok) { return ok ? "PASS" : "FAIL"; }

// Monte Carlo agreement: |a - b| measured in combined standard errors.
static double z_score(const cpu::MCResult& a, double b, double b_se = 0.0) {
  const double se = std::sqrt(a.std_error * a.std_error + b_se * b_se);
  return se > 0 ? (a.price - b) / se : INFINITY;
}

// ============================================================ Black-Scholes
template <typename Real>
void run_bs(const Args& a) {
  const size_t n = (size_t)a.get("n", 1 << 24);
  const int block = (int)a.get("block", 256);
  const int cpu_threads = (int)a.get("cpu_threads", default_cpu_threads());
  const double peak = a.getf("peak_gbps", 640.0);  // RTX A4500: ~640 GB/s GDDR6
  const bool pinned = a.get("pinned", 0) != 0;
  std::printf("== Black-Scholes batch | n=%zu | %s | block=%d ==\n", n, tname<Real>(), block);

  HostBatch<Real> h = make_batch<Real>(n);
  std::vector<OptionAoS<Real>> h_aos = to_aos(h);

  std::vector<Real> ref_call, ref_put;
  const double t_cpu1 = time_cpu_ms([&] { cpu::bs_batch(h, ref_call, ref_put, 1); }, 0, 1);
  const double t_cpuN =
      time_cpu_ms([&] { cpu::bs_batch(h, ref_call, ref_put, cpu_threads); }, 1, 3);

  DeviceBuffer<OptionAoS<Real>> d_in(n);
  DeviceBuffer<ResultAoS<Real>> d_out(n);
  d_in.upload(h_aos.data());
  DeviceBuffer<Real> dS(n), dK(n), dT(n), dr(n), dv(n), dcall(n), dput(n);
  dS.upload(h.S.data());
  dK.upload(h.K.data());
  dT.upload(h.T.data());
  dr.upload(h.r.data());
  dv.upload(h.sigma.data());
  d_out.zero_async();
  dcall.zero_async();
  dput.zero_async();

  const int grid = (int)((n + block - 1) / block);
  const int ni = (int)n;
  const float t_aos = time_gpu_ms(
      [&] { bs_aos_kernel<Real><<<grid, block>>>(d_in.get(), d_out.get(), ni); });
  const float t_soa = time_gpu_ms([&] {
    bs_soa_kernel<Real><<<grid, block>>>(dS.get(), dK.get(), dT.get(), dr.get(), dv.get(),
                                         dcall.get(), dput.get(), ni);
  });

  // End to end: upload inputs, run the kernel, download results. This is what nsys shows.
  std::vector<Real> g_call(n), g_put(n);
  std::vector<std::pair<void*, size_t>> host_bufs = {
      {h.S.data(), n * sizeof(Real)},     {h.K.data(), n * sizeof(Real)},
      {h.T.data(), n * sizeof(Real)},     {h.r.data(), n * sizeof(Real)},
      {h.sigma.data(), n * sizeof(Real)}, {g_call.data(), n * sizeof(Real)},
      {g_put.data(), n * sizeof(Real)}};
  if (pinned)  // page-lock the existing host vectors so copies can use full PCIe bandwidth
    for (auto& b : host_bufs) CUDA_CHECK(cudaHostRegister(b.first, b.second, cudaHostRegisterDefault));
  const float t_e2e = time_gpu_ms(
      [&] {
        dS.upload(h.S.data());
        dK.upload(h.K.data());
        dT.upload(h.T.data());
        dr.upload(h.r.data());
        dv.upload(h.sigma.data());
        bs_soa_kernel<Real><<<grid, block>>>(dS.get(), dK.get(), dT.get(), dr.get(), dv.get(),
                                             dcall.get(), dput.get(), ni);
        dcall.download(g_call.data());
        dput.download(g_put.data());
      },
      1, 3);
  if (pinned)
    for (auto& b : host_bufs) CUDA_CHECK(cudaHostUnregister(b.first));

  // Validation
  std::vector<ResultAoS<Real>> g_aos(n);
  d_out.download(g_aos.data());
  double e_aos = 0, e_soa = 0;
  for (size_t i = 0; i < n; ++i) {
    track_err(e_aos, g_aos[i].call, ref_call[i]);
    track_err(e_aos, g_aos[i].put, ref_put[i]);
    track_err(e_soa, g_call[i], ref_call[i]);
    track_err(e_soa, g_put[i], ref_put[i]);
  }
  const double tol = sizeof(Real) == 4 ? 1e-3 : 1e-9;

  const double bytes = double(n) * 7 * sizeof(Real);  // 5 inputs + 2 outputs per option
  auto gbps = [&](double ms) { return bytes / (ms * 1e6); };
  std::printf("CPU  1 thread         %10.3f ms\n", t_cpu1);
  std::printf("CPU %2d threads        %10.3f ms\n", cpu_threads, t_cpuN);
  std::printf("GPU AoS kernel        %10.3f ms  %7.1f GB/s (%5.1f%% of %.0f)  max rel err %.2e %s\n",
              t_aos, gbps(t_aos), 100 * gbps(t_aos) / peak, peak, e_aos, verdict(e_aos < tol));
  std::printf("GPU SoA kernel        %10.3f ms  %7.1f GB/s (%5.1f%% of %.0f)  max rel err %.2e %s\n",
              t_soa, gbps(t_soa), 100 * gbps(t_soa) / peak, peak, e_soa, verdict(e_soa < tol));
  std::printf("GPU SoA end-to-end    %10.3f ms  (H2D + kernel + D2H, %s host memory)\n", t_e2e,
              pinned ? "pinned" : "pageable");
  std::printf("Speedup SoA kernel vs CPU %d threads: %.1fx | end-to-end: %.1fx\n", cpu_threads,
              t_cpuN / t_soa, t_cpuN / t_e2e);
}

// ===================================================== Monte Carlo European
// Owns the RNG states and accumulators for one GPU; reusable for multi-GPU runs.
template <typename Real, typename Acc, typename State>
struct MCEuropeanGPU {
  int grid, block, nthreads, ppt;
  uint64_t total;
  std::unique_ptr<DeviceBuffer<State>> states;
  std::unique_ptr<DeviceBuffer<double>> acc;

  MCEuropeanGPU(uint64_t paths, int grid_, int block_) : grid(grid_), block(block_) {
    nthreads = grid * block;
    ppt = (int)((paths + nthreads - 1) / nthreads);
    total = (uint64_t)nthreads * ppt;
    states.reset(new DeviceBuffer<State>(nthreads));
    acc.reset(new DeviceBuffer<double>(2));
  }
  void init_rng(unsigned long long seed, unsigned long long subseq_offset = 0) {
    rng_init_kernel<State><<<grid, block>>>(states->get(), seed, subseq_offset, nthreads);
    CUDA_CHECK(cudaGetLastError());
  }
  void launch(const MCParams<Real>& p) {
    acc->zero_async();
    mc_european_kernel<Real, Acc, State>
        <<<grid, block>>>(p, states->get(), ppt, acc->get(), acc->get() + 1);
  }
  void sums(double& s, double& s2) const {
    double h[2];
    acc->download(h);
    s = h[0];
    s2 = h[1];
  }
  cpu::MCResult result(const MCParams<Real>& p) const {
    double s, s2;
    sums(s, s2);
    return cpu::finish(s, s2, total, (double)p.r, (double)p.T);
  }
};

static int mc_grid(const Args& a, int dev = 0) {
  return (int)a.get("grid", (long long)sm_count(dev) * a.get("blocks_per_sm", 16));
}

template <typename Real, typename Acc, typename State>
void run_mc_eu(const Args& a) {
  const uint64_t paths = (uint64_t)a.get("paths", 1ll << 26);
  const int block = (int)a.get("block", 256);
  const int grid = mc_grid(a);
  const int cpu_threads = (int)a.get("cpu_threads", default_cpu_threads());
  const uint64_t cpu_paths = (uint64_t)a.get("cpu_paths", 1ll << 24);
  const auto p = default_params<Real>(1);

  MCEuropeanGPU<Real, Acc, State> mc(paths, grid, block);
  std::printf("== MC European | %llu paths (%d threads x %d) | math %s | acc %s | RNG %s ==\n",
              (unsigned long long)mc.total, mc.nthreads, mc.ppt, tname<Real>(), tname<Acc>(),
              tname<State>());

  const float t_init = time_gpu_ms([&] { mc.init_rng(1234); }, 1, 3);
  const float t_run = time_gpu_ms([&] { mc.launch(p); }, 2, 5);
  const auto r = mc.result(p);

  double bs_call, bs_put;
  cpu::bs_price(100, 100, 1, 0.05, 0.2, bs_call, bs_put);
  const double z = z_score(r, bs_call);

  const auto pd = default_params<double>(1);
  cpu::MCResult rc;
  const double t_cpu = time_cpu_ms([&] { rc = cpu::mc_european(pd, cpu_paths, cpu_threads); }, 0, 1);
  const double gpu_rate = mc.total / (t_run * 1e-3), cpu_rate = cpu_paths / (t_cpu * 1e-3);

  std::printf("RNG init              %10.3f ms\n", t_init);
  std::printf("MC kernel             %10.3f ms  %.3e paths/s\n", t_run, gpu_rate);
  std::printf("GPU price             %.6f +/- %.6f  (Black-Scholes %.6f, z = %+.2f) %s\n", r.price,
              r.std_error, bs_call, z, verdict(std::fabs(z) < 4));
  std::printf("CPU %2d threads        %10.3f ms  %.3e paths/s  (price %.6f +/- %.6f)\n",
              cpu_threads, t_cpu, cpu_rate, rc.price, rc.std_error);
  std::printf("Speedup (paths/s) vs CPU %d threads: %.1fx\n", cpu_threads, gpu_rate / cpu_rate);
}

template <typename Real, typename Acc, typename State>
void run_convergence(const Args& a) {
  const int block = (int)a.get("block", 256);
  const int kmin = (int)a.get("kmin", 12), kmax = (int)a.get("kmax", 28);
  const auto p = default_params<Real>(1);
  double bs_call, bs_put;
  cpu::bs_price(100, 100, 1, 0.05, 0.2, bs_call, bs_put);
  std::printf("== MC convergence | math %s | acc %s | RNG %s | Black-Scholes %.6f ==\n",
              tname<Real>(), tname<Acc>(), tname<State>(), bs_call);
  std::printf("%12s %12s %12s %12s %8s\n", "paths", "price", "|error|", "std_error", "err/se");
  for (int k = kmin; k <= kmax; k += 2) {
    const uint64_t paths = 1ull << k;
    const int grid = (int)std::min<uint64_t>(mc_grid(a), (paths + block - 1) / block);
    MCEuropeanGPU<Real, Acc, State> mc(paths, grid, block);
    mc.init_rng(1000 + k);
    mc.launch(p);
    CUDA_CHECK(cudaGetLastError());
    const auto r = mc.result(p);
    std::printf("%12llu %12.6f %12.3e %12.3e %8.2f\n", (unsigned long long)r.paths, r.price,
                std::fabs(r.price - bs_call), r.std_error, std::fabs(r.price - bs_call) / r.std_error);
  }
  std::printf("std_error should drop ~2x for every 4x more paths (1/sqrt(N)).\n");
}

// ========================================================= Monte Carlo Asian
template <typename Real, typename Acc, typename State, bool TimeMajor>
void run_stored(const MCParams<Real>& p, int npaths, int block, double cpu_price, double cpu_se) {
  const int grid = (npaths + block - 1) / block;
  DeviceBuffer<State> st(npaths);
  DeviceBuffer<Real> d_paths((size_t)npaths * p.steps);
  DeviceBuffer<double> acc(2);
  rng_init_kernel<State><<<grid, block>>>(st.get(), 99, 0, npaths);
  CUDA_CHECK(cudaGetLastError());

  const float t_gen = time_gpu_ms(
      [&] { gen_paths_kernel<Real, State, TimeMajor><<<grid, block>>>(p, st.get(), d_paths.get(), npaths); },
      1, 5);
  const float t_pay = time_gpu_ms(
      [&] {
        acc.zero_async();
        asian_payoff_kernel<Real, Acc, TimeMajor>
            <<<grid, block>>>(p, d_paths.get(), npaths, acc.get(), acc.get() + 1);
      },
      1, 5);
  double h[2];
  acc.download(h);
  const auto r = cpu::finish(h[0], h[1], (uint64_t)npaths, p.r, p.T);
  const double z = z_score(r, cpu_price, cpu_se);
  const double gb = (double)npaths * p.steps * sizeof(Real) / 1e9;
  std::printf("Stored, %s  gen %9.3f ms (%6.1f GB/s write) + payoff %9.3f ms (%6.1f GB/s read) = %9.3f ms"
              "  price %.5f +/- %.5f  z vs CPU %+.2f %s\n",
              TimeMajor ? "time-major" : "path-major", t_gen, gb / (t_gen * 1e-3), t_pay,
              gb / (t_pay * 1e-3), t_gen + t_pay, r.price, r.std_error, z, verdict(std::fabs(z) < 4));
}

template <typename Real, typename Acc, typename State>
void run_mc_asian(const Args& a) {
  const int steps = (int)a.get("steps", 252);
  const uint64_t paths = (uint64_t)a.get("paths", 1ll << 20);
  const int block = (int)a.get("block", 256);
  const int cpu_threads = (int)a.get("cpu_threads", default_cpu_threads());
  const uint64_t cpu_paths = (uint64_t)a.get("cpu_paths", 1ll << 18);
  const std::string stored = a.gets("stored", "both");  // both|time|path|none
  const auto p = default_params<Real>(steps);
  const auto pd = default_params<double>(steps);

  std::printf("== MC Asian | %llu paths x %d steps | math %s | acc %s | RNG %s ==\n",
              (unsigned long long)paths, steps, tname<Real>(), tname<Acc>(), tname<State>());

  // CPU reference (arithmetic has no closed form, so the CPU Monte Carlo is the reference)
  cpu::AsianResult rc;
  const double t_cpu = time_cpu_ms([&] { rc = cpu::mc_asian(pd, cpu_paths, cpu_threads); }, 0, 1);
  const double geo_exact = cpu::geometric_asian_call(pd);
  std::printf("CPU %2d threads  %10.3f ms for %llu paths | arith %.5f +/- %.5f | geo %.5f (exact %.5f)\n",
              cpu_threads, t_cpu, (unsigned long long)cpu_paths, rc.arith.price, rc.arith.std_error,
              rc.geo.price, geo_exact);

  // Design A: on the fly
  {
    const int grid = (int)std::min<uint64_t>(mc_grid(a), (paths + block - 1) / block);
    const int nthreads = grid * block;
    const int ppt = (int)((paths + nthreads - 1) / nthreads);
    const uint64_t total = (uint64_t)nthreads * ppt;
    DeviceBuffer<State> st(nthreads);
    DeviceBuffer<double> acc(4);
    rng_init_kernel<State><<<grid, block>>>(st.get(), 77, 0, nthreads);
    CUDA_CHECK(cudaGetLastError());
    const float t = time_gpu_ms(
        [&] {
          acc.zero_async();
          mc_asian_onthefly_kernel<Real, Acc, State><<<grid, block>>>(
              p, st.get(), ppt, acc.get(), acc.get() + 1, acc.get() + 2, acc.get() + 3);
        },
        1, 5);
    double h[4];
    acc.download(h);
    const auto ra = cpu::finish(h[0], h[1], total, p.r, p.T);
    const auto rg = cpu::finish(h[2], h[3], total, p.r, p.T);
    const double za = z_score(ra, rc.arith.price, rc.arith.std_error), zg = z_score(rg, geo_exact);
    const double cpu_rate = cpu_paths / (t_cpu * 1e-3), gpu_rate = total / (t * 1e-3);
    std::printf("On-the-fly      %10.3f ms for %llu paths (%.3e paths/s, %.1fx CPU)\n", t,
                (unsigned long long)total, gpu_rate, gpu_rate / cpu_rate);
    std::printf("  arith %.5f +/- %.5f  z vs CPU   %+.2f %s\n", ra.price, ra.std_error, za,
                verdict(std::fabs(za) < 4));
    std::printf("  geo   %.5f +/- %.5f  z vs exact %+.2f %s\n", rg.price, rg.std_error, zg,
                verdict(std::fabs(zg) < 4));
  }

  // Design B: stored paths
  const double gb = (double)paths * steps * sizeof(Real) / 1e9;
  if (stored != "none") std::printf("Stored path matrix: %.2f GB\n", gb);
  if (stored == "both" || stored == "time")
    run_stored<Real, Acc, State, true>(p, (int)paths, block, rc.arith.price, rc.arith.std_error);
  if (stored == "both" || stored == "path")
    run_stored<Real, Acc, State, false>(p, (int)paths, block, rc.arith.price, rc.arith.std_error);
}

// ================================================================ Multi-GPU
template <typename Real, typename Acc, typename State>
void run_multi_gpu(const Args& a) {
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  const int use = (int)std::min<long long>(ndev, a.get("gpus", ndev));
  const uint64_t paths = (uint64_t)a.get("paths", 1ll << 28);
  const int block = (int)a.get("block", 256);
  const auto p = default_params<Real>(1);
  std::printf("== Multi-GPU MC European | %llu paths | %d of %d GPUs | %s / %s ==\n",
              (unsigned long long)paths, use, ndev, tname<Real>(), tname<State>());

  // Runs the same total number of paths on the first `ngpu` GPUs. Returns {median ms, result}.
  auto run = [&](int ngpu) {
    std::vector<std::unique_ptr<MCEuropeanGPU<Real, Acc, State>>> mcs;
    unsigned long long offset = 0;
    for (int d = 0; d < ngpu; ++d) {
      CUDA_CHECK(cudaSetDevice(d));
      mcs.emplace_back(new MCEuropeanGPU<Real, Acc, State>(paths / ngpu, mc_grid(a, d), block));
      mcs.back()->init_rng(1234, offset);  // non-overlapping subsequences across GPUs
      offset += mcs.back()->nthreads;
    }
    auto once = [&] {
      for (int d = 0; d < ngpu; ++d) {  // launches are async, so all GPUs run concurrently
        CUDA_CHECK(cudaSetDevice(d));
        mcs[d]->launch(p);
      }
      for (int d = 0; d < ngpu; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaDeviceSynchronize());
      }
    };
    const double ms = time_cpu_ms(once, 2, 5);  // wall clock spanning all devices
    double s = 0, s2 = 0;
    uint64_t total = 0;
    for (int d = 0; d < ngpu; ++d) {
      CUDA_CHECK(cudaSetDevice(d));
      double a1, a2;
      mcs[d]->sums(a1, a2);
      s += a1;
      s2 += a2;
      total += mcs[d]->total;
    }
    CUDA_CHECK(cudaSetDevice(0));
    return std::make_pair(ms, cpu::finish(s, s2, total, p.r, p.T));
  };

  double bs_call, bs_put;
  cpu::bs_price(100, 100, 1, 0.05, 0.2, bs_call, bs_put);
  const auto one = run(1);
  std::printf("1 GPU   %10.3f ms  price %.6f +/- %.6f\n", one.first, one.second.price,
              one.second.std_error);
  if (use > 1) {
    const auto many = run(use);
    const double z = z_score(many.second, bs_call);
    std::printf("%d GPUs  %10.3f ms  price %.6f +/- %.6f  z %+.2f %s\n", use, many.first,
                many.second.price, many.second.std_error, z, verdict(std::fabs(z) < 4));
    std::printf("Speedup %.2fx  (parallel efficiency %.0f%%)\n", one.first / many.first,
                100 * one.first / (many.first * use));
  }
}

// ================================================================= dispatch
template <typename Real, typename Acc, typename State>
int dispatch(const std::string& e, const Args& a) {
  if (e == "mc_eu") run_mc_eu<Real, Acc, State>(a);
  else if (e == "convergence") run_convergence<Real, Acc, State>(a);
  else if (e == "mc_asian") run_mc_asian<Real, Acc, State>(a);
  else if (e == "multi_gpu") run_multi_gpu<Real, Acc, State>(a);
  else {
    std::fprintf(stderr, "unknown experiment '%s'\n", e.c_str());
    return 1;
  }
  return 0;
}
template <typename Real, typename Acc>
int pick_rng(const std::string& e, const Args& a) {
  return a.gets("rng", "philox") == "xorwow" ? dispatch<Real, Acc, curandStateXORWOW_t>(e, a)
                                             : dispatch<Real, Acc, curandStatePhilox4_32_10_t>(e, a);
}
template <typename Real>
int pick_acc(const std::string& e, const Args& a) {
  return a.gets("acc", "double") == "real" ? pick_rng<Real, Real>(e, a) : pick_rng<Real, double>(e, a);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <bs|mc_eu|convergence|mc_asian|multi_gpu> [key=value ...]\n",
                 argv[0]);
    return 1;
  }
  const std::string e = argv[1];
  Args a;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    const auto eq = s.find('=');
    if (eq == std::string::npos) {
      std::fprintf(stderr, "bad argument '%s' (expected key=value)\n", s.c_str());
      return 1;
    }
    a.kv[s.substr(0, eq)] = s.substr(eq + 1);
  }
  print_devices();
  const bool fp64 = a.get("fp", 32) == 64;
  if (e == "bs") {
    fp64 ? run_bs<double>(a) : run_bs<float>(a);
    return 0;
  }
  return fp64 ? pick_acc<double>(e, a) : pick_acc<float>(e, a);
}
