#pragma once
// Monte Carlo Asian call: payoff = max(average price over p.steps dates - K, 0).
// The arithmetic average has no closed form; the geometric average does
// (cpu::geometric_asian_call), which is used to validate the GPU path math.
//
// Per step dt = T / steps:  log S += (r - sigma^2/2) dt + sigma sqrt(dt) Z
//
// Two designs to compare:
//   A. On the fly: each thread walks its path keeping running sums. Paths never touch memory.
//   B. Stored paths: one kernel writes every price to a matrix, then a second kernel reads
//      it back and computes payoffs. That is slower, but it is what Longstaff-Schwartz (American
//      options) needs, and it exposes the effect of memory layout (time- vs path-major).
#include "../common/params.h"
#include "device_math.cuh"

// Element (path, step) of the stored path matrix.
//   Time-major: idx = step * npaths + path
//     At a fixed step, consecutive threads (paths) touch consecutive addresses: coalesced.
//   Path-major: idx = path * nsteps + step
//     Consecutive threads are nsteps elements apart: each warp access touches 32 sectors.
template <bool TimeMajor>
__host__ __device__ __forceinline__ size_t path_idx(int path, int step, int npaths, int nsteps) {
  return TimeMajor ? (size_t)step * npaths + path : (size_t)path * nsteps + step;
}

// Design A. Accumulates the arithmetic payoff (sum, sumsq) and, for validation,
// the geometric payoff (geo_sum, geo_sumsq). All four are doubles zeroed by the host.
template <typename Real, typename Acc, typename State>
__global__ void mc_asian_onthefly_kernel(MCParams<Real> p, State* states, int paths_per_thread,
                                         double* d_sum, double* d_sumsq, double* d_geo_sum,
                                         double* d_geo_sumsq) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  State local = states[tid];

  const Real dt     = p.T / Real(p.steps);
  const Real drift  = (p.r - Real(0.5) * p.sigma * p.sigma) * dt;
  const Real vol    = p.sigma * d_sqrt(dt);
  const Real logS0  = d_log(p.S0);
  const Real inv_n  = Real(1) / Real(p.steps);

  Acc a = 0, a2 = 0, g = 0, g2 = 0;
  for (int i = 0; i < paths_per_thread; ++i) {
    Real logS = logS0, sumS = 0, sumLog = 0;
    for (int k = 0; k < p.steps; ++k) {
      logS   += drift + vol * Normal<Real>::draw(&local);
      sumS   += d_exp(logS);
      sumLog += logS;
    }
    const Real payA = d_max(sumS * inv_n - p.K, Real(0));
    const Real payG = d_max(d_exp(sumLog * inv_n) - p.K, Real(0));
    a += Acc(payA);  a2 += Acc(payA) * Acc(payA);
    g += Acc(payG);  g2 += Acc(payG) * Acc(payG);
  }
  states[tid] = local;

  const Acc sa = block_reduce_sum(a),  sa2 = block_reduce_sum(a2);
  const Acc sg = block_reduce_sum(g),  sg2 = block_reduce_sum(g2);
  if (threadIdx.x == 0) {
    atomicAdd(d_sum, (double)sa);     atomicAdd(d_sumsq, (double)sa2);
    atomicAdd(d_geo_sum, (double)sg); atomicAdd(d_geo_sumsq, (double)sg2);
  }
}

// Design B, step 1: one thread per path; writes all `steps` prices of its path.
template <typename Real, typename State, bool TimeMajor>
__global__ void gen_paths_kernel(MCParams<Real> p, State* states, Real* paths, int npaths) {
  const int path = blockIdx.x * blockDim.x + threadIdx.x;
  if (path >= npaths) return;                      // no block reduction here, so this is safe
  State local = states[path];

  const Real dt    = p.T / Real(p.steps);
  const Real drift = (p.r - Real(0.5) * p.sigma * p.sigma) * dt;
  const Real vol   = p.sigma * d_sqrt(dt);
  Real logS = d_log(p.S0);
  for (int k = 0; k < p.steps; ++k) {
    logS += drift + vol * Normal<Real>::draw(&local);
    paths[path_idx<TimeMajor>(path, k, npaths, p.steps)] = d_exp(logS);
  }
  states[path] = local;
}

template <typename Real, typename Acc, bool TimeMajor>
__global__ void asian_payoff_kernel(MCParams<Real> p, const Real* __restrict__ paths, int npaths,
                                    double* d_sum, double* d_sumsq) {
  const int path = blockIdx.x * blockDim.x + threadIdx.x;
  Acc pay = 0;
  if (path < npaths) {                             // out-of-range threads still reach the reduction
    Real sumS = 0;
    for (int k = 0; k < p.steps; ++k)
      sumS += paths[path_idx<TimeMajor>(path, k, npaths, p.steps)];
    pay = Acc(d_max(sumS / Real(p.steps) - p.K, Real(0)));
  }
  const Acc s  = block_reduce_sum(pay);
  const Acc s2 = block_reduce_sum(pay * pay);
  if (threadIdx.x == 0) {
    atomicAdd(d_sum, (double)s);
    atomicAdd(d_sumsq, (double)s2);
  }
}
