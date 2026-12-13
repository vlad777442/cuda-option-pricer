#pragma once
// CPU reference pricers. They are the ground truth for validation and the
// baseline for every speedup you report. Everything is computed in double.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#include "../common/params.h"

namespace cpu {

inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

// Closed-form Black-Scholes for a European call and put.
inline void bs_price(double S, double K, double T, double r, double v, double& call, double& put) {
  const double sqT = std::sqrt(T);
  const double d1 = (std::log(S / K) + (r + 0.5 * v * v) * T) / (v * sqT);
  const double d2 = d1 - v * sqT;
  const double disc = std::exp(-r * T);
  call = S * norm_cdf(d1) - K * disc * norm_cdf(d2);
  put = K * disc * norm_cdf(-d2) - S * norm_cdf(-d1);
}

// Splits [0, n) into contiguous chunks and runs f(begin, end, thread_index) on each.
template <class F>
void parallel_for(size_t n, int nthreads, F f) {
  nthreads = std::max(1, nthreads);
  const size_t chunk = (n + nthreads - 1) / nthreads;
  std::vector<std::thread> ts;
  for (int t = 0; t < nthreads; ++t) {
    const size_t b = t * chunk, e = std::min(n, b + chunk);
    if (b >= e) break;
    ts.emplace_back(f, b, e, t);
  }
  for (auto& th : ts) th.join();
}

template <typename Real>
void bs_batch(const HostBatch<Real>& in, std::vector<Real>& call, std::vector<Real>& put,
              int nthreads) {
  const size_t n = in.size();
  call.resize(n);
  put.resize(n);
  parallel_for(n, nthreads, [&](size_t b, size_t e, int) {
    for (size_t i = b; i < e; ++i) {
      double c, p;
      bs_price(in.S[i], in.K[i], in.T[i], in.r[i], in.sigma[i], c, p);
      call[i] = Real(c);
      put[i] = Real(p);
    }
  });
}

struct MCResult {
  double price = 0;      // discounted mean payoff
  double std_error = 0;  // discounted standard error of the mean
  uint64_t paths = 0;
};

// Turns payoff sums into a discounted price and a standard error.
inline MCResult finish(double sum, double sumsq, uint64_t n, double r, double T) {
  const double mean = sum / double(n);
  const double var = std::max(0.0, sumsq / double(n) - mean * mean);
  const double disc = std::exp(-r * T);
  return {disc * mean, disc * std::sqrt(var / double(n)), n};
}

// Monte Carlo European call. One normal draw per path:
//   S_T = S0 * exp((r - sigma^2/2) T + sigma sqrt(T) Z)
inline MCResult mc_european(const MCParams<double>& p, uint64_t npaths, int nthreads,
                            uint64_t seed = 1) {
  nthreads = std::max(1, nthreads);
  std::vector<double> s(nthreads, 0.0), s2(nthreads, 0.0);
  const double drift = (p.r - 0.5 * p.sigma * p.sigma) * p.T;
  const double vol = p.sigma * std::sqrt(p.T);
  parallel_for(npaths, nthreads, [&](size_t b, size_t e, int t) {
    std::mt19937_64 g(seed + 7919ull * t);
    std::normal_distribution<double> z;
    double a = 0, a2 = 0;
    for (size_t i = b; i < e; ++i) {
      const double pay = std::max(p.S0 * std::exp(drift + vol * z(g)) - p.K, 0.0);
      a += pay;
      a2 += pay * pay;
    }
    s[t] = a;
    s2[t] = a2;
  });
  double sum = 0, sumsq = 0;
  for (int t = 0; t < nthreads; ++t) sum += s[t], sumsq += s2[t];
  return finish(sum, sumsq, npaths, p.r, p.T);
}

struct AsianResult {
  MCResult arith;  // arithmetic-average Asian call (no closed form)
  MCResult geo;    // geometric-average Asian call (closed form below)
};

// Monte Carlo Asian call with p.steps equally spaced monitoring dates t_i = i*T/steps, i = 1..steps.
inline AsianResult mc_asian(const MCParams<double>& p, uint64_t npaths, int nthreads,
                            uint64_t seed = 1) {
  nthreads = std::max(1, nthreads);
  std::vector<double> sa(nthreads, 0), sa2(nthreads, 0), sg(nthreads, 0), sg2(nthreads, 0);
  const double dt = p.T / p.steps;
  const double drift = (p.r - 0.5 * p.sigma * p.sigma) * dt;
  const double vol = p.sigma * std::sqrt(dt);
  const double logS0 = std::log(p.S0);
  parallel_for(npaths, nthreads, [&](size_t b, size_t e, int t) {
    std::mt19937_64 g(seed + 104729ull * t);
    std::normal_distribution<double> z;
    double a = 0, a2 = 0, gg = 0, gg2 = 0;
    for (size_t i = b; i < e; ++i) {
      double logS = logS0, sumS = 0, sumLog = 0;
      for (int k = 0; k < p.steps; ++k) {
        logS += drift + vol * z(g);
        sumS += std::exp(logS);
        sumLog += logS;
      }
      const double payA = std::max(sumS / p.steps - p.K, 0.0);
      const double payG = std::max(std::exp(sumLog / p.steps) - p.K, 0.0);
      a += payA;
      a2 += payA * payA;
      gg += payG;
      gg2 += payG * payG;
    }
    sa[t] = a;
    sa2[t] = a2;
    sg[t] = gg;
    sg2[t] = gg2;
  });
  double A = 0, A2 = 0, G = 0, G2 = 0;
  for (int t = 0; t < nthreads; ++t) A += sa[t], A2 += sa2[t], G += sg[t], G2 += sg2[t];
  return {finish(A, A2, npaths, p.r, p.T), finish(G, G2, npaths, p.r, p.T)};
}

// Exact price of the discretely monitored geometric-average Asian call.
// ln G is normal with
//   mean m = ln S0 + (r - sigma^2/2) T (n+1)/(2n)
//   var  v = sigma^2 T (n+1)(2n+1)/(6 n^2)
// With n = 1 this reduces to Black-Scholes.
inline double geometric_asian_call(const MCParams<double>& p) {
  const double n = p.steps;
  const double m = std::log(p.S0) + (p.r - 0.5 * p.sigma * p.sigma) * p.T * (n + 1) / (2 * n);
  const double v = p.sigma * p.sigma * p.T * (n + 1) * (2 * n + 1) / (6 * n * n);
  const double sv = std::sqrt(v);
  const double d1 = (m - std::log(p.K) + v) / sv;
  const double d2 = d1 - sv;
  return std::exp(-p.r * p.T) * (std::exp(m + 0.5 * v) * norm_cdf(d1) - p.K * norm_cdf(d2));
}

}  // namespace cpu
