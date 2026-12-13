#pragma once
// Shared parameter types for CPU and GPU code.
#include <cstdint>
#include <random>
#include <vector>

// One contract, used by the Monte Carlo pricers.
template <typename Real>
struct MCParams {
  Real S0;     // spot price
  Real K;      // strike
  Real r;      // risk-free rate (continuously compounded)
  Real sigma;  // volatility
  Real T;      // time to expiry in years
  int steps;   // monitoring dates for Asian options (European ignores it)
};

// Textbook contract: S0 = K = 100, r = 5%, sigma = 20%, T = 1 year.
// Black-Scholes call = 10.4506, put = 5.5735.
template <typename Real>
MCParams<Real> default_params(int steps = 1) {
  return MCParams<Real>{Real(100), Real(100), Real(0.05), Real(0.2), Real(1.0), steps};
}

// ---------------- Batch Black-Scholes layouts ----------------

// Array of structs: one record per option (20 B in FP32, 40 B in FP64).
template <typename Real>
struct OptionAoS {
  Real S, K, T, r, sigma;
};

template <typename Real>
struct ResultAoS {
  Real call, put;
};

// Struct of arrays on the host. The GPU SoA kernel gets one device array per field.
template <typename Real>
struct HostBatch {
  std::vector<Real> S, K, T, r, sigma;
  size_t size() const { return S.size(); }
};

// Random but realistic option batch.
template <typename Real>
HostBatch<Real> make_batch(size_t n, uint64_t seed = 42) {
  std::mt19937_64 g(seed);
  std::uniform_real_distribution<double> uS(50, 150), uK(50, 150), uT(0.1, 2.0), ur(0.0, 0.06),
      uv(0.1, 0.5);
  HostBatch<Real> b;
  b.S.resize(n);
  b.K.resize(n);
  b.T.resize(n);
  b.r.resize(n);
  b.sigma.resize(n);
  for (size_t i = 0; i < n; ++i) {
    b.S[i] = Real(uS(g));
    b.K[i] = Real(uK(g));
    b.T[i] = Real(uT(g));
    b.r[i] = Real(ur(g));
    b.sigma[i] = Real(uv(g));
  }
  return b;
}

template <typename Real>
std::vector<OptionAoS<Real>> to_aos(const HostBatch<Real>& b) {
  std::vector<OptionAoS<Real>> out(b.size());
  for (size_t i = 0; i < b.size(); ++i) out[i] = {b.S[i], b.K[i], b.T[i], b.r[i], b.sigma[i]};
  return out;
}
