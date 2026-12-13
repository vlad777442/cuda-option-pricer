#pragma once
// Batch Black-Scholes: price n independent European options, one thread per option.
//
// Math (same as cpu::bs_price):
//   d1   = (ln(S/K) + (r + sigma^2/2) T) / (sigma sqrt(T))
//   d2   = d1 - sigma sqrt(T)
//   call = S N(d1) - K e^(-rT) N(d2)
//   put  = K e^(-rT) N(-d2) - S N(-d1)
//
// Per option: 5 values read, 2 written (28 B in FP32), and only a few dozen FLOPs.
// The kernel is memory-bound, so the number to report is GB/s against the GPU's peak.
#include "../common/params.h"
#include "device_math.cuh"

// Prices one option. Shared by both kernels, so they differ only in memory layout.
// Constants are written as Real(0.5) so the FP32 path never promotes to double
// (check with: cuobjdump -sass pricer | grep -c DMUL).
template <typename Real>
__device__ __forceinline__ void bs_one(const Real S, const Real K, const Real T, const Real r, const Real sigma,
                            Real& call, Real& put) {
  const Real sqT = d_sqrt(T);
  const Real vsT = sigma * sqT;
  const Real d1 = (d_log(S / K) + (r + Real(0.5) * sigma * sigma) * T) / vsT;
  const Real d2 = d1 - vsT;
  const Real disc = K * d_exp(-r * T);
  call = S * d_normcdf(d1) - disc * d_normcdf(d2);
  put = disc * d_normcdf(-d2) - S * d_normcdf(-d1);
}

// Array-of-structs version: in[i] = {S, K, T, r, sigma}, out[i] = {call, put}.
// Neighbouring threads read addresses 20 B apart (FP32), so a single load of field S is not
// coalesced. Every field of the record is used, though, and L1 absorbs most of the penalty:
// on the RTX A4500 this kernel matches the SoA one (see the results table).
template <typename Real>
__global__ void bs_aos_kernel(const OptionAoS<Real>* __restrict__ in,
                              ResultAoS<Real>* __restrict__ out, int n) {
  // Grid-stride loop: correct for any grid size.
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const OptionAoS<Real> opt = in[i];
    ResultAoS<Real> res;
    bs_one(opt.S, opt.K, opt.T, opt.r, opt.sigma, res.call, res.put);
    out[i] = res;
  }
}

// Struct-of-arrays version: one contiguous array per field.
// Thread i reads S[i], K[i], ..., so each warp-wide load is one contiguous 128 B chunk (FP32),
// which is perfectly coalesced.
template <typename Real>
__global__ void bs_soa_kernel(const Real* __restrict__ S, const Real* __restrict__ K,
                              const Real* __restrict__ T, const Real* __restrict__ r,
                              const Real* __restrict__ sigma, Real* __restrict__ call,
                              Real* __restrict__ put, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    Real c, p;
    bs_one(S[i], K[i], T[i], r[i], sigma[i], c, p);
    call[i] = c;
    put[i] = p;
  }
}
