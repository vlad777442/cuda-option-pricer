#pragma once
// Monte Carlo European call:
//   S_T = S0 * exp((r - sigma^2/2) T + sigma sqrt(T) Z),  payoff = max(S_T - K, 0)
// The price is e^(-rT) * mean(payoff), and the standard error comes from the sum of squares.
#include "../common/params.h"
#include "device_math.cuh"

// Gives thread tid its own independent random stream: same seed, subsequence = offset + tid.
// It is timed separately in the XORWOW vs Philox experiment: XORWOW's curand_init has to
// skip ahead to each subsequence, which is expensive; Philox is counter-based, so jumping
// ahead costs almost nothing.
template <typename State>
__global__ void rng_init_kernel(State* states, unsigned long long seed,
                                unsigned long long subseq_offset, int n) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) curand_init(seed, subseq_offset + tid, 0, &states[tid]);
}

// Each thread simulates `paths_per_thread` paths and adds its payoff sum and
// sum of squares into d_sum / d_sumsq (2 doubles, zeroed by the host).
//
// Template parameters:
//   Real : precision of the path math (float or double)
//   Acc  : precision of the per-thread running sums. This is the mixed-precision experiment:
//          Real=float with Acc=float vs Acc=double. On the RTX A4500, FP64 runs at about 1/64
//          the rate of FP32, but the accumulation is only 2 adds per path.
//   State: curandStateXORWOW_t or curandStatePhilox4_32_10_t
template <typename Real, typename Acc, typename State>
__global__ void mc_european_kernel(MCParams<Real> p, State* states, int paths_per_thread,
                                   double* d_sum, double* d_sumsq) {
  // The host launches exactly one thread per RNG state, so no bounds check is needed
  // (and none must be added: every thread has to reach block_reduce_sum).
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  // Local copy keeps the RNG state in registers; using states[tid] directly would hit
  // global memory on every draw.
  State local = states[tid];

  const Real drift = (p.r - Real(0.5) * p.sigma * p.sigma) * p.T;
  const Real vol = p.sigma * d_sqrt(p.T);

  Acc acc = 0, acc2 = 0;
  for (int i = 0; i < paths_per_thread; ++i) {
    Real Z = Normal<Real>::draw(&local);
    Real ST = p.S0 * d_exp(drift + vol * Z);
    Real pay = d_max(ST - p.K, Real(0));
    acc += pay;
    acc2 += pay * pay;
  }
  states[tid] = local;  // the next launch continues this stream instead of replaying it

  // One atomic per block instead of one per thread: atomics on a single address serialize.
  const Acc s = block_reduce_sum(acc);
  const Acc s2 = block_reduce_sum(acc2);
  if (threadIdx.x == 0) {
    atomicAdd(d_sum, (double)s);
    atomicAdd(d_sumsq, (double)s2);
  }
}