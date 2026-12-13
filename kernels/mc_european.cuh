#pragma once
// Monte Carlo European call:
//   S_T = S0 * exp((r - sigma^2/2) T + sigma sqrt(T) Z),  payoff = max(S_T - K, 0)
// The price is e^(-rT) * mean(payoff), and the standard error comes from the sum of squares.
#include "../common/params.h"
#include "device_math.cuh"

// Gives thread tid its own independent random stream: same seed, subsequence = offset + tid.
// This kernel is provided. Time it on its own; XORWOW vs Philox is one of your experiments.
// (XORWOW's curand_init has to skip ahead to each subsequence, which is expensive.
// Philox is counter-based, so jumping ahead costs almost nothing.)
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
  // TODO(you):
  //   1. tid = global thread index. Copy states[tid] into a local variable so it lives in
  //      registers; working on states[tid] directly hits global memory on every draw.
  //   2. drift = (r - sigma^2/2) T and vol = sigma sqrt(T), computed once and outside the loop.
  //   3. Loop paths_per_thread times:
  //        Z = Normal<Real>::draw(&local);  ST = S0 * d_exp(drift + vol * Z);
  //        pay = d_max(ST - K, Real(0));    acc += pay;  acc2 += pay * pay;   (acc is type Acc)
  //   4. Write the local state back to states[tid] so the next launch continues the stream.
  //   5. Reduce acc and acc2 over the block with block_reduce_sum, then thread 0 calls
  //      atomicAdd(d_sum, (double)total) and atomicAdd(d_sumsq, ...).
  //      That is one atomic per block, not per thread. Be ready to explain why.
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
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
  states[tid] = local;

  const Acc s = block_reduce_sum(acc);
  const Acc s2 = block_reduce_sum(acc2);
  if (threadIdx.x == 0) {
    atomicAdd(d_sum, (double)s);
    atomicAdd(d_sumsq, (double)s2);
  }
}