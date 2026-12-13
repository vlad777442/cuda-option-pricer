#pragma once
// Precision-generic device helpers, so each kernel is written once and
// instantiated for float and double.
#include <curand_kernel.h>

__device__ __forceinline__ float d_exp(float x) { return expf(x); }
__device__ __forceinline__ double d_exp(double x) { return exp(x); }
__device__ __forceinline__ float d_log(float x) { return logf(x); }
__device__ __forceinline__ double d_log(double x) { return log(x); }
__device__ __forceinline__ float d_sqrt(float x) { return sqrtf(x); }
__device__ __forceinline__ double d_sqrt(double x) { return sqrt(x); }
__device__ __forceinline__ float d_max(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double d_max(double a, double b) { return fmax(a, b); }
// Standard normal CDF. CUDA has these built in.
__device__ __forceinline__ float d_normcdf(float x) { return normcdff(x); }
__device__ __forceinline__ double d_normcdf(double x) { return normcdf(x); }

// One N(0,1) draw in the requested precision, from any cuRAND state type.
//   float  -> curand_normal
//   double -> curand_normal_double
// Possible optimization: Philox can produce 4 normals per call (curand_normal4).
template <typename Real>
struct Normal;
template <>
struct Normal<float> {
  template <class State>
  __device__ static float draw(State* s) { return curand_normal(s); }
};
template <>
struct Normal<double> {
  template <class State>
  __device__ static double draw(State* s) { return curand_normal_double(s); }
};

// ---------------------------------------------------------------------------
// Reductions. Every Monte Carlo kernel ends with a per-thread partial sum; these
// combine them so that only one atomicAdd per block reaches global memory.
// ---------------------------------------------------------------------------

// Sums v across the 32 lanes of a warp. Afterwards, lane 0 holds the warp's total.
// Five shuffle steps (offset 16, 8, 4, 2, 1) move values register to register, so no
// shared memory or __syncthreads is needed. The full mask means all 32 lanes take part.
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Sums v across the whole block. The result is valid in threadIdx.x == 0 only.
// Assumes blockDim.x is a multiple of 32 and at most 1024.
//   1. Each warp reduces its values; lane 0 writes the warp total to partial[warp].
//   2. Warp 0 reduces the (at most 32) warp totals.
// The first __syncthreads() makes back-to-back calls safe: the kernels call this 2-4 times
// in a row, and `partial` must not be overwritten while warp 0 is still reading it.
template <typename T>
__device__ __forceinline__ T block_reduce_sum(T v) {
  __shared__ T partial[32];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;

  v = warp_reduce_sum(v);
  __syncthreads();
  if (lane == 0) {
    partial[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    v = (threadIdx.x < nwarps) ? partial[lane] : 0;
    v = warp_reduce_sum(v);
  }
  return v;
}
