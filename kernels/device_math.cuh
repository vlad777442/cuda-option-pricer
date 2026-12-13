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
// Reductions. Write these yourself. Be able to write them from memory: they
// are the most likely CUDA live-coding question.
// ---------------------------------------------------------------------------

// Sums v across the 32 lanes of a warp. Afterwards, lane 0 holds the warp's total.
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
  // TODO(you): five steps of __shfl_down_sync(0xffffffff, v, offset), offset = 16, 8, 4, 2, 1.
  //   Be ready to explain: no shared memory or __syncthreads needed inside a warp,
  //   and what the mask means.
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Sums v across the whole block. The result is valid in threadIdx.x == 0 only.
// Assumes blockDim.x is a multiple of 32 and at most 1024.
template <typename T>
__device__ __forceinline__ T block_reduce_sum(T v) {
  // TODO(you):
  //   1. v = warp_reduce_sum(v)
  //   2. lane 0 of each warp writes its total to  __shared__ T partial[32]  (index = warp id)
  //   3. __syncthreads()
  //   4. warp 0 loads partial[lane] (0 if lane >= number of warps) and calls warp_reduce_sum again
  //   Watch out: if this function is called twice in a row, the second call reuses `partial`.
  //   You need a __syncthreads() so the first call's readers finish before it is overwritten.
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
