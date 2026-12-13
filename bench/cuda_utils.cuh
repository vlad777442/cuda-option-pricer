#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
  do {                                                                                   \
    cudaError_t e_ = (call);                                                             \
    if (e_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(e_), #call);                                       \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

// Times f() with CUDA events on the default stream and returns the median in ms.
// f() should only enqueue work (kernel launches, async copies or memsets).
// Event timing measures GPU time, not host launch overhead.
template <class F>
float time_gpu_ms(F&& f, int warmup = 3, int reps = 10) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  for (int i = 0; i < warmup; ++i) f();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> t(reps);
  for (int i = 0; i < reps; ++i) {
    CUDA_CHECK(cudaEventRecord(a));
    f();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&t[i], a, b));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return t[reps / 2];
}

// Minimal RAII device array. It remembers its device so it can free correctly in multi-GPU code.
template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t n) : n_(n) {
    CUDA_CHECK(cudaGetDevice(&dev_));
    CUDA_CHECK(cudaMalloc(&p_, bytes()));
  }
  ~DeviceBuffer() {
    if (p_) {
      int cur;
      cudaGetDevice(&cur);
      cudaSetDevice(dev_);
      cudaFree(p_);
      cudaSetDevice(cur);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() const { return p_; }
  size_t size() const { return n_; }
  size_t bytes() const { return n_ * sizeof(T); }
  void upload(const T* h) { CUDA_CHECK(cudaMemcpy(p_, h, bytes(), cudaMemcpyHostToDevice)); }
  void download(T* h) const { CUDA_CHECK(cudaMemcpy(h, p_, bytes(), cudaMemcpyDeviceToHost)); }
  void zero_async() { CUDA_CHECK(cudaMemsetAsync(p_, 0, bytes())); }

 private:
  T* p_ = nullptr;
  size_t n_ = 0;
  int dev_ = 0;
};

inline int sm_count(int dev) {
  int v = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
  return v;
}

inline void print_devices() {
  int n = 0;
  CUDA_CHECK(cudaGetDeviceCount(&n));
  for (int d = 0; d < n; ++d) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
    std::printf("GPU %d: %s | %d SMs | cc %d.%d | %.1f GB | L2 %.1f MB\n", d, prop.name,
                prop.multiProcessorCount, prop.major, prop.minor, prop.totalGlobalMem / 1e9,
                prop.l2CacheSize / 1e6);
  }
}
