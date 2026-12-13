#pragma once
#include <algorithm>
#include <chrono>
#include <vector>

// Runs f() warmup + reps times and returns the median wall time in milliseconds.
template <class F>
double time_cpu_ms(F&& f, int warmup = 1, int reps = 3) {
  for (int i = 0; i < warmup; ++i) f();
  std::vector<double> t(reps);
  for (int i = 0; i < reps; ++i) {
    const auto a = std::chrono::steady_clock::now();
    f();
    const auto b = std::chrono::steady_clock::now();
    t[i] = std::chrono::duration<double, std::milli>(b - a).count();
  }
  std::sort(t.begin(), t.end());
  return t[reps / 2];
}
