# GPU Option Pricing Engine

CUDA C++ option pricers on NVIDIA RTX A4500 GPUs:
- a batch **Black-Scholes** kernel (memory-bound)
- **Monte Carlo** pricers for European and Asian calls (compute-bound)

Every GPU result is checked against a CPU reference or a closed-form price, benchmarked
against a multithreaded CPU baseline, and profiled with Nsight Compute and Nsight Systems.

## Layout
```
common/params.h        contract parameters, AoS/SoA option batches
cpu/reference.h        CPU pricers (ground truth + baseline), geometric-Asian closed form
bench/                 CUDA-event and wall-clock timers, DeviceBuffer, CUDA_CHECK
kernels/device_math.cuh  float/double math overloads, Normal<Real>::draw, reductions (TODO)
kernels/black_scholes.cuh  AoS and SoA kernels (TODO)
kernels/mc_european.cuh    RNG init (done), MC European kernel (TODO)
kernels/mc_asian.cuh       on-the-fly, path generation, payoff kernels (TODO)
main.cu                experiments: timing, validation, reporting
scripts/profile.sh     ncu / nsys recipes
tests/cpu_test.cpp     checks the CPU references against known prices
```
Find what's left to write: `grep -rn "TODO(you)" kernels/`

## Build and run
```bash
make cpu_test && ./cpu_test          # CPU references against known values (no GPU needed)
make                                 # needs nvcc; targets sm_86 (RTX A4500)
nvidia-smi                           # pick an idle GPU
export CUDA_VISIBLE_DEVICES=0

./pricer bs                          # n=16777216 by default; fp=64, pinned=1, block=128 ...
./pricer mc_eu                       # rng=xorwow, fp=64, acc=real, paths=..., blocks_per_sm=...
./pricer convergence                 # error vs paths, 2^12 .. 2^28
./pricer mc_asian                    # steps=252 paths=1048576 stored=both|time|path|none
CUDA_VISIBLE_DEVICES=0,1 ./pricer multi_gpu   # paths=268435456
make FAST=1                          # --use_fast_math variant (re-check accuracy)
make resources                       # registers and spills per kernel
```
Every experiment prints PASS/FAIL. Until you implement a kernel, it FAILs (zeros or a wrong price).

## Order of work
1. **Saturday:** run `scripts/profile.sh check` to confirm ncu works on this server.
   Then write `bs_soa_kernel` and `bs_aos_kernel`, and pass `./pricer bs` in fp32 and fp64.
   Profile both kernels and note DRAM GB/s and sectors per request.
2. **Sunday:** write `warp_reduce_sum`, `block_reduce_sum`, `mc_european_kernel`, then
   `mc_asian_onthefly_kernel`. Run the XORWOW vs Philox and fp32 vs fp64 experiments, and `convergence`.
3. **Monday:** `gen_paths_kernel` + `asian_payoff_kernel` (time- vs path-major), `multi_gpu`,
   `scripts/profile.sh timeline`. Fill in the results table. Stop coding Monday evening.

## Results (fill these in from your own runs only)
Measured 2026-12-12 on RTX A4500 (GPU 0, idle), CUDA 12.6, 40 CPU threads. Defaults unless noted:
fp32 math, fp64 accumulator, Philox, block=256, BS n=2^24, MC European 2^26 paths.

| Experiment | Result |
|---|---|
| BS CPU, 1 thread / N threads | 1791.9 ms / 65.0 ms (40 threads) |
| BS AoS kernel | 0.775 ms, 606 GB/s, 94.7% of peak |
| BS SoA kernel | 0.775 ms, 606 GB/s, 94.7% of peak (same as AoS: L1 absorbs the AoS penalty) |
| BS end-to-end, pageable / pinned | 106.6 ms / 38.5 ms. Kernel share of total: 0.7% / 2.0% |
| BS fp64 vs fp32 kernel | 33.7 ms vs 0.775 ms (43x slower). fp64 reaches 28 GB/s (4.4% of peak): compute-bound |
| RNG init, XORWOW vs Philox | 2.23 ms / 0.052 ms (43x) |
| MC European fp32 / fp64, paths/s | 3.97e10 / 2.86e9 (1.69 ms / 23.5 ms) |
| MC European speedup vs N-thread CPU | 78x (Philox; 91x with XORWOW) vs 40 threads |
| acc=real vs acc=double (fp32 math) | 0.557 ms vs 1.695 ms (3.0x faster); price identical to 6 digits, \|z\| = 0.58 |
| Asian on-the-fly vs stored time-major vs path-major | 2.25 ms / 3.90 ms / 48.5 ms (252 steps, ~2^20 paths; path-major writes at 25 GB/s) |
| 2 GPUs vs 1 GPU | 1.71x speedup, 86% efficiency (2^28 paths) |
| `--use_fast_math` | BS and MC European: no change. Asian on-the-fly: 1.36x (2.25 → 1.65 ms). Prices change by < 1e-5 |

## Notes for the interview
- **Memory-bound vs compute-bound.** Black-Scholes moves 28 B per option for a few dozen
  FLOPs, far left of the roofline ridge. Monte Carlo does ~tens of FLOPs per random number and
  touches almost no memory.
- **PCIe.** At ~25 GB/s vs ~640 GB/s on-device, copies dominate the end-to-end Black-Scholes time.
  The GPU only wins if the data already lives there (or you overlap copies with streams).
- **FP64 on this card.** GA102 runs FP64 at about 1/64 of FP32. Data-center parts (A100/H100)
  run it at 1/2. That's why quant teams that need FP64 buy data-center GPUs, or use FP32 math
  with FP64 accumulation.
- **RNG.** Counter-based Philox can jump to any subsequence almost for free. XORWOW has to
  skip ahead, so initializing many streams is slow. Each thread gets its own subsequence, so the
  results are reproducible and the streams never overlap, including across GPUs.
- **Monte Carlo error** shrinks like 1/sqrt(N): 4x the paths for half the error.
  Variance reduction (control variates, antithetic draws) beats brute force.

## RTX A4500 reference (the program prints the actual values)
Ampere GA102, sm_86, 56 SMs, 20 GB GDDR6, ~640 GB/s, ~23.7 TFLOPS FP32, FP64 at 1/64 rate, PCIe 4.0.
