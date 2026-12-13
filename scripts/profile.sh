#!/usr/bin/env bash
# Nsight profiling recipes. Reports go to profiles/. Open .ncu-rep files in the
# Nsight Compute GUI and .nsys-rep files in the Nsight Systems GUI (both free).
#
#   scripts/profile.sh check       # run FIRST: are GPU performance counters allowed on this server?
#   scripts/profile.sh bs          # ncu on the AoS and SoA kernels
#   scripts/profile.sh mc          # ncu on RNG init (XORWOW and Philox) and the MC kernel
#   scripts/profile.sh asian       # ncu on on-the-fly, time-major and path-major kernels
#   scripts/profile.sh timeline    # nsys: PCIe copies vs kernel time, pageable vs pinned
#
# Tip: pick an idle GPU first (nvidia-smi), e.g.  export CUDA_VISIBLE_DEVICES=1
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p profiles
NCU="ncu --set full -f"

case "${1:-}" in
  check)
    # If this prints ERR_NVGPUCTRPERM, ask the sysadmin to allow profiling
    # (NVreg_RestrictProfilingToAdminUsers=0) or to run ncu for you.
    ncu --metrics sm__cycles_elapsed.avg -k regex:bs_soa -c 1 ./pricer bs n=65536
    ;;
  bs)
    $NCU -k regex:bs_aos -c 1 -o profiles/bs_aos ./pricer bs n=4194304
    $NCU -k regex:bs_soa -c 1 -o profiles/bs_soa ./pricer bs n=4194304
    echo "Compare: Memory Workload Analysis (DRAM throughput, sectors/request, L1 hit rate)"
    ;;
  mc)
    $NCU -k regex:rng_init -c 1 -o profiles/rng_xorwow ./pricer mc_eu rng=xorwow paths=16777216
    $NCU -k regex:rng_init -c 1 -o profiles/rng_philox ./pricer mc_eu rng=philox paths=16777216
    $NCU -k regex:mc_european -c 1 -o profiles/mc_eu_fp32 ./pricer mc_eu paths=16777216
    $NCU -k regex:mc_european -c 1 -o profiles/mc_eu_fp64 ./pricer mc_eu fp=64 paths=16777216
    echo "Compare: Compute Workload Analysis (FP32 vs FP64 pipe), Warp State Statistics"
    ;;
  asian)
    $NCU -k regex:mc_asian_onthefly -c 1 -o profiles/asian_fly ./pricer mc_asian stored=none
    $NCU -k regex:gen_paths -c 1 -o profiles/asian_gen_time ./pricer mc_asian stored=time
    $NCU -k regex:gen_paths -c 1 -o profiles/asian_gen_path ./pricer mc_asian stored=path
    echo "Compare time- vs path-major: DRAM throughput, L2 hit rate, sectors per request"
    ;;
  timeline)
    nsys profile --stats=true -f true -o profiles/timeline_pageable ./pricer bs n=16777216
    nsys profile --stats=true -f true -o profiles/timeline_pinned ./pricer bs n=16777216 pinned=1
    echo "Look at cuda_gpu_mem_time_sum vs cuda_gpu_kern_sum in the stats output"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
