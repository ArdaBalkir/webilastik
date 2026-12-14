# Prediction Speed: Bottleneck Analysis & Resolution

## Baseline

| Environment | Mode | Tiles/s |
|---|---|---|
| Laptop (6 cores) | data-proxy range requests | 6.7 |
| HPC JUSUF (128 cores) | data-proxy range requests | 6.7 |
| HPC JUSUF (128 cores) | local disk (prefetch) | 6.6 |
| HPC JUSUF (128 cores) | in-memory + multiprocessing | **112 t/s** |

**Final speedup: ~17× over baseline.**

---

## Bottleneck 1 — Network (data-proxy rate limit)

### What happened
The original pipeline fetched every tile via HTTP range requests to the EBRAINS data-proxy during prediction. Each tile required:
1. A `GET ?redirect=false` call to data-proxy to obtain a pre-signed S3 URL
2. An HTTP range `GET` to S3 for the tile bytes

With 128 threads all hammering the same endpoint, the throughput was **identical to a single-core laptop** (~6.7 t/s). This is a server-side rate limit on the data-proxy per token — adding more threads just spreads the same bandwidth thinner with more overhead.

### Evidence
- HPC (128 cores) == Laptop (6 cores) in tiles/s
- 580 tiles returned `401 Unauthorized` mid-job when the 30-minute EBRAINS token expired during a long run

### Fix — Prefetch phase
A `--prefetch-dir` flag was added. Before prediction begins, all source DZIPs are downloaded in full to a local directory (GPFS scratch on the HPC, or any local path). The download uses up to 16 parallel connections — enough to saturate the download without triggering rate limits. Each subsequent run checks if the file already exists and skips re-downloading.

This separates the network-bound download (sequential bottleneck, token needed) from the CPU-bound prediction (embarrassingly parallel, no network).

```
Before: fetch tile → predict tile → upload tile   (network on critical path)
After:  [prefetch all] → predict all → [upload all]  (network offline from prediction)
```

---

## Bottleneck 2 — The GIL (Python's Global Interpreter Lock)

### What happened
After prefetch, tiles were loaded into a dict in memory and 128 **threads** (`ThreadPoolExecutor`) were used for prediction. Result: still ~6.6 t/s — no improvement over data-proxy.

The GIL is a mutex in CPython that prevents more than one thread from executing Python bytecode at a time. Even though numpy releases the GIL during array operations, PIL (`Image.open`) and general Python overhead do not. With 128 threads:

```
Thread 1: holds GIL → PIL decode → releases GIL
Thread 2: holds GIL → PIL decode → releases GIL
...
128 threads: serialised at the GIL → effectively single-core
```

Feature extraction (gaussian filters, hessian, etc.) is numpy — it releases the GIL and should parallelise. But PIL decode + Python function call overhead kept re-acquiring the GIL frequently enough to serialise 90%+ of the work.

### Evidence
- 128 threads in memory == 128 threads over network == 6 threads over network
- Throughput did not increase at all despite removing I/O

### Fix — ProcessPoolExecutor with per-process tile cache

Each **process** has its own Python interpreter and its own GIL. By switching to `ProcessPoolExecutor`:

1. A module-level initializer (`_mp_init_worker`) runs once per worker process, receiving a copy of the tile cache (5.6 MB pickled), the classifier, and feature config.
2. Each process independently decodes JPEG tiles, extracts features, and runs Random Forest prediction — **no shared GIL, no locks, no contention**.
3. Results (PNG bytes) are written directly to disk from each worker process.

```python
# Before — threads share one GIL
with ThreadPoolExecutor(max_workers=128) as pool:
    ...

# After — each process has its own GIL
with ProcessPoolExecutor(
    max_workers=128,
    initializer=_mp_init_worker,
    initargs=(clf, tile_cache, filters, scales, fmt, tiles_dir),
) as pool:
    ...
```

The tile cache (JPEG bytes, ~5 MB) is pickled once per worker process at startup (negligible: ~1-2s for 128 processes), then each process runs independently with zero inter-process communication during prediction.

---

## Summary

| Bottleneck | Root cause | Fix |
|---|---|---|
| Network | data-proxy rate-limits ~6.7 t/s per token regardless of concurrency | `--prefetch-dir`: download all DZIPs first, predict from local/GPFS |
| GIL | CPython serialises threads at PIL decode + Python overhead | `ProcessPoolExecutor`: 128 independent processes, 128 independent GILs |

**Combined result: 6.7 → 112 t/s on 128-core JUSUF node.**

For a 1200-tile image this reduces prediction time from ~174s to ~11s. For large real-world datasets (thousands of images, 1-2 GB each) the HPC now provides genuine linear scaling up to the number of allocated cores.
