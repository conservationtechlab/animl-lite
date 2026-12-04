"""
Compare serial and multi-process image loading in animl.

Times iteration of ManifestGenerator (decode and resize only, no model) and, optionally, detect() and
classify() with ONNX models, for the serial path (decode_processes=0, the default) and for N decode
processes. For each variant:

  * one warm-up run (not counted; warms the file cache and, with a model, the GPU);
  * start-up: the median wall time of a run over the first batch only, which includes starting the pool
    and the first batch through the model;
  * full: the median wall time of a run over all items, and the end-to-end rate;
  * steady-state rate: (items - first batch) / (full - start-up).

Before each variant it prints the CPU load and, if nvidia-smi is on the path, the GPU utilisation.
With a model it checks that the serial and parallel results are identical.

Examples (from the repository root):

    python scripts/bench_decode.py decode manifest.csv --size 640 --batch-size 8 --processes 2 4 8
    python scripts/bench_decode.py detect manifest.csv --model md.onnx --device cuda --size 1280
    python scripts/bench_decode.py classify crops.csv --model clf.onnx --device cuda --size 299 --batch-size 16

The manifest is a csv with a 'filepath' column and, for crops, relative bbox_x, bbox_y, bbox_w, bbox_h.
Workers use the 'spawn' start method, so everything runs under the __main__ guard below. Copy the images to
local storage first if the numbers should compare decoding rather than the disk or network.
--cpu-mask pins this process and the workers it starts (they inherit the mask), e.g. 0xFFFF0000.
--cuda-libs names a site-packages folder with the 'nvidia' CUDA libraries, for a GPU build of onnxruntime
on Windows whose DLLs are not on the path.
"""
import argparse
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd


def set_cpu_mask(mask: int) -> None:
    '''Pin this process to the logical processors in mask; started processes inherit it.'''
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {i for i in range(mask.bit_length()) if mask >> i & 1})
    elif sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
            raise OSError("SetProcessAffinityMask failed")
    else:
        print("cannot set the CPU mask on this platform")


def add_cuda_libs(root: str) -> None:
    nvidia = os.path.join(root, "nvidia")
    for name in sorted(os.listdir(nvidia)):
        bin_dir = os.path.join(nvidia, name, "bin")
        if os.path.isdir(bin_dir):
            os.add_dll_directory(bin_dir)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]


def machine_state() -> str:
    parts = []
    try:
        import psutil
        parts.append(f"cpu {psutil.cpu_percent(interval=1.0):.0f} % (all logical processors)")
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            parts.append(f"gpu {out}")
        except (OSError, subprocess.SubprocessError):
            pass
    return ", ".join(parts)


def median_time(fn, repeats: int) -> tuple:
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), times, result


class Results:
    '''Holds a list of results and compares them, with arrays and lists inside, for equality.'''
    def __init__(self, items):
        self.items = items

    def __eq__(self, other):
        return isinstance(other, Results) and len(self.items) == len(other.items) and all(
            identical(a, b) for a, b in zip(self.items, other.items))


def identical(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
    return a == b


def compare(task, label, manifest, batch_size, variants, repeats, warmup):
    '''Time task(manifest, processes) for each variant and print one line per variant.'''
    n = len(manifest)
    first = manifest.iloc[:batch_size]
    baseline = None
    reference = None
    for procs in variants:
        name = "serial" if procs == 0 else f"{procs} processes"
        print(f"  [{label}] {name}: before: {machine_state()}", flush=True)
        for _ in range(warmup):
            task(manifest, procs)
        startup, _, _ = median_time(lambda: task(first, procs), repeats)
        full, times, result = median_time(lambda: task(manifest, procs), repeats)
        steady = (n - len(first)) / max(full - startup, 1e-9)
        if reference is None:
            reference = result
            same = "reference"
        else:
            same = "identical to serial" if identical(reference, result) else "DIFFERS from serial"
        speed = f"  x{baseline / full:.2f}" if baseline else ""
        baseline = baseline or full
        print(f"{label:<9} {name:<12} start-up {startup:6.2f} s | full median {full:7.2f} s "
              f"(min {min(times):.2f}, max {max(times):.2f}) {n / full:7.1f} items/s{speed} | "
              f"steady {steady:7.1f} items/s | {same}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["decode", "detect", "classify"])
    parser.add_argument("manifest", help="csv with a 'filepath' column (and bbox_x, bbox_y, bbox_w, bbox_h for crops)")
    parser.add_argument("--limit", type=int, default=0, help="use at most this many rows (0 = all)")
    parser.add_argument("--size", type=int, default=640, help="resize width and height")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefetch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2, help="prefetch threads (the library default is 2)")
    parser.add_argument("--processes", type=int, nargs="+", default=[2, 4], help="decode_processes values to compare")
    parser.add_argument("--letterbox", action="store_true", help="decode: letterbox (detect always does)")
    parser.add_argument("--crop", action="store_true", help="decode: crop to the bbox columns (classify always does)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model", help="ONNX model for detect and classify")
    parser.add_argument("--detector-type", default="megadetector_v1000")
    parser.add_argument("--device", default=None, help="'cpu', 'cuda' ... passed to the model loaders")
    parser.add_argument("--cpu-mask", type=lambda s: int(s, 0), default=0, help="affinity mask, e.g. 0xFFFF0000")
    parser.add_argument("--cuda-libs", help="site-packages folder holding the 'nvidia' CUDA libraries")
    args = parser.parse_args()

    if args.cpu_mask:
        set_cpu_mask(args.cpu_mask)
    if args.cuda_libs:
        add_cuda_libs(args.cuda_libs)
    import animl
    from animl.generator import ManifestGenerator

    manifest = pd.read_csv(args.manifest)
    if args.limit:
        manifest = manifest.iloc[:args.limit]
    if "frame" not in manifest.columns:
        manifest["frame"] = 0
    variants = [0] + [p for p in args.processes if p > 0]
    print(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"machine: {platform.platform()}, {platform.processor()}, python {platform.python_version()}, "
          f"cpu mask {hex(args.cpu_mask) if args.cpu_mask else 'none'}")
    print(f"task {args.task}: {len(manifest)} rows from {args.manifest}, size {args.size}, batch {args.batch_size}, "
          f"prefetch {args.prefetch_size}, num_workers {args.num_workers}, repeats {args.repeats}, "
          f"warmup {args.warmup}", flush=True)

    if args.task == "decode":
        def task(frame, procs):
            gen = ManifestGenerator(frame, resize_height=args.size, resize_width=args.size, crop=args.crop,
                                    letterbox=args.letterbox, batch_size=args.batch_size,
                                    prefetch_size=args.prefetch_size, num_workers=args.num_workers,
                                    decode_processes=procs)
            count = 0
            for batch, failed in gen:
                count += (0 if batch is None else len(batch[1])) + len(failed)
            return count
    elif args.task == "detect":
        model = animl.load_detector(args.model, model_type=args.detector_type, device=args.device)
        print("providers in use:", model.get_providers(), flush=True)

        def task(frame, procs):
            results, failed = animl.detect(model, frame[["filepath", "frame"]].copy(), resize_width=args.size,
                                           resize_height=args.size, letterbox=True, batch_size=args.batch_size,
                                           prefetch_size=args.prefetch_size, num_workers=args.num_workers,
                                           decode_processes=procs)
            return Results([results, failed])
    else:
        model, _classes = animl.load_classifier(args.model, device=args.device)
        print("providers in use:", model.get_providers(), flush=True)

        def task(frame, procs):
            predictions, failed = animl.classify(model, frame.copy(), resize_width=args.size,
                                                 resize_height=args.size, crop=True, batch_size=args.batch_size,
                                                 prefetch_size=args.prefetch_size, num_workers=args.num_workers,
                                                 decode_processes=procs)
            return Results([np.asarray(predictions), failed])

    compare(task, args.task, manifest, args.batch_size, variants, args.repeats, args.warmup)
    print(f"end {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
