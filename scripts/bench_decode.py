"""
Compare serial and multi-process image loading in animl.

Times iteration of ManifestGenerator (decode and resize only, no model) and, optionally, detect() or
classify() with an ONNX model, for the serial path and for N decode processes. One warm-up run is not
counted; the median and the spread of the repeats are printed.

Examples (from the repository root):

    python scripts/bench_decode.py /path/to/images --size 640 --batch-size 8 --processes 2 4 8
    python scripts/bench_decode.py /path/to/images --size 640 --detector md.onnx --device cuda
    python scripts/bench_decode.py /path/to/images --size 480 --classifier clf.onnx --classes classes.txt

Uses the 'spawn' start method for workers, so everything runs under the __main__ guard below.
Use the same images and settings for every variant; the first read of the files is warmed by the
warm-up run, so the numbers compare decoding, not a cold disk cache.
"""
import argparse
import platform
import statistics
import time
from pathlib import Path

import pandas as pd

import animl
from animl.file_management import IMAGE_EXTENSIONS
from animl.generator import ManifestGenerator


def list_images(folder: Path, limit: int) -> list:
    files = sorted(str(p) for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    return files[:limit] if limit else files


def time_runs(fn, repeats: int, warmup: int) -> list:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return times


def report(label: str, times: list, n_items: int, baseline: float = None) -> float:
    median = statistics.median(times)
    speedup = f"  x{baseline / median:.2f}" if baseline else ""
    print(f"{label:<28} median {median:8.3f} s  min {min(times):8.3f}  max {max(times):8.3f}  "
          f"{n_items / median:8.1f} img/s{speedup}")
    return median


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, help="folder of images (searched recursively)")
    parser.add_argument("--limit", type=int, default=0, help="use at most this many images (0 = all)")
    parser.add_argument("--size", type=int, default=640, help="resize width and height")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefetch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2, help="prefetch threads of the serial variant")
    parser.add_argument("--processes", type=int, nargs="+", default=[2, 4], help="decode_processes values to compare")
    parser.add_argument("--letterbox", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--detector", type=Path, help="ONNX detector to also time through detect()")
    parser.add_argument("--detector-type", default="megadetector_v1000")
    parser.add_argument("--classifier", type=Path, help="ONNX classifier to also time through classify()")
    parser.add_argument("--classes", type=Path, help="class list for the classifier (optional)")
    parser.add_argument("--device", default=None, help="'cpu', 'cuda' ... passed to the model loaders")
    args = parser.parse_args()

    files = list_images(args.images, args.limit)
    if not files:
        raise SystemExit(f"no images found in {args.images}")
    manifest = pd.DataFrame({"filepath": files, "frame": 0})
    variants = [0] + [p for p in args.processes if p > 0]

    print(f"machine: {platform.platform()}, {platform.processor()}, python {platform.python_version()}")
    print(f"images: {len(files)} from {args.images}, size {args.size}, batch {args.batch_size}, "
          f"prefetch {args.prefetch_size}, letterbox {args.letterbox}, repeats {args.repeats}, warmup {args.warmup}")

    print("\nManifestGenerator iteration (decode and resize only)")
    baseline = None
    for procs in variants:
        def run(procs=procs):
            gen = ManifestGenerator(manifest, resize_height=args.size, resize_width=args.size, crop=False,
                                    letterbox=args.letterbox, batch_size=args.batch_size,
                                    prefetch_size=args.prefetch_size, num_workers=args.num_workers,
                                    decode_processes=procs)
            for _batch in gen:
                pass
        label = "serial" if procs == 0 else f"{procs} processes"
        median = report(label, time_runs(run, args.repeats, args.warmup), len(files), baseline)
        baseline = baseline or median

    if args.detector:
        print(f"\ndetect() with {args.detector.name}")
        model = animl.load_detector(str(args.detector), model_type=args.detector_type, device=args.device)
        baseline = None
        for procs in variants:
            def run(procs=procs):
                animl.detect(model, list(files), resize_width=args.size, resize_height=args.size,
                             letterbox=True, batch_size=args.batch_size, prefetch_size=args.prefetch_size,
                             num_workers=args.num_workers, decode_processes=procs)
            label = "serial" if procs == 0 else f"{procs} processes"
            median = report(label, time_runs(run, args.repeats, args.warmup), len(files), baseline)
            baseline = baseline or median

    if args.classifier:
        print(f"\nclassify() with {args.classifier.name}")
        model, _classes = animl.load_classifier(str(args.classifier), args.classes, device=args.device)
        baseline = None
        for procs in variants:
            def run(procs=procs):
                animl.classify(model, manifest.copy(), resize_width=args.size, resize_height=args.size,
                               crop=False, batch_size=args.batch_size, prefetch_size=args.prefetch_size,
                               num_workers=args.num_workers, decode_processes=procs)
            label = "serial" if procs == 0 else f"{procs} processes"
            median = report(label, time_runs(run, args.repeats, args.warmup), len(files), baseline)
            baseline = baseline or median


if __name__ == "__main__":
    main()
