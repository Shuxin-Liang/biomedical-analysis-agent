import argparse
import hashlib
from pathlib import Path

from .data import Dataset, load_dataset
from .methods import LIMITS
from .pipeline import GEOMETRIES, analyze


def examples():
    import numpy as np
    from sklearn.datasets import load_breast_cancer, load_digits

    cancer = load_breast_cancer()
    digits = load_digits()
    for data, name in ((cancer, "Wisconsin Diagnostic Breast Cancer"), (digits, "Optical Recognition of Handwritten Digits")):
        yield Dataset(data.data, list(data.feature_names), np.arange(len(data.data)),
                      np.asarray(data.target_names)[data.target], source=name,
                      source_sha256=hashlib.sha256(data.data.tobytes()).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adaptive exploratory dimensionality reduction.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="CSV, dense matrix NPZ, or SciPy sparse NPZ")
    source.add_argument("--demo", action="store_true", help="Analyze two real datasets included with scikit-learn")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--label", help="CSV column to exclude from features and show as plot labels")
    parser.add_argument("--row-id", help="CSV column to exclude from features and use as row IDs")
    parser.add_argument("--counts", action="store_true", help="Apply library normalization and log1p to raw counts")
    parser.add_argument("--geometry", choices=GEOMETRIES, default="auto")
    parser.add_argument("--methods", nargs="+", choices=tuple(LIMITS), help="Override automatic selection")
    parser.add_argument("--max-methods", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    opts = {key: getattr(args, key) for key in ("counts", "geometry", "methods", "max_methods", "max_samples", "seed", "threads")}
    try:
        if args.demo:
            if args.label or args.row_id or args.counts:
                parser.error("CSV metadata and raw-count options require --data.")
            args.out.mkdir(parents=True, exist_ok=False)
            results = [analyze(dataset, args.out / f"dataset_{i}", report_name=f"generated_report_{i}.md", **opts)
                       for i, dataset in enumerate(examples(), start=1)]
        else:
            data = load_dataset(args.data, label=args.label, row_id=args.row_id)
            results = [analyze(data, args.out, **opts)]
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Project 1: {exc}\n")
    for result in results:
        print(f"{result['status']}: {result['winner'] or 'all candidates failed'}")
    return int(any(result["status"] != "completed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
