import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler


MISSING = {"", "na", "n/a", "nan", "null"}


@dataclass
class Dataset:
    matrix: np.ndarray | sparse.csr_matrix
    feature_names: list[str]
    row_ids: np.ndarray
    labels: np.ndarray | None = None
    categories: dict | None = None
    source_sha256: str | None = None
    source: str = "provided matrix"


def read_csv(source, label, row_id):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        columns = [name.strip() for name in next(reader, [])]
        rows = list(reader)
    if not columns or len(set(columns)) != len(columns) or not all(columns):
        raise ValueError("CSV requires a header with unique, nonempty column names.")
    if not rows or any(len(row) != len(columns) for row in rows):
        raise ValueError("CSV rows must match the header.")
    metadata = [name for name in (label, row_id) if name is not None]
    if len(set(metadata)) != len(metadata) or any(name not in columns for name in metadata):
        raise ValueError("CSV label and ID columns must exist and be distinct.")
    raw = dict(zip(columns, zip(*rows, strict=True), strict=True))
    numeric, categories = {}, {}
    for name, values in raw.items():
        if name in metadata:
            continue
        values = [None if value.strip().lower() in MISSING else value.strip() for value in values]
        try:
            numeric[name] = np.array([np.nan if value is None else float(value) for value in values])
        except ValueError:
            categories[name] = np.array(values, dtype=object)
    matrix = np.column_stack(list(numeric.values())) if numeric else np.empty((len(rows), 0))
    ids = np.array(raw[row_id]) if row_id else np.arange(len(rows))
    labels = np.array(raw[label]) if label else None
    return Dataset(matrix, list(numeric), ids, labels, categories)


def load_dataset(path, *, label=None, row_id=None):
    source = Path(path)
    if source.suffix.lower() == ".csv":
        dataset = read_csv(source, label, row_id)
    elif source.suffix.lower() == ".npz":
        if label or row_id:
            raise ValueError("NPZ metadata use the fixed keys labels and row_ids.")
        with np.load(source, allow_pickle=False) as data:
            if "matrix" in data:
                matrix = data["matrix"]
                if matrix.ndim != 2 or matrix.dtype.kind not in "biuf":
                    raise ValueError("The NPZ matrix must be a real numeric 2-D array.")
                features = data["feature_names"].tolist() if "feature_names" in data else None
                ids = data["row_ids"] if "row_ids" in data else np.arange(matrix.shape[0])
                labels = data["labels"] if "labels" in data else None
            elif {"format", "shape", "data"} <= set(data.files):
                matrix = sparse.load_npz(source).tocsr()
                features, ids, labels = None, np.arange(matrix.shape[0]), None
            else:
                raise ValueError("Use a matrix NPZ or a SciPy sparse matrix saved by save_npz.")
        if matrix.dtype.kind not in "biuf":
            raise ValueError("Sparse matrix values must be real and numeric.")
        feature_names = [f"feature_{i}" for i in range(matrix.shape[1])] if features is None else features
        dataset = Dataset(matrix, feature_names, ids, labels)
    else:
        raise ValueError("Supported input formats are CSV, dense NPZ, and SciPy sparse NPZ.")
    with source.open("rb") as handle:
        dataset.source_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    dataset.source = source.name
    return dataset


def describe(dataset):
    matrix = dataset.matrix
    if matrix.ndim != 2:
        raise ValueError("Input must be a two-dimensional matrix.")
    n, p = matrix.shape
    categories = dataset.categories or {}
    if n < 5 or p + len(categories) < 2:
        raise ValueError("EDA requires at least five rows and two input features.")
    if (np.asarray(dataset.row_ids).shape != (n,) or len(set(map(str, dataset.row_ids))) != n
            or any(not str(value).strip() for value in dataset.row_ids)
            or dataset.labels is not None and np.asarray(dataset.labels).shape != (n,)):
        raise ValueError("Provide one unique nonempty row ID and at most one label per row.")
    if (not isinstance(dataset.feature_names, list) or len(dataset.feature_names) != p
            or any(not isinstance(name, str) for name in dataset.feature_names)
            or len(set(dataset.feature_names)) != p):
        raise ValueError("Feature names must be unique strings matching the matrix columns.")
    is_sparse = sparse.issparse(matrix)
    values = matrix.data if is_sparse else matrix
    if np.isinf(values).any() or (is_sparse and np.isnan(values).any()):
        raise ValueError("Infinity and sparse NaN values are unsupported. Dense missing values may use NaN.")
    missing_numeric = int(np.isnan(values).sum())
    missing_cat = sum(sum(v is None for v in col) for col in categories.values())
    zeros = (n * p - matrix.count_nonzero() if is_sparse else int((matrix == 0).sum()))
    cat_levels = {name: len({value for value in values if value is not None}) for name, values in categories.items()}
    return {"samples": n, "features": p + len(categories), "numeric_features": p,
            "categorical_features": len(categories), "categorical_cardinalities": sorted(cat_levels.values()),
            "missing_fraction": (missing_numeric + missing_cat) / (n * (p + len(categories))),
            "numeric_zero_fraction": zeros / max(1, n * p), "sparse_storage": is_sparse,
            "labels_available": dataset.labels is not None, "source_sha256": dataset.source_sha256}


def numeric_geometry(matrix, counts):
    is_sparse = sparse.issparse(matrix)
    x = matrix.astype(np.float64, copy=True)
    steps = []
    if counts:
        values = x.data if is_sparse else x[np.isfinite(x)]
        if np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError("Count preprocessing expects nonnegative integer observations.")
        if not is_sparse and np.isnan(x).any():
            raise ValueError("Count preprocessing requires complete observations.")
        depth = np.asarray(x.sum(axis=1)).ravel()
        factors = np.divide(10000.0, depth, out=np.zeros_like(depth), where=depth > 0)
        if is_sparse:
            x = x.multiply(factors[:, None]).tocsr()
            x.data = np.log1p(x.data)
        else:
            x = np.log1p(x * factors[:, None])
        steps.append("Library-size normalization to 10,000 and log1p; zero-depth rows remain zero.")
    if not is_sparse and np.isnan(x).any():
        observed = np.isfinite(x).any(axis=0)
        imputed = x[:, observed]
        x[:, observed] = np.where(np.isnan(imputed), np.nanmedian(imputed, axis=0), imputed)
        x[:, ~observed] = 0
        steps.append("Median imputation for partially missing numeric features; all-missing columns removed.")
    if not x.shape[1]:
        return x, np.empty(0, dtype=bool), steps
    scaler = StandardScaler(with_mean=not is_sparse).fit(x)
    keep = np.isfinite(scaler.var_) & (scaler.var_ > 0)
    if keep.any():
        x = scaler.transform(x)[:, keep]
        steps.append("Scaled numeric features to unit variance" + (" without centering sparse input." if is_sparse else "."))
    else:
        x = x[:, keep]
    return x, keep, steps


def prepare(dataset, profile, *, seed, max_samples, counts=False):
    n = profile["samples"]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, size=max_samples, replace=False)) if n > max_samples else np.arange(n)
    x, keep, steps = numeric_geometry(dataset.matrix[rows], counts)
    dropped = [name for name, good in zip(dataset.feature_names, keep, strict=True) if not good]
    encoded = []
    for name, values in (dataset.categories or {}).items():
        if counts:
            raise ValueError("Count preprocessing requires all feature columns to be numeric.")
        sample = values[rows]
        levels = sorted({value for value in sample if value is not None})
        if any(value is None for value in sample):
            levels.append(None)
        if len(levels) < 2 or len(levels) > 20 or (
            len(levels) >= 8 and len(levels) > .5 * len(rows)
        ):
            dropped.append(name)
            continue
        encoded.extend((sample == value).astype(float) / np.sqrt(2) for value in levels)
    if encoded:
        x = np.column_stack([x, *encoded])
        steps.append("One-hot encoded low-cardinality categories, with missingness as a separate level.")
    if dropped:
        steps.append("Removed constant, unobserved or high-cardinality fields.")
    if x.shape[1] < 2:
        raise ValueError("Fewer than two nonconstant features remain after preprocessing.")
    if sparse.issparse(x):
        x.eliminate_zeros()
    return x, rows, {"steps": steps, "dropped_features": dropped, "input_rows": n, "used_rows": len(rows),
                     "output_features": x.shape[1], "sampled_rows": len(rows) < n, "counts": counts}
