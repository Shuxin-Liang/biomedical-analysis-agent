from __future__ import annotations

import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy import io as sio

URLS = {
    "pathmnist": "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1",
    "pbmc3k": "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz",
}


def download(url, path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "GenerativeAgent/1.0"})
    with urllib.request.urlopen(req, timeout=120) as src, temporary.open("wb") as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
    temporary.replace(path)
    return path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def stratified_subset(labels, cap, seed):
    n = len(labels)
    if not cap or cap >= n:
        return np.arange(n)
    from sklearn.model_selection import train_test_split
    ids, _ = train_test_split(np.arange(n), train_size=cap, random_state=seed,
                              stratify=np.asarray(labels).reshape(-1))
    return np.sort(ids)


def select_genes(train, cap):
    """Selection is fitted on training counts only; retain identifiable genes."""
    if hasattr(train, "toarray"):
        detected = np.asarray((train > 0).sum(0)).ravel()
        means = np.asarray(train.mean(0)).ravel()
    else:
        detected, means = (train > 0).sum(0), train.mean(0)
    eligible = np.flatnonzero(detected >= 3)
    if not len(eligible):
        raise ValueError("No genes observed in at least three training cells.")
    ranked = eligible[np.argsort(-means[eligible], kind="stable")]
    return np.sort(ranked[:cap] if cap else ranked)


def load_data(name, cache, seed=42, train_cap=4096, eval_cap=0, gene_cap=512, source=None, gene_training_observed=None):
    """Read supported datasets, or NPZ with explicit train/val/test images/counts.

    Image NPZ uses uint8 NHWC *_images and *_labels; counts NPZ uses *_counts
    and gene_names. User-provided splits remain the user's responsibility.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if name == "pathmnist":
        path = Path(source) if source else download(URLS[name], cache / "pathmnist.npz")
        modality = "image"
        npz = np.load(path, allow_pickle=False)
    elif name == "pbmc3k":
        path = Path(source) if source else download(URLS[name], cache / "pbmc3k.tar.gz")
        modality = "counts"
    else:
        if source is None:
            raise ValueError("Custom data requires --source.")
        path = Path(source)
        npz = np.load(path, allow_pickle=False)
        modality = "image" if "train_images" in npz.files else "counts"
    data, labels, manifest = {}, {}, {}
    if modality == "image":
        for split in ("train", "val", "test"):
            x = npz[f"{split}_images"]
            y = npz[f"{split}_labels"].reshape(-1) if f"{split}_labels" in npz.files else np.zeros(len(x), dtype=int)
            if len(y) != len(x):
                raise ValueError("Image labels and observations must have equal lengths.")
            if x.dtype != np.uint8 or x.ndim != 4 or x.shape[1:3] != (28, 28) or x.shape[3] not in (1, 3):
                raise ValueError("Image adapter requires uint8 NHWC 28x28 images with 1 or 3 channels.")
            cap = train_cap if split == "train" else eval_cap
            ids = stratified_subset(y, cap, seed + {"train": 0, "val": 1, "test": 2}[split])
            data[split] = np.transpose(x[ids], (0, 3, 1, 2)).astype(np.float32) / 255
            labels[split] = y[ids]
            manifest[split] = {"original_n": len(x), "used_n": len(ids), "indices": ids.tolist()}
        genes = None
    else:
        if path.suffix.lower() == ".npz":
            npz = np.load(path, allow_pickle=False)
            raw = {s: npz[f"{s}_counts"] for s in ("train", "val", "test")}
            genes = npz["gene_names"].astype(str)
            if genes.ndim != 1 or len(np.unique(genes)) != len(genes):
                raise ValueError("gene_names must be a one-dimensional array of unique identifiers.")
            if any(x.ndim != 2 or x.shape[1] != len(genes) for x in raw.values()):
                raise ValueError("All count splits must share the declared gene columns.")
            split_ids = {s: np.arange(len(raw[s])) for s in raw}
        else:
            with tarfile.open(path, "r:gz") as tar:
                matrix = next(m for m in tar.getmembers() if m.name.endswith("/matrix.mtx"))
                gene_file = next(m for m in tar.getmembers() if m.name.endswith("/genes.tsv"))
                counts = sio.mmread(io.BytesIO(tar.extractfile(matrix).read())).T.tocsr()
                rows = tar.extractfile(gene_file).read().decode().splitlines()
                genes = np.array([line.split("\t")[0] + "|" + line.split("\t")[1] for line in rows])
            order = np.random.default_rng(seed).permutation(counts.shape[0])
            a, b = round(.7 * len(order)), round(.85 * len(order))
            split_ids = dict(train=order[:a], val=order[a:b], test=order[b:])
            raw = {s: counts[ids] for s, ids in split_ids.items()}
        if train_cap and raw["train"].shape[0] > train_cap:
            raw["train"] = raw["train"][:train_cap]
            split_ids["train"] = split_ids["train"][:train_cap]
        chosen = select_genes(raw["train"] if gene_training_observed is None else gene_training_observed, gene_cap)
        genes = genes[chosen]
        manifest["gene_indices"] = chosen.tolist()
        for split, x in raw.items():
            ids = np.arange(x.shape[0])
            if split != "train" and eval_cap:
                ids = np.sort(np.random.default_rng(seed + (1 if split == "val" else 2)).choice(
                    len(ids), min(eval_cap, len(ids)), replace=False))
            z = x[ids][:, chosen]
            z = z.toarray() if hasattr(z, "toarray") else z
            z = np.asarray(z, dtype=np.float32)
            if not np.isfinite(z).all() or (z < 0).any() or not np.equal(z, np.floor(z)).all():
                raise ValueError("Counts must be finite, nonnegative integers. Do not supply normalized expression.")
            data[split] = z
            if path.suffix.lower() == ".npz" and f"{split}_labels" in npz.files:
                all_labels=npz[f"{split}_labels"].reshape(-1)
                if len(all_labels)!=len(npz[f"{split}_counts"]): raise ValueError("Count labels length differs from rows.")
                labels[split]=all_labels[split_ids[split][ids]]
            manifest[split] = {"original_n": x.shape[0], "used_n": len(z), "indices": split_ids[split][ids].tolist()}
    train = data["train"]
    if min(len(v) for v in data.values()) < 2:
        raise ValueError("Every split needs at least two observations.")
    profile = {
        "dataset": name, "modality": modality, "train_n": len(train), "sample_shape": list(train.shape[1:]),
        "min": float(train.min()), "max": float(train.max()), "missing_fraction": float(np.isnan(train).mean()),
        "validation_n": len(data["val"]), "test_n": len(data["test"]),
        "source": URLS.get(name, "user-provided NPZ"), "source_sha256": sha256(path),
        "split_policy": "official supplied splits" if modality == "image" or path.suffix.lower() == ".npz" else "seeded cell split 70/15/15; not a donor holdout",
        "evaluation_subsampled": any(manifest[s]["used_n"] < manifest[s]["original_n"] for s in ("val", "test")),
    }
    if modality == "counts":
        profile.update(zero_fraction=float((train == 0).mean()), genes=len(genes),
                       feature_selection="top mean expression among genes detected in >=3 TRAIN cells",
                       mean_library_size=float(train.sum(1).mean()),
                       library_size_scope="selected genes only", labels_available=all(s in labels for s in ("train","val","test")))
    else:
        cls, n = np.unique(labels["train"], return_counts=True)
        profile.update(class_counts={str(c): int(v) for c, v in zip(cls, n)},
                       labels_available=all(f"{s}_labels" in npz.files for s in ("train","val","test")))
    return data, labels, genes, profile, manifest
