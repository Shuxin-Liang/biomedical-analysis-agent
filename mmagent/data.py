"""Dataset acquisition, paired alignment, and train-defined feature schemas."""
from csv import reader
from dataclasses import dataclass
from pathlib import Path
import shutil


import numpy as np
import pandas as pd
from scipy import sparse

SPLITS = ("train", "val", "test")
DONORS = {
    **dict.fromkeys(map(str, range(151507, 151511)), "Br5292"),
    **dict.fromkeys(map(str, range(151669, 151673)), "Br5595"),
    **dict.fromkeys(map(str, range(151673, 151677)), "Br8100"),
}
ST_PREFIX = "Human_Brain_Maynard_02082021_Visium_"
PBMC_PREFIX = "10k_PBMC_Multiome_nextgem_Chromium_X"
PBMC_URL = f"https://cf.10xgenomics.com/samples/cell-arc/2.0.0/{PBMC_PREFIX}"
ST_REPO = "jiawennnn/STimage-1K4M"


@dataclass
class Data:
    x: object
    counts: object
    y: object
    genes: np.ndarray
    obs: pd.DataFrame
    info: dict
    peaks: np.ndarray | None = None
    symbols: np.ndarray | None = None
    marker_counts: object = None
    marker_symbols: np.ndarray | None = None
    auxiliary: dict | None = None

    def rows(self, split):
        return np.flatnonzero(self.obs["split"].to_numpy() == split)


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def totals(x):
    return np.asarray(x.sum(axis=1)).ravel()


def validate_counts(x):
    values = x.data if sparse.issparse(x) else x
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Expected finite nonnegative integer counts")


def normalize(x):
    depth = totals(x)
    if (depth <= 0).any():
        raise ValueError("Cannot normalize a zero-count row")
    scale = (10000 / depth).astype(np.float32)
    if sparse.issparse(x):
        y = x.astype(np.float32).multiply(scale[:, None]).tocsr()
        y.data = np.log1p(y.data)
        return y
    return np.log1p(np.asarray(x, dtype=np.float32) * scale[:, None])


def hvg(y, n, min_detect=0):
    """Scanpy Seurat flavor on log-normalized input, with stable tie breaking."""
    mean = np.asarray(y.mean(axis=0)).ravel()
    squared = y.power(2) if sparse.issparse(y) else np.square(y)
    var = np.asarray(squared.mean(axis=0)).ravel() - mean**2
    detected = np.asarray((y > 0).sum(axis=0)).ravel()
    eligible = np.flatnonzero((var > 1e-9) & (detected >= min_detect))
    if len(eligible) < 2:
        raise ValueError("Fewer than two eligible variable genes")
    if len(eligible) <= n:
        return eligible[np.argsort(-var[eligible], kind="stable")]
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(y[:, eligible].copy())
    sc.pp.highly_variable_genes(a, flavor="seurat", n_top_genes=None)
    dispersion = np.nan_to_num(a.var["dispersions_norm"].to_numpy(), nan=-np.inf)
    return eligible[np.argsort(-dispersion, kind="stable")[:n]]


def download(url, destination):
    import requests

    path = Path(destination)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=(20, 180)) as response:
                response.raise_for_status()
                with temp.open("wb") as file:
                    shutil.copyfileobj(response.raw, file)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def acquire_pbmc(root):
    root = Path(root)
    for suffix, name in (("filtered_feature_bc_matrix.h5", "counts.h5"),
                         ("per_barcode_metrics.csv", "qc.csv")):
        download(f"{PBMC_URL}/{PBMC_PREFIX}_{suffix}", root / name)


def acquire_st(root, revision):
    from huggingface_hub import snapshot_download

    patterns = []
    for slide in DONORS:
        prefix = ST_PREFIX + slide
        patterns.extend([
            f"Visium/gene_exp/{prefix}_count.csv", f"Visium/coord/{prefix}_coord.csv",
            f"Visium/image/{prefix}.png", f"annotation/{prefix}_anno.csv",
        ])
    snapshot_download(ST_REPO, repo_type="dataset", revision=revision,
                      allow_patterns=patterns, local_dir=root, max_workers=2)


def read_pbmc(root, settings, seed):
    import h5py

    source = Path(root)
    counts_file = source if source.is_file() else source / "counts.h5"
    with h5py.File(counts_file) as file:
        m = file["matrix"]
        x = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                              shape=tuple(m["shape"][:])).T.tocsr()
        barcodes = m["barcodes"].asstr()[:]
        features = m["features"]
        names, ids = (features[k].asstr()[:] for k in ("name", "id"))
        types = features["feature_type"].asstr()[:]
    rna = types == "Gene Expression"
    atac = types == "Peaks"
    qc_file = counts_file.parent / "qc.csv"
    qc = pd.read_csv(qc_file, index_col=0) if qc_file.exists() else None
    return prepare_pbmc(x[:, rna], x[:, atac], ids[rna], names[rna], ids[atac],
                        barcodes, settings, seed, qc)


def prepare_pbmc(rna, atac, genes, symbols, peaks, ids, cfg, seed, qc=None, groups=None):
    rna = sparse.csr_matrix(rna, dtype=np.float32)
    atac = sparse.csr_matrix(atac, dtype=np.float32)
    for values in (ids, genes, peaks):
        if pd.Index(values).has_duplicates:
            raise ValueError("Duplicate barcode, gene, or peak ID")
    if rna.shape != (len(ids), len(genes)) or atac.shape != (len(ids), len(peaks)):
        raise ValueError("Counts and sample/feature IDs do not match")
    for x in (rna, atac):
        x.eliminate_zeros()
        validate_counts(x)
    split = cell_splits(len(ids), seed)
    train = split == "train"
    depth_rna = totals(rna)
    peak_sum = totals(atac)
    obs = pd.DataFrame({"id": ids, "split": split, "rna_umis": depth_rna,
                        "atac_peak_count_sum": peak_sum})
    if qc is not None:
        if qc.index.has_duplicates or not pd.Index(ids).isin(qc.index).all():
            raise ValueError("QC table does not uniquely cover PBMC barcodes")
        qc = qc.reindex(ids)
    atac_qc = "atac_fragments"
    if qc is not None and atac_qc in qc:
        atac_depth = qc[atac_qc].to_numpy(dtype=float)
    else:
        atac_qc, atac_depth = "peak_matrix_row_sum_proxy", peak_sum
    mt = np.char.startswith(np.char.upper(np.asarray(symbols, dtype=str)), "MT-")
    mitofrac = totals(rna[:, mt]) / np.maximum(depth_rna, 1)
    detected = rna.getnnz(axis=1)
    quality = ((detected >= cfg["min_genes"]) & (depth_rna > 0) & (peak_sum > 0)
               & (atac_depth > 0) & (mitofrac <= cfg["max_mt_fraction"]))
    base_train = train & quality
    if not base_train.any():
        raise ValueError("No PBMC training cells passed basic QC")
    limit = cfg["upper_depth_quantile"]
    rna_max, atac_max = (np.quantile(z[base_train], limit) for z in (depth_rna, atac_depth))
    quality &= (depth_rna <= rna_max) & (atac_depth <= atac_max)
    extra_qc = {}
    for column, threshold, comparison in [
        ("tss_enrichment", cfg["min_tss"], np.greater_equal),
        ("nucleosome_signal", cfg["max_nucleosome"], np.less_equal),
    ]:
        if qc is not None and column in qc:
            quality &= comparison(qc[column].to_numpy(dtype=float), threshold)
            extra_qc[column] = threshold
    fit = train & quality
    min_cells = max(3, int(np.ceil(cfg["min_detection_fraction"] * fit.sum())))
    gene_keep = (rna[fit].getnnz(axis=0) >= min_cells)
    first_moment = np.asarray(rna[fit].mean(axis=0)).ravel()
    second_moment = np.asarray(rna[fit].power(2).mean(axis=0)).ravel()
    gene_keep &= second_moment - first_moment**2 > 1e-9
    peak_n = atac[fit].getnnz(axis=0)
    peak_keep = (peak_n >= min_cells) & (peak_n < fit.sum())
    if gene_keep.sum() < 2 or peak_keep.sum() < 2:
        raise ValueError("PBMC QC left fewer than two genes or peaks")
    counts = rna[:, gene_keep]
    kept = quality & (totals(counts) > 0)
    if groups is not None:
        obs["external_rna_cluster"] = groups
    obs["retained"] = kept
    removed = 1 - totals(counts[fit & kept]) / depth_rna[fit & kept]
    info = {"qc": {"min_genes": cfg["min_genes"], "max_mt_fraction": cfg["max_mt_fraction"],
                   "rna_max": float(rna_max), "atac_max": float(atac_max), "atac_depth": atac_qc,
                   "atac_extra_qc_used": extra_qc,
                   "atac_extra_qc_unavailable": [col for col in ("tss_enrichment", "nucleosome_signal")
                                                 if col not in extra_qc],
                   "min_feature_cells": min_cells,
                   "mean_filtered_rna_fraction_train": float(removed.mean()),
                   "split_unit": "cell"},
            "split_manifest": obs.copy()}
    a = atac[kept][:, peak_keep]
    a.data.fill(1)
    counts = counts[kept]
    data = Data(a, counts, normalize(counts), np.asarray(genes)[gene_keep],
                obs.loc[kept].reset_index(drop=True), info, np.asarray(peaks)[peak_keep],
                np.asarray(symbols)[gene_keep], rna[kept], np.asarray(symbols))
    check_splits(data)
    return data


def check_splits(data):
    if any(len(data.rows(s)) < 2 for s in SPLITS):
        raise ValueError("Every split must contain at least two retained samples")
    if data.obs["id"].duplicated().any():
        raise ValueError("Sample ID occurs more than once")
    if len(data.obs) != data.x.shape[0] or data.y.shape != (len(data.obs), len(data.genes)):
        raise ValueError("Data rows or features do not align")


def cell_splits(n, seed):
    order = np.random.default_rng(seed).permutation(n)
    boundaries = [int(0.70 * n), int(0.85 * n)]
    split = np.empty(n, dtype="U5")
    for name, idx in zip(SPLITS, np.split(order, boundaries), strict=True):
        split[idx] = name
    return split


def donor_splits(donors):
    ordered = sorted(set(donors))
    if len(ordered) < 3:
        raise ValueError("Spatial analysis requires at least three independently labeled donors")
    return {**dict.fromkeys(ordered[:-2], "train"), ordered[-2]: "val", ordered[-1]: "test"}


def spatial_files(root):
    root = Path(root)
    metadata = root / "slide_donors.csv"
    if metadata.is_file():
        table = pd.read_csv(metadata, dtype=str, keep_default_na=False)
        if not {"slide", "donor"} <= set(table):
            raise ValueError("slide_donors.csv requires slide and donor columns")
        if table.empty or table["slide"].duplicated().any() or not table["donor"].str.strip().all():
            raise ValueError("Expected unique slide names and nonempty donor IDs")
        slides = [(row.slide, row.donor, getattr(row, "stem", row.slide))
                  for row in table.itertuples(index=False)]
    else:
        slides = [(slide, donor, ST_PREFIX + slide) for slide, donor in DONORS.items()]
    for slide, donor, stem in slides:
        if any(not value or value in {".", ".."} or Path(value).name != value for value in (slide, stem)):
            raise ValueError("Slide IDs and stems must be filenames without directories")
        counts = root / f"Visium/gene_exp/{stem}_count.csv"
        coords = root / f"Visium/coord/{stem}_coord.csv"
        image = root / f"Visium/image/{stem}.png"
        labels = root / f"annotation/{stem}_anno.csv"
        if missing := [str(path) for path in (counts, coords, image) if not path.is_file()]:
            raise FileNotFoundError(f"Slide {slide} is missing paired input: {', '.join(missing)}")
        yield slide, donor, counts, coords, image, labels


def inspect_dataset(root, seed):
    """Detect supported modalities from actual storage, before applying learned preprocessing."""
    root = Path(root)
    counts_file = root if root.is_file() else root / "counts.h5"
    if counts_file.is_file():
        import h5py

        with h5py.File(counts_file) as file:
            matrix = file.get("matrix")
            required = {"shape", "features", "barcodes", "indptr", "indices", "data"}
            if matrix is None or not required <= set(matrix) or not {
                    "feature_type", "name", "id"} <= set(matrix["features"]):
                raise ValueError("Expected a 10x feature-barcode HDF5 matrix with modality metadata")
            features, cells = (int(n) for n in matrix["shape"][:])
            tags = matrix["features"]["feature_type"].asstr()[:]
            types, counts = np.unique(tags, return_counts=True)
            categories = dict(zip(types.tolist(), counts.tolist(), strict=True))
            if len(tags) != features or len(matrix["barcodes"]) != cells:
                raise ValueError("Feature types or barcode metadata do not match matrix dimensions")
            if not {"Gene Expression", "Peaks"} <= set(categories):
                raise ValueError(f"Expected paired RNA and ATAC features. Found: {', '.join(categories)}")
            train = cell_splits(cells, seed) == "train"
            nonzero = np.diff(matrix["indptr"][:])
            if len(nonzero) != cells or not train.any():
                raise ValueError("Sparse row pointers disagree with the barcode count")
        return "pbmc", {"format": "10x_feature_barcode_h5", "modalities": ["RNA", "ATAC"],
                        "feature_types": categories, "paired_by": "shared_barcode",
                        "split_unit": "cell", "train_n_before_qc": int(train.sum()),
                        "train_median_nonzero_features": float(np.median(nonzero[train])),
                        "barcode_qc_available": (counts_file.parent / "qc.csv").is_file()}
    if (root / "Visium").is_dir():
        files = list(spatial_files(root))
        split = donor_splits(donor for _, donor, *_ in files)
        train = [path for _, donor, path, *_ in files if split[donor] == "train"]
        train_widths = []
        for path in train:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                train_widths.append(len(next(reader(handle))) - 1)
        return "stimage", {"format": "visium_paired_file_layout", "modalities": ["histology", "RNA"],
                           "paired_by": "spot_barcode_and_image_coordinates", "split_unit": "donor",
                           "train_slides": len(train), "train_candidate_genes": min(train_widths),
                           "region_annotations": all(labels.is_file() for *_, labels in files)}
    raise ValueError(f"Unrecognized data at {root}. Supply a paired 10x HDF5 file or Visium directory.")


def read_st(root, image_cache, *, slides=None):
    """Load aligned Visium counts, coordinates, images and optional region annotations."""
    image_cache = Path(image_cache)
    frames = []
    for slide, donor, counts_file, coords_file, image_file, label_file in spatial_files(root):
        if slides is not None and slide not in slides:
            continue
        with counts_file.open(newline="", encoding="utf-8-sig") as handle:
            header = next(reader(handle))[1:]
        if len(header) != len(set(header)):
            raise ValueError(f"Slide {slide}: duplicate gene names")
        # The barcode column is text. Materialize one row batch at a time.
        blocks, index = [], []
        dtype = dict.fromkeys(header, np.float32)
        for block in pd.read_csv(counts_file, index_col=0, dtype=dtype, chunksize=256):
            index.extend(block.index)
            counts_block = sparse.csr_matrix(block.to_numpy())
            validate_counts(counts_block)
            blocks.append(counts_block)
        counts = pd.DataFrame.sparse.from_spmatrix(sparse.vstack(blocks, format="csr"),
                                                  index=index, columns=header)
        coords = pd.read_csv(coords_file, index_col=0)
        if not counts.index.is_unique or not coords.index.is_unique or not counts.index.isin(coords.index).all():
            raise ValueError(f"Slide {slide}: count/coordinate IDs do not align")
        coords = coords.loc[counts.index]
        cached = image_cache / f"{slide}.npz"
        frames.append((slide, donor, counts, coords, image_file, label_file, cached))
    return frames


def prepare_st(frames, image_features, cfg):
    split_for_donor = donor_splits(frame[1] for frame in frames)
    all_obs, all_counts, all_features = [], [], []
    common = set(frames[0][2].columns)
    for _, _, counts, *_ in frames:
        common.intersection_update(counts.columns)
    common = sorted(common)
    eligible = np.flatnonzero([not g.upper().startswith(("MT-", "RPL", "RPS")) for g in common])
    if len(eligible) < 2:
        raise ValueError("Fewer than two eligible genes shared by STimage splits")
    for (slide, donor, counts, coords, _, label_file, _), features in zip(frames, image_features, strict=True):
        if len(features) != len(counts) or not np.isfinite(features).all():
            raise ValueError(f"Slide {slide}: invalid image feature rows")
        all_gene_counts = (counts.sparse.to_coo().tocsr() if isinstance(counts.dtypes.iloc[0], pd.SparseDtype)
                           else sparse.csr_matrix(counts.to_numpy()))
        validate_counts(all_gene_counts)
        depth = totals(all_gene_counts)
        good = depth > 0
        # Pathology labels are read separately after the model and clustering are frozen.
        all_obs.append(pd.DataFrame({"id": [f"{slide}:{i}" for i in counts.index[good]],
                                     "source_id": counts.index[good], "slide": slide, "donor": donor,
                                     "split": split_for_donor[donor], "x_coord": coords.xaxis.to_numpy()[good],
                                     "y_coord": coords.yaxis.to_numpy()[good], "label_file": str(label_file)}))
        kept = all_gene_counts[good][:, counts.columns.get_indexer(common)]
        all_counts.append(kept.multiply((10000 / depth[good])[:, None]).tocsr())
        all_features.append(features[good])
    obs = pd.concat(all_obs, ignore_index=True)
    y = sparse.vstack(all_counts, format="csr").astype(np.float32)
    y.data = np.log1p(y.data)
    tidx = np.flatnonzero(obs["split"].to_numpy() == "train")
    gidx = eligible[hvg(y[tidx][:, eligible], cfg["n_genes"], np.ceil(cfg["min_detection_fraction"] * len(tidx)))]
    y = dense(y[:, gidx])
    hegs = np.argsort(-y[tidx].mean(axis=0), kind="stable")[:50]
    data = Data(np.concatenate(all_features), None, y, np.asarray(common)[gidx], obs,
                {"split_manifest": obs.drop(columns="label_file"), "donor_splits": split_for_donor,
                 "common_schema_size": len(common)}, auxiliary={"HEG": hegs, "HVG": np.arange(min(50, len(gidx)))})
    check_splits(data)
    return data
