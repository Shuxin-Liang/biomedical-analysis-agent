"""Synthetic fixture generator. Runs the actual training paths without dataset downloads."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data import prepare_pbmc, prepare_st


def pbmc_demo(cfg, dictionary, seed):
    rng = np.random.default_rng(seed)
    symbols = sorted({g for item in dictionary["types"].values() for g in item["positive"] + item["negative"]})
    symbols += [f"other_{i}" for i in range(48)]
    n, p = 420, 225
    lineage = np.arange(n) % 3
    count_mean = np.full((3, len(symbols)), .25)
    markers = [["MS4A1", "CD79A", "CD79B", "CD19", "CD74"],
               ["CD14", "S100A8", "S100A9", "FCN1", "LYZ"],
               ["NKG7", "GNLY", "PRF1", "KLRD1", "KLRF1"]]
    for i, genes in enumerate(markers):
        count_mean[i, [symbols.index(g) for g in genes]] = 12.
        count_mean[i, len(symbols)-48+i*16: len(symbols)-48+(i+1)*16] = 3.
    counts = rng.poisson(count_mean[lineage])
    hit = np.full((3, p), .07)
    for i in range(3):
        hit[i, i*75:(i+1)*75] = .67
    peaks = rng.binomial(1, hit[lineage])
    ids = np.array([f"demo-barcode-{i}" for i in range(n)])
    return prepare_pbmc(sparse.csr_matrix(counts), sparse.csr_matrix(peaks),
                        np.asarray(symbols), np.asarray(symbols), np.array([f"peak-{i}" for i in range(p)]),
                        ids, {**cfg, "min_genes": 10}, seed)


def spatial_demo(cfg, temporary, seed):
    rng = np.random.default_rng(seed)
    frames, features = [], []
    centers = rng.normal(size=(7, 10))
    image_load = rng.normal(size=(10, 32))
    expr_load = rng.normal(size=(10, 75)) * .23
    for i, donor in enumerate(["Br5292", "Br5595", "Br8100"]):
        for s in range(2):
            slide = f"demo-{i}-{s}"
            n = 112
            y, x = np.divmod(np.arange(n), 14)
            region = (x // 2).astype(int)
            latent = centers[region] + rng.normal(scale=.25, size=(n, 10))
            img = (latent @ image_load + rng.normal(scale=.4, size=(n, 32))).astype(np.float32)
            exp = rng.poisson(3 * np.exp(latent @ expr_load)).astype(np.float32)
            ids = pd.Index([f"{slide}_{j}" for j in range(n)], name="spot")
            coordinates = pd.DataFrame({"xaxis": x, "yaxis": y, "r": .5}, index=ids)
            counts = pd.DataFrame(exp, index=ids, columns=[f"GENE{i}" for i in range(exp.shape[1])])
            ann = Path(temporary) / f"{slide}.csv"
            labels = pd.Series([f"region-{r}" for r in region], index=ids, name="V2")
            labels.iloc[::29] = pd.NA
            labels.to_csv(ann)
            frames.append((slide, donor, counts, coordinates, None, ann, None))
            features.append(img)
    return prepare_st(frames, features, cfg)
