from pathlib import Path


def multimodal_profile(source, dataset, profile):
    """Common structural fields. Measurement summaries use training observations only."""
    from mmagent.data import spatial_files

    if dataset == "pbmc":
        import h5py

        path = source if source.is_file() else source / "counts.h5"
        with h5py.File(path) as file:
            n = int(file["matrix/shape"][1])
        details = {"sample_count": n, "groups": {"donors": None, "slides": None},
                   "feature_dimensions": {"RNA": profile["feature_types"]["Gene Expression"],
                                          "ATAC": profile["feature_types"]["Peaks"]},
                   "representation_types": {"RNA": "sparse counts", "ATAC": "sparse peak counts"},
                   "annotations": "RNA-derived reference labels are constructed from training data"}
    else:
        import csv

        frames = list(spatial_files(source))
        spot_counts = []
        for _, _, _, coordinate_path, _, _ in frames:
            with coordinate_path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.reader(handle)
                next(reader, None)
                spot_counts.append(sum(bool(row) for row in reader))
        details = {"sample_count": sum(spot_counts), "sample_count_source": "spot coordinate manifests",
                   "groups": {"donors": len({f[1] for f in frames}), "slides": len(frames)},
                   "feature_dimensions": {"RNA": profile["train_candidate_genes"], "histology": 3},
                   "representation_types": {"histology": "RGB images", "RNA": "spot-by-gene counts"},
                   "annotations": "region files present for all inputs" if profile["region_annotations"] else
                                  "incomplete region-file availability"}
    return {**profile, **details, "sample_unit": "cell barcode" if dataset == "pbmc" else "Visium spot",
            "missing_entries": None, "batch_effect_confirmed": None}


def quantiles(values):
    import numpy as np

    return {key: float(value) for key, value in zip(("p10", "median", "p90"), np.quantile(values, [.1, .5, .9]))}


def counts_summary(matrix):
    import numpy as np

    matrix.eliminate_zeros()
    nonzero = matrix.getnnz(axis=1)
    depth = np.asarray(matrix.sum(axis=1)).ravel()
    return {"rows": matrix.shape[0], "features": matrix.shape[1],
            "zero_fraction": 1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
            "missing_values_in_sample": 0, "nonzero_per_row": quantiles(nonzero), "depth": quantiles(depth)}, depth


def depth_embedding_plot(coordinates, depth, path, method, associations, *, title, unit, depth_name,
                         input_description):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    method_label = {"truncated_svd": "Truncated SVD", "pca": "PCA"}[method]
    log_depth = np.log10(depth + 1)
    figure = Figure(figsize=(8.2, 6.2))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    figure.subplots_adjust(left=.11, right=.88, bottom=.17, top=.80)
    points = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=log_depth, cmap="viridis",
                        s=24, alpha=.78, linewidths=0, rasterized=True)
    colorbar = figure.colorbar(points, ax=ax, pad=.025)
    colorbar.set_label(f"log10({depth_name} + 1)")
    ax.set_xlabel(f"{method_label} component 1")
    ax.set_ylabel(f"{method_label} component 2")
    figure.suptitle(f"{title} — training QC embedding", x=.11, y=.965, ha="left", fontsize=16)
    ax.set_title(f"Each point is one sampled training {unit}; color shows sequencing depth\n{input_description}",
                 loc="left", fontsize=10, pad=12)
    values = ["N/A" if rho is None else f"{rho:+.3f}" for rho in associations]
    strong = [index + 1 for index, rho in enumerate(associations) if rho is not None and abs(rho) >= .7]
    interpretation = ("Depth strongly tracks component " + ", ".join(map(str, strong)) + "."
                      if strong else "Neither displayed component is strongly associated with depth.")
    ax.text(.02, .98, f"Spearman ρ with raw depth\nComponent 1  {values[0]}\nComponent 2  {values[1]}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox={"boxstyle": "round,pad=.45", "facecolor": "white", "edgecolor": ".8", "alpha": .9})
    figure.text(.11, .055, interpretation + " This is a technical QC view; colors are not biological classes.",
                fontsize=9.5)
    figure.savefig(path, dpi=160)


def pbmc_data_overview(results, sampled, eligible, paired_fraction, path, *, compact=False):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    modalities = ("RNA", "ATAC")
    colors = ("#2774AE", "#D97706")
    figure = Figure(figsize=(12.5, 4.8) if compact else (11, 5.8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    figure.subplots_adjust(left=.06, right=.98, bottom=.22 if compact else .20,
                           top=.88 if compact else .78, wspace=.45)
    if not compact:
        figure.suptitle("10x Multiome PBMC — training data overview", x=.08, y=.95, ha="left", fontsize=17)
        figure.text(.08, .875, "Shared cell barcodes pair sparse RNA counts with ATAC peaks.", fontsize=11)

    dimensions = [results[name]["features"] for name in modalities]
    axes[0].barh(modalities, dimensions, color=colors, alpha=.9)
    axes[0].set(xlabel="Available features", title="Modality dimensions")
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    axes[0].invert_yaxis()
    for index, value in enumerate(dimensions):
        axes[0].text(value, index, f"  {value:,}", va="center", fontsize=12 if compact else 9)
    axes[0].set_xlim(0, max(dimensions) * 1.27)

    observed = [100 * (1 - results[name]["zero_fraction"]) for name in modalities]
    axes[1].barh(modalities, observed, color=colors, alpha=.9)
    axes[1].set(xlabel="Nonzero entries (%)", title="Observed matrix entries", xlim=(0, max(observed) * 1.35))
    axes[1].invert_yaxis()
    for index, value in enumerate(observed):
        axes[1].text(value, index, f"  {value:.1f}%", va="center", fontsize=12 if compact else 9)

    for index, (name, color) in enumerate(zip(modalities, colors, strict=True)):
        record = results[name]["nonzero_per_row"]
        axes[2].hlines(index, record["p10"], record["p90"], color=color, linewidth=5, alpha=.55)
        axes[2].scatter(record["median"], index, color=color, s=70, zorder=3)
        axes[2].text(record["median"] * 1.08, index, f"median {record['median']:,.0f}",
                     ha="left", va="center", fontsize=11 if compact else 8.5)
    axes[2].set_yticks(range(2), modalities)
    axes[2].set_xscale("log")
    detected_ranges = [results[name]["nonzero_per_row"] for name in modalities]
    axes[2].set_xlim(min(record["p10"] for record in detected_ranges) * .7,
                     max(record["p90"] for record in detected_ranges) * (1.8 if compact else 1.35))
    axes[2].set(xlabel="Detected features per cell (log scale)", title="10th–90th percentile")
    axes[2].invert_yaxis()
    for ax in axes:
        ax.tick_params(labelsize=12 if compact else 10)
        ax.title.set_fontsize(15 if compact else 12)
        ax.xaxis.label.set_fontsize(12 if compact else 10)
    if not compact:
        figure.text(.08, .085, f"Training sample: {sampled:,} of {eligible:,} eligible cells  •  "
                    f"Both modalities detected: {paired_fraction:.1%}\n"
                    "Zeros are observed sparsity, not missing values. QC metadata availability is recorded in the profile.",
                    fontsize=10, linespacing=1.5)
    figure.savefig(path, dpi=160)


def explore_matrix(matrix, depth, directory, seed, *, count_data, title, unit, depth_name, input_description):
    import numpy as np
    from scipy.stats import spearmanr
    from project1.data import Dataset
    from project1.pipeline import analyze

    data = Dataset(matrix, [f"feature_{i}" for i in range(matrix.shape[1])], np.arange(len(depth)),
                   labels=None, source="Training-only structural exploration")
    method = "truncated_svd" if count_data else "pca"
    result = analyze(data, directory, seed=seed, max_samples=len(depth), counts=count_data,
                     max_methods=1, methods=[method], threads=2)
    if result["status"] != "completed":
        return {"status": "unavailable", "reason": result["trials"][0].get("error")}
    rows = np.loadtxt(directory / method / "coordinates.csv", delimiter=",", skiprows=1, usecols=(2, 3))
    associations = []
    for axis in rows.T:
        r = float(spearmanr(axis, depth).statistic) if np.ptp(axis) and np.ptp(depth) else None
        associations.append(r if r is None or np.isfinite(r) else None)
    depth_path = directory / method / "depth_diagnostic.png"
    depth_embedding_plot(rows, depth, depth_path, method, associations,
                         title=title, unit=unit, depth_name=depth_name, input_description=input_description)
    return {"status": "completed", "method": method, "axis_spearman_with_depth": associations,
            "plot_encoding": {"point": f"sampled training {unit}", "color": f"log10({depth_name} + 1)",
                              "purpose": "technical QC; colors are not biological classes"},
            "depth_diagnostic_figure": f"exploration/{directory.name}/{method}/depth_diagnostic.png",
            "figure": f"exploration/{directory.name}/{method}/embedding.png"}


def pbmc_exploration(source, directory, seed):
    import h5py
    import numpy as np
    from scipy import sparse
    from threadpoolctl import threadpool_limits
    from mmagent.data import cell_splits, validate_counts
    from mmagent.preprocess import LSI

    file = source if source.is_file() else source / "counts.h5"
    with h5py.File(file) as handle:
        group = handle["matrix"]
        p, n = map(int, group["shape"][:])
        pointers = group["indptr"][:]
        tags = group["features/feature_type"].asstr()[:]
        train = np.flatnonzero(cell_splits(n, seed) == "train")
        sample = np.sort(np.random.default_rng(seed).choice(train, min(400, len(train)), replace=False))
        spans = [slice(int(pointers[row]), int(pointers[row + 1])) for row in sample]
        sampled = sparse.csr_matrix((np.concatenate([group["data"][span] for span in spans]),
                                     np.concatenate([group["indices"][span] for span in spans]),
                                     np.r_[0, np.cumsum([span.stop - span.start for span in spans])]),
                                    shape=(len(sample), p))
    validate_counts(sampled)
    results, detected = {}, []
    for tag, name in (("Gene Expression", "RNA"), ("Peaks", "ATAC")):
        matrix = sampled[:, tags == tag].tocsr()
        summary, depth = counts_summary(matrix)
        detected.append(depth > 0)
        try:
            if name == "ATAC":
                binary = matrix.copy()
                binary.data[:] = 1
                with threadpool_limits(limits=2):
                    lsi = LSI(12, seed, depth_correlation=2).fit(binary)
                    coordinates = lsi.transform(binary)
                summary["lsi_first_axis_association_with_detected_peaks"] = (
                    lsi.depth_r if np.isfinite(lsi.depth_r) else None)
                summary.update(explore_matrix(
                    coordinates, depth, directory / name, seed, count_data=False, title="PBMC ATAC", unit="cell",
                    depth_name="total ATAC counts",
                    input_description="PCA of train-fitted TF–IDF/LSI features"))
                summary["input_for_p1"] = "train-sample ATAC TF-IDF/LSI"
            else:
                summary.update(explore_matrix(
                    matrix, depth, directory / name, seed, count_data=True, title="PBMC RNA", unit="cell",
                    depth_name="total RNA counts",
                    input_description="Truncated SVD after library-size normalization and log1p"))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            summary.update(status="unavailable", reason=str(exc))
        results[name] = summary
    paired_fraction = float(np.mean(detected[0] & detected[1]))
    pbmc_data_overview(results, len(sample), len(train), paired_fraction, directory / "data_overview.png")
    return {"partition": "train", "sampled_train_cells": len(sample), "eligible_training_cells": len(train),
            "both_modalities_detected_fraction_in_sample": paired_fraction,
            "primary_figure": "exploration/data_overview.png",
            "modalities": results}


def spatial_exploration(source, directory, seed):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image
    from mmagent.data import donor_splits, read_st, spatial_files

    files = list(spatial_files(source))
    partitions = donor_splits(frame[1] for frame in files)
    train = [frame[0] for frame in files if partitions[frame[1]] == "train"]
    selected = train[0]
    _, _, counts, coords, path, _, _ = read_st(source, directory, slides={selected})[0]
    matrix = counts.sparse.to_coo().tocsr()
    summary, depth = counts_summary(matrix)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(depth), min(400, len(depth)), replace=False))
    try:
        summary.update(explore_matrix(
            matrix[sample], depth[sample], directory / "RNA", seed, count_data=True,
            title="Spatial RNA (previewed training slide)", unit="spot", depth_name="total RNA counts",
            input_description="Truncated SVD after library-size normalization and log1p"))
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        summary.update(status="unavailable", reason=str(exc))
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 400_000_000)
    with Image.open(path) as image:
        width, height = image.size
        image.thumbnail((950, 950))
        left.imshow(image.convert("RGB"), extent=(0, width, height, 0))
    x, y = coords["xaxis"].to_numpy(), coords["yaxis"].to_numpy()
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    left.scatter(x[inside], y[inside], s=1, c="cyan", alpha=.5)
    left.set(title="Spot registration", xlim=(0, width), ylim=(height, 0))
    colors = np.log1p(depth)
    label = "log(1 + RNA depth)"
    if summary["status"] == "completed":
        scores = np.loadtxt(directory / "RNA/truncated_svd/coordinates.csv", delimiter=",", skiprows=1, usecols=2)
        colors = np.full(len(depth), np.nan)
        colors[sample] = scores
        label = "RNA embedding axis 1"
    p = right.scatter(x[inside], y[inside], c=colors[inside], s=5)
    figure.colorbar(p, ax=right, label=label)
    right.set(title="RNA structure in tissue coordinates", aspect="equal", ylim=(height, 0), xlim=(0, width))
    figure.savefig(directory / "registration.png", dpi=135)
    return {"partition": "train", "training_slides": len(train), "previewed_training_slides": 1,
            "previewed_training_spots": len(depth), "sampled_embedding_spots": len(sample),
            "spots_inside_image_fraction": float(inside.mean()),
            "image_size_pixels": [width, height], "registration_figure": "exploration/registration.png", "RNA": summary}
