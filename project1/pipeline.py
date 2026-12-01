import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from .data import describe, prepare
from .methods import embed, propose


GEOMETRIES = ("auto", "local", "global")
LOCAL_METRICS = ("trustworthiness", "continuity", "knn_overlap")


def local_score(metrics):
    return float(np.mean([metrics[key] for key in LOCAL_METRICS]))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def ranks(distances):
    matrix = distances.copy()
    np.fill_diagonal(matrix, np.inf)
    order = np.argsort(matrix, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(rank))[:, None], order] = np.arange(1, len(rank) + 1)
    return order, rank


class Evaluator:
    def __init__(self, matrix, seed, geometry):
        n = matrix.shape[0]
        self.rows = np.sort(np.random.default_rng(seed + 17).choice(n, min(n, 400), replace=False))
        reference = pairwise_distances(matrix[self.rows])
        self.distances = squareform(reference, checks=False)
        self.geometry = geometry
        self.k = min(10, (len(self.rows) - 1) // 3)
        order, self.reference_rank = ranks(reference)
        self.reference_neighbors = order[:, :self.k]

    def measure(self, embedding):
        distances = pairwise_distances(embedding[self.rows])
        order, rank = ranks(distances)
        n, k = len(self.rows), self.k
        anchors = np.arange(n)[:, None]
        intrusions = np.maximum(self.reference_rank[anchors, order[:, :k]] - k, 0)
        exclusions = np.maximum(rank[anchors, self.reference_neighbors] - k, 0)
        normalization = 2 / (n * k * (2 * n - 3 * k - 1))
        trust = 1 - normalization * intrusions.sum()
        continuity = 1 - normalization * exclusions.sum()
        overlap = np.mean(intrusions == 0)
        distances = squareform(distances, checks=False)
        rho = (float(spearmanr(self.distances, distances).statistic)
               if np.ptp(self.distances) and np.ptp(distances) else None)
        # Each candidate is measured on the same seeded rows and preprocessed input geometry.
        global_score = (rho + 1) / 2 if rho is not None else None
        metrics = {"trustworthiness": float(trust), "continuity": float(continuity),
                   "knn_overlap": float(overlap), "distance_spearman": rho}
        local = local_score(metrics)
        global_weight = {"auto": .5, "local": 0, "global": 1}[self.geometry]
        score = local if global_score is None else (1 - global_weight) * local + global_weight * global_score
        return {**metrics, "ranking_score": float(score)}


def write_embedding(directory, coordinates, dataset, rows, method):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = np.asarray(dataset.labels).astype(str)[rows] if dataset.labels is not None else None
    ids = np.asarray(dataset.row_ids)[rows]
    with (directory / "coordinates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_row", "row_id", "x", "y"] + (["label"] if labels is not None else []))
        for index, (row, row_id, (x, y)) in enumerate(zip(rows, ids, coordinates, strict=True)):
            writer.writerow([row, row_id, x, y] + ([labels[index]] if labels is not None else []))
    figure = Figure(figsize=(6.5, 5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    levels = np.unique(labels) if labels is not None else []
    if 1 < len(levels) <= 12:
        for label in levels:
            ax.scatter(*coordinates[labels == label].T, s=11, alpha=.68, label=str(label)[:45], rasterized=True)
        ax.legend(title="Supplied labels", fontsize="small", ncols=2)
    else:
        ax.scatter(*coordinates.T, s=11, alpha=.65, rasterized=True)
    ax.set(xlabel="Dimension 1", ylabel="Dimension 2", title=method.replace("_", " ").upper())
    figure.savefig(directory / "embedding.png", dpi=150)


def render_report(path, source, profile, preprocessing, plan, result):
    rows = ["# Project 1 · Exploratory dimensionality reduction", "", f"Dataset — {source}", "",
            f"Analyzed {preprocessing['used_rows']:,} of {profile['samples']:,} rows and "
            f"{preprocessing['output_features']:,} features after preprocessing. The input had "
            f"{profile['numeric_features']:,} numeric and {profile['categorical_features']:,} categorical features "
            f"with {profile['missing_fraction']:.1%} missing entries.", "", "## Preprocessing", "",
            *(f"- {step}" for step in preprocessing["steps"]), "", "## Selected methods and parameters", "",
            plan["rationale"], "", f"Planning source — `{plan['origin']}`. Evaluation target — `{plan['geometry']}`.", ""]
    for candidate in plan["candidates"]:
        params = ", ".join(f"{k}={v}" for k, v in candidate["parameters"].items()) or "default settings"
        rows.append(f"- **{candidate['method']}** ({params}). {candidate['reason']}")
    rows.extend(["", "## Embedding evaluation", "",
                 f"All candidates used the same {result['evaluation_rows']} evaluation rows and "
                 f"{result['neighbors']}-nearest-neighbor definition. The reference is the preprocessed input.", "",
                 "| Method | Trustworthiness | Continuity | kNN overlap | Distance Spearman | Ranking score |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for trial in result["trials"]:
        if trial["status"] == "ok":
            m = trial["metrics"]
            values = [f"{value:.3f}" if value is not None else "—" for value in m.values()]
            rows.append(f"| [{trial['method']}]({trial['method']}/embedding.png) | {' | '.join(values)} |")
        else:
            rows.append(f"| {trial['method']} (failed) | — | — | — | — | — |")
    if result["winner"]:
        winner = result["winner"]
        rows.extend(["", f"**Recommended embedding — {winner}.**", "",
                     f"[Coordinates]({winner}/coordinates.csv) · [Scatterplot]({winner}/embedding.png)"])
        ranked = [trial for trial in result["trials"] if trial["status"] == "ok"]
        if len(ranked) > 1:
            local = max(ranked, key=lambda row: local_score(row["metrics"]))
            globally_scored = [row for row in ranked if row["metrics"]["distance_spearman"] is not None]
            if globally_scored:
                global_best = max(globally_scored, key=lambda row: row["metrics"]["distance_spearman"])
                rows.extend(["", f"{local['method']} scored highest for neighborhood preservation "
                             f"({local_score(local['metrics']):.3f}). {global_best['method']} had the highest "
                             f"pairwise-distance Spearman correlation ({global_best['metrics']['distance_spearman']:.3f})."])
    rows.extend(["", "## Interpretation limits", "",
                 "- These scores describe geometry within the observed sample. They provide no held-out performance estimate.",
                 "- Labels color the plots and appear as coordinate metadata. Model ranking uses unsupervised metrics.",
                 "- Apparent visual clusters are hypotheses for follow-up analysis.", "",
                 "[Data profile](dataset_profile.json) · [Preprocessing](preprocessing.json) · "
                 "[Plan](plan.json) · [Metrics, warnings and failures](metrics.json)", ""])
    path.write_text("\n".join(rows), encoding="utf-8")


def analyze(dataset, output, *, seed=42, geometry="auto", max_methods=3, max_samples=2000,
            counts=False, methods=None, planner=None, threads=2, report_name="report.md"):
    if geometry not in GEOMETRIES or not 1 <= max_methods <= 11 or not 5 <= max_samples <= 10000 or threads < 1 or seed < 0:
        raise ValueError("Set a supported geometry, 1–11 methods, 5–10,000 rows, positive threads and a nonnegative seed.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    profile = describe(dataset)
    write_json(output / "dataset_profile.json", profile)
    with threadpool_limits(limits=threads):
        matrix, rows, preprocessing = prepare(dataset, profile, seed=seed, max_samples=max_samples, counts=counts)
        write_json(output / "preprocessing.json", preprocessing)
        plan, available = propose(matrix, seed, geometry, max_methods, methods)
        if planner is not None:
            plan = planner(profile, preprocessing, plan, available, max_methods)
        write_json(output / "plan.json", {**plan, "seed": seed})
        evaluator = Evaluator(matrix, seed, plan["geometry"])
        trials = []
        for candidate in plan["candidates"]:
            method = candidate["method"]
            directory = output / method
            directory.mkdir()
            start = time.monotonic()
            try:
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    coordinates, details = embed(matrix, candidate, seed)
                    metrics = evaluator.measure(coordinates)
                    write_embedding(directory, coordinates, dataset, rows, method)
                trial = {"status": "ok", "metrics": metrics, "diagnostics": details,
                         "warnings": [str(item.message) for item in recorded]}
            except Exception as exc:
                trial = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            trials.append({"method": method, "seconds": round(time.monotonic() - start, 3), **trial})
        best = max((item for item in trials if item["status"] == "ok"),
                   key=lambda item: item["metrics"]["ranking_score"], default=None)
    result = {"status": "completed" if best else "failed", "plan": plan, "evaluation_rows": len(evaluator.rows),
              "neighbors": evaluator.k, "evaluation_source_rows": rows[evaluator.rows].tolist(),
              "winner": best["method"] if best else None, "trials": trials}
    write_json(output / "metrics.json", result)
    render_report(output / report_name, dataset.source, profile, preprocessing, plan, result)
    return result
