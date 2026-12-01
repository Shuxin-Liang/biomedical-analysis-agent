"""Common expression scores, frozen linear classification, and per-slide clustering."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, classification_report
from sklearn.metrics import confusion_matrix, f1_score, normalized_mutual_info_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import dense


def mean_or_none(x):
    x = np.asarray(x)
    valid = np.isfinite(x)
    return float(x[valid].mean()) if valid.any() else None


def regression(y, pred, subsets=None, summary_only=False):
    """Compute PCC/R² by fixed tiles without a second full dense truth matrix."""
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Predictions must be finite and match the common target schema")
    n, cols = y.shape
    pc, r2 = np.full(cols, np.nan), np.full(cols, np.nan)
    degenerate, sse_total = 0, 0.
    for k in range(0, cols, 512):
        sl = slice(k, k + 512)
        a, b = dense(y[:, sl]).astype(np.float64), pred[:, sl].astype(np.float64)
        u, v = a - a.mean(0), b - b.mean(0)
        uu, vv = np.sum(u*u, axis=0), np.sum(v*v, axis=0)
        cov = np.sum(u*v, axis=0)
        valid = uu > 0
        value = np.divide(cov, np.sqrt(uu*vv), out=np.zeros_like(uu), where=valid & (vv > 0))
        pc[sl] = np.where(valid, value.clip(-1, 1), np.nan)
        degenerate += int((valid & (vv == 0)).sum())
        ss = np.sum((a-b)**2, axis=0)
        sse_total += float(ss.sum())
        if not summary_only:
            r2[sl] = 1 - np.divide(ss, uu, out=np.full_like(uu, np.nan), where=valid)
    result = {"gene_pearson": mean_or_none(pc), "genes_scored": int(np.isfinite(pc).sum()),
              "genes_constant_truth": int(np.isnan(pc).sum()), "genes_constant_prediction": degenerate,
              "mse": sse_total / (n * cols)}
    if summary_only:
        return result
    cell = []
    for k in range(0, n, 128):
        a = dense(y[k:k+128]).astype(np.float64)
        b = pred[k:k+128].astype(np.float64)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        uu, vv = np.sum(a*a, axis=1), np.sum(b*b, axis=1)
        dot = np.sum(a*b, axis=1)
        value = np.divide(dot, np.sqrt(uu*vv), out=np.zeros_like(dot), where=(uu > 0) & (vv > 0))
        cell.extend(np.where(uu > 0, value.clip(-1, 1), np.nan))
    result.update({"cell_pearson": mean_or_none(cell), "cells_scored": int(np.isfinite(cell).sum()),
                   "mean_gene_r2": mean_or_none(r2),
                   "gene_pearson_median": float(np.nanmedian(pc)) if np.isfinite(pc).any() else None,
                   "gene_pearson_q90": float(np.nanquantile(pc, .9)) if np.isfinite(pc).any() else None,
                   "subsets": {name: mean_or_none(pc[idx]) for name, idx in (subsets or {}).items()}})
    return result, pd.DataFrame({"pearson": pc, "r2": r2})


def spatial_expression(y, pred, slides, subsets=None, summary_only=False):
    metrics, gene_tables = {}, {}
    for slide in sorted(set(slides)):
        idx = np.flatnonzero(slides == slide)
        score = regression(y[idx], pred[idx], subsets, summary_only)
        if summary_only:
            metrics[slide] = score
        else:
            metrics[slide], gene_tables[slide] = score
            flat = y[idx].ravel().astype(np.float64)
            denominator = np.sum((flat-flat.mean())**2)
            metrics[slide]["r2_flat"] = (1 - np.sum((flat-pred[idx].ravel())**2) / denominator
                                         if denominator > 0 else None)
    scored = [m["gene_pearson"] for m in metrics.values() if m["gene_pearson"] is not None]
    output = {"gene_pearson": float(np.mean(scored)) if scored else None, "per_slide": metrics,
              "mse": float(np.mean([m["mse"] for m in metrics.values()]))}
    if not summary_only:
        for key in ("r2_flat", "gene_pearson_median", "gene_pearson_q90"):
            vals = [m[key] for m in metrics.values() if m[key] is not None]
            output[key] = float(np.mean(vals)) if vals else None
        output["subsets"] = {}
        for key in subsets or {}:
            vals = [m["subsets"][key] for m in metrics.values() if m["subsets"][key] is not None]
            output["subsets"][key] = float(np.mean(vals)) if vals else None
        return output, pd.concat(gene_tables, names=["slide", "gene_index"]).reset_index()
    return output


def fit_classifier(x_tr, labels_tr, x_va, labels_va, seed, grid):
    keep_tr, keep_va = labels_tr != "unknown", labels_va != "unknown"
    classes = sorted(set(labels_tr[keep_tr]))
    if len(classes) < 2:
        return None, {"status": "fewer_than_two_reference_types", "classes": classes}
    if not keep_va.any():
        return None, {"status": "no_annotated_validation_cells", "classes": classes}
    scores = {}
    best, chosen = -np.inf, None
    for c in sorted(grid):
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight="balanced", random_state=seed, max_iter=1000))
        model.fit(x_tr[keep_tr], labels_tr[keep_tr])
        pred = model.predict(x_va[keep_va])
        score = f1_score(labels_va[keep_va], pred, labels=classes, average="macro", zero_division=0)
        scores[str(c)] = float(score)
        if score > best:
            best, chosen, chosen_c = score, model, c
    return chosen, {"classes": classes, "validation_macro_f1": float(best), "grid": scores,
                    "chosen_c": chosen_c}


def classification(y, pred, classes):
    keep = y != "unknown"
    support = {label: int(np.sum(y == label)) for label in classes}
    report = {"coverage": float(keep.mean()), "support": support, "unknown": int((~keep).sum())}
    if keep.any():
        report.update({"macro_f1": f1_score(y[keep], pred[keep], labels=classes, average="macro", zero_division=0),
                       "accuracy": accuracy_score(y[keep], pred[keep]),
                       "per_type": {k: v for k, v in classification_report(
                           y[keep], pred[keep], labels=classes, zero_division=0, output_dict=True).items() if k in classes},
                       "confusion": confusion_matrix(y[keep], pred[keep], labels=classes).tolist()})
    return report


def cluster(z, k, seed):
    if len(z) < k:
        raise ValueError("Fewer qualified spots than configured clusters")
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(z)


def spatial_labels(obs):
    truth = np.full(len(obs), "unknown", dtype=object)
    for _, positions in obs.groupby("slide", sort=False).indices.items():
        group = obs.iloc[positions]
        frame = pd.read_csv(group.label_file.iloc[0], index_col=0, dtype=str)
        if not frame.index.is_unique or frame.empty:
            raise ValueError(f"Invalid STimage label file: {group.label_file.iloc[0]}")
        label_col = next((c for c in ("V2", "layer_guess_reordered", "label", "annotation")
                          if c in frame), None)
        if label_col is None and frame.shape[1] == 1:
            label_col = frame.columns[0]
        if label_col is None:
            raise ValueError("Cannot identify the STimage region annotation column")
        labels = frame[label_col].reindex(group.source_id).fillna("unknown").str.strip()
        labels = labels.mask(labels.str.lower().isin(["", "na", "nan", "unknown"]), "unknown")
        if not (labels != "unknown").any():
            raise ValueError(f"Slide {group.slide.iloc[0]}: no region annotations matched spot IDs")
        truth[positions] = labels.to_numpy()
    return truth


def cluster_scores(labels, predicted, k):
    ok = labels != "unknown"
    if not ok.any():
        raise ValueError("Cannot score a slice without region labels")
    y, p = labels[ok], predicted[ok]
    return {"ari": adjusted_rand_score(y, p), "nmi": normalized_mutual_info_score(y, p, average_method="arithmetic"),
            "k": k, "n_spots": len(labels), "n_annotated": int(ok.sum()), "coverage": float(ok.mean()),
            "n_true_classes": len(set(y))}
