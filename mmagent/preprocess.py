"""Frozen train-only transforms and RNA reference labeling."""
import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from .data import dense, hvg, normalize, totals


class LSI:
    def __init__(self, n, seed, depth_correlation=0.8):
        self.n, self.seed, self.depth_correlation = n, seed, depth_correlation

    def tfidf(self, x):
        depth = totals(x)
        inv = np.divide(1.0, depth, out=np.zeros_like(depth, dtype=np.float64), where=depth > 0)
        weighted = x.multiply(inv[:, None]).multiply(self.idf).tocsr()
        weighted.data = np.log1p(10000 * weighted.data)
        return weighted

    def fit(self, train):
        self.idf = train.shape[0] / np.maximum(1, train.getnnz(axis=0))
        d = min(self.n, min(train.shape) - 1)
        if d < 1:
            raise ValueError("LSI has insufficient rank")
        self.svd = TruncatedSVD(d, n_iter=7, random_state=self.seed)
        z = self.svd.fit_transform(self.tfidf(train))
        depth = np.log1p(totals(train))
        self.depth_r = float(np.corrcoef(z[:, 0], depth)[0, 1]) if np.std(depth) else 0.
        self.drop = int(d > 1 and abs(self.depth_r) > self.depth_correlation)
        return self

    def transform(self, x):
        return self.svd.transform(self.tfidf(x))[:, self.drop:].astype(np.float32)


class RNAProjection:
    def __init__(self, n_hvg, n_pcs, seed):
        self.n_hvg, self.n_pcs, self.seed = n_hvg, n_pcs, seed

    def fit(self, y):
        self.columns = hvg(y, self.n_hvg)
        self.scaler = StandardScaler()
        scaled = self.scaler.fit_transform(dense(y[:, self.columns]))
        d = min(self.n_pcs, min(scaled.shape) - 1)
        self.pca = PCA(d, random_state=self.seed, svd_solver="randomized").fit(scaled)
        return self

    def transform(self, y):
        return self.pca.transform(self.scaler.transform(dense(y[:, self.columns]))).astype(np.float32)


class RNAReference:
    def __init__(self, settings, dictionary, seed):
        self.cfg, self.dictionary, self.seed = settings, dictionary, seed

    def fit(self, data):
        cfg = self.cfg
        tr = data.rows("train")
        self.proj = RNAProjection(2000, 30, self.seed).fit(data.y[tr])
        self.ztrain = self.proj.transform(data.y[tr])
        n = min(cfg["neighbors"], len(tr) - 1)
        if cfg["clusterer"] == "leiden":
            import anndata as ad
            import scanpy as sc

            a = ad.AnnData(self.ztrain)
            sc.pp.neighbors(a, n_neighbors=n, use_rep="X", random_state=self.seed)
            sc.tl.leiden(a, resolution=cfg["resolution"], random_state=self.seed,
                         flavor="igraph", n_iterations=2, directed=False)
            self.clusters = a.obs["leiden"].astype(str).to_numpy()
        elif cfg["clusterer"] == "kmeans":
            self.clusters = KMeans(n_clusters=min(12, len(tr) - 1), n_init=20,
                                   random_state=self.seed).fit_predict(self.ztrain).astype(str)
        else:
            raise ValueError("Annotation clusterer must be leiden or kmeans")
        self.knn = KNeighborsClassifier(n_neighbors=n).fit(self.ztrain, self.clusters)
        # The extra neighbor excludes the reference cell itself when calibrating distances.
        d, _ = self.knn.kneighbors(self.ztrain, n_neighbors=n + 1)
        self.max_distance = float(np.quantile(d[:, -1], cfg["distance_quantile"]))
        self.mapping, self.evidence = self.annotate(data.marker_counts[tr], data.marker_symbols)
        return self

    def annotate(self, counts, symbols):
        marker_order = sorted({g for item in self.dictionary["types"].values()
                               for k in ("positive", "negative") for g in item.get(k, [])})
        by_symbol = {g: np.flatnonzero(symbols == g) for g in marker_order}
        observed = [g for g in marker_order if by_symbol[g].size]
        if not observed:
            raise ValueError("No marker genes found in reference RNA")
        raw = np.column_stack([totals(counts[:, by_symbol[g]]) for g in observed])
        logged = np.log1p(raw * (10000 / totals(counts))[:, None])
        standardized = StandardScaler().fit_transform(logged).clip(-5, 5)
        mapping, evidence = {}, {}
        cfg = self.cfg
        for cluster in sorted(set(self.clusters)):
            within = self.clusters == cluster
            if within.all():
                mapping[cluster] = "unknown"
                evidence[cluster] = {"reason": "no_other_reference_cluster"}
                continue
            pct = (raw[within] > 0).mean(axis=0)
            delta = logged[within].mean(axis=0) - logged[~within].mean(axis=0)
            mean_z = standardized[within].mean(axis=0)
            pos_evidence = {g for g, p, diff in zip(observed, pct, delta)
                            if p >= cfg["marker_pct"] and diff > 0}
            score, supported, conflicts = {}, {}, {}
            for label, item in self.dictionary["types"].items():
                pos = [i for i, g in enumerate(observed) if g in item["positive"]]
                neg = [i for i, g in enumerate(observed) if g in item.get("negative", [])]
                if not pos:
                    continue
                supported[label] = sorted(set(item["positive"]) & pos_evidence)
                conflicts[label] = sorted(set(item.get("conflict", [])) & pos_evidence)
                score[label] = float(mean_z[pos].mean() - (mean_z[neg].mean() if neg else 0))
            ordered = sorted(score, key=lambda t: (-score[t], t))
            best = ordered[0]
            margin = score[best] - score[ordered[1]] if len(ordered) > 1 else math.inf
            reason = ("marker_conflict" if len(conflicts[best]) >= cfg["min_positive"]
                      else "insufficient_markers" if len(supported[best]) < cfg["min_positive"]
                      else "low_score_or_margin" if score[best] <= 0 or margin < cfg["marker_margin"]
                      else "accepted")
            mapping[cluster] = best if reason == "accepted" else "unknown"
            evidence[cluster] = {"scores": score, "support": supported, "conflicts": conflicts,
                                 "reason": reason, "size": int(within.sum()),
                                 "marker_stats": {g: {"detected_fraction": float(p), "mean_delta": float(d)}
                                                  for g, p, d in zip(observed, pct, delta)}}
        return mapping, evidence

    def label(self, data, rows, training=False):
        if training:
            if not np.array_equal(rows, data.rows("train")):
                raise ValueError("Training labels are defined only for the reference cells")
            clusters = self.clusters
            keep = np.ones(len(rows), dtype=bool)
            confidence = np.ones(len(rows))
            distance = np.zeros(len(rows))
        else:
            z = self.proj.transform(data.y[rows])
            distances, _ = self.knn.kneighbors(z)
            distance = distances[:, -1]
            confidence = self.knn.predict_proba(z).max(axis=1)
            clusters = self.knn.predict(z)
            keep = (distance <= self.max_distance) & (confidence >= self.cfg["min_vote"])
        labels = [self.mapping[c] if accepted else "unknown" for c, accepted in zip(clusters, keep)]
        reasons = [self.evidence[c]["reason"] if accepted else "low_reference_confidence"
                   for c, accepted in zip(clusters, keep)]
        return pd.DataFrame({"id": data.obs.iloc[rows].id.to_numpy(), "cluster_id": clusters,
                             "cluster_source": "train_RNA_" + self.cfg["clusterer"],
                             "agent_cell_type": labels, "reference_vote": confidence,
                             "reference_distance": distance, "reason": reasons})
