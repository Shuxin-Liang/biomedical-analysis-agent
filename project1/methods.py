import inspect
from importlib.util import find_spec

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from sklearn.decomposition import IncrementalPCA, PCA, TruncatedSVD
from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE, smacof
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import kneighbors_graph
from scipy import sparse


# Exact distance or eigensolver methods have lower row limits.
LIMITS = {"pca": 10000, "incremental_pca": 10000, "truncated_svd": 10000, "mds": 450,
          "isomap": 1800, "lle": 2500, "laplacian_eigenmaps": 6000,
          "diffusion_maps": 6000, "gplvm": 300, "tsne": 6000, "umap": 10000}
DENSE_CELLS = 5_000_000
LINEAR = {"pca", "incremental_pca", "truncated_svd"}


def catalog(x):
    n, p = x.shape
    large = n * p > DENSE_CELLS
    is_sparse = sparse.issparse(x)
    neighbors = min(30, max(5, round(n ** .5)), n - 1)
    graph = {"n_neighbors": neighbors}
    working = min(30, n - 1, p - 1) if is_sparse or p > 60 else None
    if working is not None and working < 2:
        working = None
    nonlinear = {"pre_reduce_to": working} if working is not None else {}
    specs = {
        "pca": ({}, "Linear baseline with explained variance."),
        "incremental_pca": ({"batch_size": min(n, max(64, min(256, 2_000_000 // p)))},
                            "Batched PCA for a larger dense matrix."),
        "truncated_svd": ({"n_iter": 7}, "Uncentered linear baseline that preserves sparse storage."),
        "mds": ({**nonlinear, "max_iter": 120}, "Metric stress targets pairwise distances at modest sample sizes."),
        "isomap": ({**nonlinear, **graph}, "Geodesic distances model global manifold geometry when the neighbor graph is connected."),
        "lle": ({**nonlinear, **graph, "reg": .001}, "Local linear reconstruction models a connected manifold."),
        "laplacian_eigenmaps": ({**nonlinear, **graph}, "Heat-kernel graph embedding prioritizes neighborhoods."),
        "diffusion_maps": ({**nonlinear, **graph, "diffusion_time": 2},
                           "Diffusion geometry aggregates connectivity over short graph paths."),
        "gplvm": ({**nonlinear, "length_scale": 1.0, "noise_variance": .1, "max_iter": 60},
                  "A two-dimensional Gaussian process latent-variable model for smaller samples."),
        "tsne": ({**nonlinear, "perplexity": min(35.0, max(2.0, (n - 1) / 4)), "max_iter": 750},
                 "Local visualization using adaptive neighborhood probabilities."),
        "umap": ({**nonlinear, **graph, "min_dist": .15}, "A neighborhood graph layout for local structure."),
    }
    available = {}
    for method, (parameters, reason) in specs.items():
        if n > LIMITS[method] or (method in {"pca", "incremental_pca"} and is_sparse):
            continue
        if method == "umap" and find_spec("umap") is None:
            continue
        if method in {"pca", "incremental_pca"} and large:
            continue
        if method not in LINEAR and (is_sparse or large) and working is None:
            continue
        if n < 10 and method not in LINEAR | {"mds"}:
            continue
        available[method] = {"method": method, "parameters": parameters, "reason": reason}
    return available


def linear_probe(x, seed, available):
    n, p = x.shape
    # A bounded fit provides a scale-free signal for deciding whether to compare nonlinear methods.
    rows = np.sort(np.random.default_rng(seed).choice(n, min(n, 500), replace=False))
    probe = x[rows]
    if sparse.issparse(x) or "pca" not in available:
        estimator = TruncatedSVD(n_components=2, n_iter=5, random_state=seed)
    else:
        estimator = PCA(n_components=2, svd_solver="randomized", random_state=seed)
    estimator.fit(probe)
    ratio = float(np.sum(estimator.explained_variance_ratio_))
    return ratio if np.isfinite(ratio) else None


def propose(x, seed, geometry, max_methods, requested=None):
    available = catalog(x)
    if not available:
        raise ValueError("No installed method can run within the data-size limits.")
    ratio = linear_probe(x, seed, available)
    n, p = x.shape
    baseline = ("truncated_svd" if sparse.issparse(x) or "pca" not in available else
                "incremental_pca" if n * p >= 600_000 else "pca")
    if requested is not None:
        if not 1 <= len(requested) <= max_methods or len(set(requested)) != len(requested):
            raise ValueError("Explicit methods must be unique and fit the candidate budget.")
        excluded = set(requested) - set(available)
        if excluded:
            raise ValueError(f"Methods outside the current data-size or installation limits: {', '.join(sorted(excluded))}.")
        selected = list(requested)
        reason = "Used the requested methods within the data-size constraints."
    else:
        local = ["umap", "laplacian_eigenmaps", "tsne", "diffusion_maps", "lle"]
        global_methods = ["mds", "isomap", "diffusion_maps"]
        if geometry == "global":
            alternatives = global_methods + local
        elif geometry == "local":
            alternatives = local + global_methods
        elif ratio is not None and ratio >= .80:
            alternatives = []
        else:
            alternatives = [local[0], *global_methods, *local[1:]]
        selected = [baseline, *(name for name in alternatives if name in available and name != baseline)][:max_methods]
        reason = ("The linear probe retained at least 80% of its input variance, so the automatic plan uses a linear method."
                  if geometry == "auto" and not alternatives else
                  "Compared bounded candidates chosen for the requested geometry, input size and linear probe.")
    return {"origin": "explicit" if requested else "data_rules", "geometry": geometry,
            "linear_probe_variance_ratio": ratio, "rationale": reason,
            "candidates": [available[name] for name in selected]}, available


def heat_graph(x, neighbors):
    distances = kneighbors_graph(x, neighbors, mode="distance", include_self=False, n_jobs=1)
    positive = distances.data[distances.data > 0]
    if not positive.size:
        raise ValueError("All neighbor distances are zero.")
    sigma = np.median(positive)
    distances.data = np.exp(-np.square(distances.data / sigma) / 2).clip(1e-12)
    affinity = distances.maximum(distances.T)
    components = connected_components(affinity, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"The neighbor graph has {components} disconnected components.")
    return affinity


def graph_coordinates(x, neighbors, seed, diffusion_time=None):
    affinity = heat_graph(x, neighbors)
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    if diffusion_time is not None:
        inverse = diags(1 / degree)
        affinity = inverse @ affinity @ inverse   # anisotropic diffusion kernel, alpha=1
        degree = np.asarray(affinity.sum(axis=1)).ravel()
    normalize = diags(1 / np.sqrt(degree))
    symmetric = normalize @ affinity @ normalize
    values, vectors = eigsh(symmetric, k=3, which="LA", v0=np.random.default_rng(seed).normal(size=len(degree)))
    ids = np.argsort(values)[::-1][1:3]
    coordinates = vectors[:, ids] / np.sqrt(degree[:, None])
    if diffusion_time is not None:
        coordinates *= values[ids] ** diffusion_time
    return coordinates


def gp_latent(x, initial, *, length_scale, noise_variance, max_iter):
    x = x - x.mean(axis=0)
    n, p = x.shape
    identity = np.eye(n)
    scale2 = length_scale ** 2
    initial = initial / max(float(initial.std()), 1e-8)

    def loss_gradient(flat):
        z = flat.reshape(n, 2)
        kernel = np.exp(-cdist(z, z, "sqeuclidean") / (2 * scale2))
        factor = cho_factor(kernel + identity * noise_variance, check_finite=False)
        alpha = cho_solve(factor, x, check_finite=False)
        covariance_gradient = .5 * (p * cho_solve(factor, identity, check_finite=False) - alpha @ alpha.T)
        weights = covariance_gradient * kernel
        grad = 2 * (weights @ z - weights.sum(axis=1)[:, None] * z) / scale2 + .01 * z
        loss = .5 * np.sum(x * alpha) + p * np.log(factor[0].diagonal()).sum() + .005 * np.sum(z * z)
        return loss, grad.ravel()

    result = minimize(loss_gradient, initial.ravel(), method="L-BFGS-B", jac=True,
                      options={"maxiter": max_iter})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError("GPLVM optimization produced nonfinite output.")
    return result.x.reshape(n, 2), {"converged": bool(result.success), "iterations": int(result.nit),
                                    "objective": float(result.fun), "optimizer_status": str(result.message)}


def embed(x, candidate, seed):
    method = candidate["method"]
    params = dict(candidate["parameters"])
    pre_reduce = params.pop("pre_reduce_to", None)
    diagnostic = {}
    if pre_reduce:
        projection = (TruncatedSVD if sparse.issparse(x) else PCA)(n_components=pre_reduce, random_state=seed)
        x = projection.fit_transform(x)
        diagnostic["pre_reduction_variance_ratio"] = float(projection.explained_variance_ratio_.sum())
    elif sparse.issparse(x) and method != "truncated_svd":
        x = x.toarray()
    if method in LINEAR:
        estimator = {"pca": PCA, "incremental_pca": IncrementalPCA,
                     "truncated_svd": TruncatedSVD}[method]
        options = {} if method == "incremental_pca" else {"random_state": seed}
        estimator = estimator(n_components=2, **options, **params)
        coordinates = estimator.fit_transform(x)
        diagnostic["explained_variance_ratio"] = estimator.explained_variance_ratio_.tolist()
    elif method == "mds":
        metric_argument = "metric_mds" if "metric_mds" in inspect.signature(smacof).parameters else "metric"
        coordinates, stress = smacof(pairwise_distances(x), n_components=2, n_init=1, random_state=seed,
                                     **params, **{metric_argument: True})
        diagnostic["stress"] = float(stress)
    elif method == "isomap":
        heat_graph(x, params["n_neighbors"])
        coordinates = Isomap(n_components=2, n_jobs=1, **params).fit_transform(x)
    elif method == "lle":
        heat_graph(x, params["n_neighbors"])
        coordinates = LocallyLinearEmbedding(n_components=2, random_state=seed, **params).fit_transform(x)
    elif method in {"laplacian_eigenmaps", "diffusion_maps"}:
        coordinates = graph_coordinates(x, params["n_neighbors"], seed, params.get("diffusion_time"))
    elif method == "gplvm":
        coordinates, details = gp_latent(x, PCA(n_components=2, random_state=seed).fit_transform(x), **params)
        diagnostic.update(details)
    elif method == "tsne":
        coordinates = TSNE(n_components=2, init="pca", random_state=seed, n_jobs=1, **params).fit_transform(x)
    elif method == "umap":
        from umap import UMAP

        coordinates = UMAP(n_components=2, init="random", random_state=seed, n_jobs=1, **params).fit_transform(x)
    else:
        raise ValueError(f"Unknown method: {method}")
    if coordinates.shape != (x.shape[0], 2) or not np.isfinite(coordinates).all():
        raise ValueError("Embedding shape or values are invalid.")
    if not np.any(np.std(coordinates, axis=0) > 1e-12):
        raise ValueError("Embedding collapsed to constant coordinates.")
    return coordinates, diagnostic
