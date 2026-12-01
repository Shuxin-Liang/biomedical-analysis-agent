"""Train-only Ridge baseline for either detected pairing."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .data import dense
from .preprocess import LSI


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class RidgeModel:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def fit(self, data):
        train = data.rows("train")
        x, y = data.x[train], dense(data.y[train])
        self.atac = sparse.issparse(x)
        self.input_transform = (LSI(self.cfg["latent_dim"], self.seed) if self.atac
                                else StandardScaler())
        z = self.input_transform.fit(x).transform(x)
        self.estimator = Ridge(alpha=self.cfg["alpha"]).fit(z, y)
        self.rna_scaler = StandardScaler().fit(y)
        d = min(self.cfg["latent_dim"], min(y.shape) - 1)
        self.rna_projection = PCA(n_components=d, random_state=self.seed, svd_solver="randomized")
        normalized_rna = self.rna_scaler.transform(y)
        self.rna_projection.fit(normalized_rna)
        if self.atac:
            self.atac_projection = Ridge(alpha=self.cfg["alpha"]).fit(
                self.rna_projection.transform(normalized_rna), z)
        self.history = []
        self.parameters = self.estimator.coef_.size + self.estimator.intercept_.size
        return self

    def predict(self, x):
        return np.maximum(0, self.estimator.predict(self.input_transform.transform(x))).astype(np.float32)

    def embed(self, x):
        if self.atac:
            return self.input_transform.transform(x)
        return self.embed_rna(self.predict(x))

    def embed_rna(self, y):
        return self.rna_projection.transform(self.rna_scaler.transform(dense(y)))

    def paired_embedding(self, x, counts, y):
        rna_proxy = self.atac_projection.predict(self.embed_rna(y))
        return l2(l2(self.embed(x)) + l2(rna_proxy))
