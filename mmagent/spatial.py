"""STimage fixed image encoder, BLEEP-style retrieval, and shared-decoder candidate."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from .native import batches, state, tensor, validate_weights


class ClipFeatures:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.model = None

    @torch.no_grad()
    def extract(self, slide, coords, image_path, cached):
        cache_key = hashlib.sha256(coords[["xaxis", "yaxis", "r"]].to_csv().encode())
        cache_key.update(f"{self.cfg['clip_model']}:{self.cfg['clip_revision']}".encode())
        # Hash the source image to invalidate cached features when an image changes.
        with open(image_path, "rb") as f:
            cache_key.update(hashlib.file_digest(f, "sha256").digest())
        fingerprint = cache_key.hexdigest()
        if cached.exists():
            with np.load(cached, allow_pickle=False) as old:
                if old["fingerprint"].item() == fingerprint and np.array_equal(old["ids"], coords.index.to_numpy(str)):
                    return old["x"]
        if self.model is None:
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

            kwargs = {"revision": self.cfg["clip_revision"]}
            self.model = CLIPVisionModelWithProjection.from_pretrained(self.cfg["clip_model"], **kwargs)
            self.model.to(self.device).eval().requires_grad_(False)
            self.processor = CLIPImageProcessor.from_pretrained(self.cfg["clip_model"], **kwargs)
        Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 400_000_000)
        with Image.open(image_path) as original:
            rgb = original.convert("RGB")
        xyz = coords[["xaxis", "yaxis", "r"]].to_numpy(dtype=float)
        if (not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any()
                or (xyz[:, :2] < 0).any()
                or (xyz[:, 0] >= rgb.width).any() or (xyz[:, 1] >= rgb.height).any()):
            raise ValueError(f"Slide {slide}: invalid spot centers or radius in image coordinates")
        result, borders = [], 0
        for idx in batches(np.arange(len(xyz)), self.cfg["clip_batch_size"]):
            patches = []
            for x, y, r in xyz[idx]:
                box = (round(x-r), round(y-r), round(x+r), round(y+r))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"Slide {slide}: rounded crop is empty")
                borders += int(box[0] < 0 or box[1] < 0 or box[2] > rgb.width or box[3] > rgb.height)
                patches.append(rgb.crop(box).resize((224, 224), Image.Resampling.BICUBIC))
            inputs = self.processor(images=patches, return_tensors="pt")
            result.append(self.model(pixel_values=inputs.pixel_values.to(self.device)).image_embeds.cpu().numpy())
        cached.parent.mkdir(parents=True, exist_ok=True)
        x = np.concatenate(result)
        np.savez_compressed(cached, x=x, ids=coords.index.to_numpy(str), fingerprint=fingerprint,
                            border_patches=borders)
        preview = rgb.copy()
        preview.thumbnail((1000, 1000))
        sx, sy = preview.width / rgb.width, preview.height / rgb.height
        draw = ImageDraw.Draw(preview)
        for x_i, y_i, _ in xyz:
            draw.point((x_i * sx, y_i * sy), fill=(255, 40, 40))
        preview.save(cached.with_suffix(".registration.png"))
        return x


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class SpatialNetwork(nn.Module):
    def __init__(self, img_dim, rna_dim, z_dim, kind):
        super().__init__()
        self.kind = kind

        def mlp(n_in, n_out):
            return nn.Sequential(nn.Linear(n_in, 256), nn.GELU(), nn.Linear(256, n_out))

        self.image = mlp(img_dim, z_dim)
        self.rna = mlp(rna_dim, z_dim)
        if kind == "S2":
            self.image_decoder = mlp(z_dim, img_dim)
            self.rna_decoder = mlp(z_dim, rna_dim)

    def loss(self, x, y, cfg):
        a, b = self.image(x), self.rna(y)
        if self.kind == "S1":
            a, b = F.normalize(a), F.normalize(b)
            temp = cfg["temperature"]
            logits = (a @ b.T) / temp
            if cfg["objective"] == "infonce":
                targets = torch.arange(len(x), device=x.device)
                return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
            similarity = (a @ a.T + b @ b.T) / 2 * temp
            ab, ba = similarity.softmax(dim=1), similarity.T.softmax(dim=1)
            return (-(ab * logits.log_softmax(dim=1)).sum(dim=1).mean()
                    -(ba * logits.T.log_softmax(dim=1)).sum(dim=1).mean()) / 2
        self_loss = F.mse_loss(self.image_decoder(a), x) + F.mse_loss(self.rna_decoder(b), y)
        cross_loss = F.mse_loss(self.image_decoder(b), x) + F.mse_loss(self.rna_decoder(a), y)
        return self_loss + cross_loss + cfg["lambda_align"] * (a - b).square().sum(dim=1).mean()


class SpatialModel:
    def __init__(self, kind, cfg, seed, device):
        self.kind, self.cfg, self.seed, self.device = kind, cfg, seed, device

    def fit(self, data):
        from .metrics import spatial_expression

        tr, va = data.rows("train"), data.rows("val")
        self.image_scaler = StandardScaler().fit(data.x[tr])
        self.rna_scaler = StandardScaler().fit(data.y[tr])
        x_tr = self.image_scaler.transform(data.x[tr]).astype(np.float32)
        y_tr = self.rna_scaler.transform(data.y[tr]).astype(np.float32)
        torch.manual_seed(self.seed)
        self.net = SpatialNetwork(data.x.shape[1], data.y.shape[1], self.cfg["latent_dim"], self.kind)
        self.net.to(self.device)
        before = state(self.net)
        self.parameters = sum(p.numel() for p in self.net.parameters())
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"])
        rng = np.random.default_rng(self.seed)
        self.reference = data.y[tr] if self.kind == "S1" else None
        best, self.history, waiting = -np.inf, [], 0
        for epoch in range(self.cfg["epochs"]):
            self.net.train()
            loss_sum = 0.
            for idx in batches(np.arange(len(tr)), self.cfg["batch_size"], rng):
                loss = self.net.loss(tensor(x_tr[idx], self.device), tensor(y_tr[idx], self.device), self.cfg)
                if not torch.isfinite(loss):
                    raise ValueError("STimage training produced nonfinite loss")
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(idx) / len(tr)
            self.freeze_reference(data.y[tr])
            score = spatial_expression(data.y[va], self.predict(data.x[va]), data.obs.iloc[va].slide.to_numpy(),
                                       summary_only=True)["gene_pearson"]
            if score is None:
                raise ValueError("STimage validation contains no evaluable genes")
            self.history.append({"epoch": epoch + 1, "train_loss": loss_sum, "validation_gene_pearson": score})
            if score > best:
                best, checkpoint, waiting = score, state(self.net), 0
            else:
                waiting += 1
                if waiting >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(checkpoint)
        validate_weights(self.net, before)
        self.freeze_reference(data.y[tr])
        return self

    @torch.no_grad()
    def freeze_reference(self, rna):
        self.net.eval()
        if self.kind == "S1":
            self.reference_latent = l2(self.embed_rna(rna))
            self.search = NearestNeighbors(n_neighbors=min(self.cfg["neighbors"], len(rna)), metric="cosine",
                                           algorithm="brute").fit(self.reference_latent)

    @torch.no_grad()
    def encode(self, module, x):
        self.net.eval()
        return np.concatenate([module(tensor(x[i], self.device)).cpu().numpy()
                               for i in batches(np.arange(len(x)), self.cfg["batch_size"])])

    def embed(self, x):
        return self.encode(self.net.image, self.image_scaler.transform(x))

    def embed_rna(self, rna):
        return self.encode(self.net.rna, self.rna_scaler.transform(rna))

    @torch.no_grad()
    def predict(self, x):
        z = self.embed(x)
        if self.kind == "S1":
            out = []
            for idx in batches(np.arange(len(z)), self.cfg["batch_size"]):
                nbrs = self.search.kneighbors(l2(z[idx]), return_distance=False)
                out.append(self.reference[nbrs].mean(axis=1))
            return np.concatenate(out)
        y = self.encode(self.net.rna_decoder, z)
        return self.rna_scaler.inverse_transform(y)

    def checkpoint(self):
        return state(self.net)
