"""Native PBMC prediction heads, trained from the two pinned author repositories."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from .data import dense
from .preprocess import LSI, RNAProjection


def batches(rows, size, rng=None):
    order = rng.permutation(rows) if rng is not None else np.asarray(rows)
    # A one-row training batch breaks batch normalization.
    n = max(1, (len(order) + size - 1) // size)
    if rng is not None and len(order) % size == 1 and n > 1:
        n -= 1
    return np.array_split(order, n)


def state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def validate_weights(module, first):
    after = state(module)
    parameters = [name for name, _ in module.named_parameters()]
    if not all(torch.isfinite(after[k]).all() for k in parameters):
        raise ValueError("Training produced nonfinite weights")
    if not any(not torch.equal(first[k], after[k]) for k in parameters):
        raise ValueError("Training did not update any parameters")


def tensor(x, device):
    return torch.as_tensor(dense(x), dtype=torch.float32, device=device)


class ScPair:
    """Use author FFNs, likelihoods and mapping. Sparse CPU input is sliced before transfer."""

    def __init__(self, cfg, seed, device):
        self.cfg, self.seed, self.device = cfg, seed, device

    def fit(self, data):
        import scpair as api

        cfg = self.cfg
        tr, va = data.rows("train"), data.rows("val")
        np_rng = np.random.default_rng(self.seed)
        self.encoders, self.decoders, self.mappers, self.history = {}, {}, {}, []
        hidden = cfg["hidden"]
        for direction, x, y, kind in (("atac", data.x, data.counts, "nb"),
                                      ("rna", data.counts, data.x, "ber")):
            api.set_seed(self.seed)
            encoder = api.Input_Module(input_dim=x.shape[1], input_batch_num=0, hidden_layer=hidden,
                                       activation=torch.nn.LeakyReLU(), batchnorm=True, layernorm=True,
                                       add_linear_layer=True,
                                       dropout_rate=.1, infer_library_size=kind == "ber")
            api.set_seed(self.seed)
            if kind == "nb":
                decoder = api.Output_Module_Raw(output_dim=y.shape[1], output_batch_num=0,
                                                hidden_layer=hidden, infer_library_size=False,
                                                sample_factor=True, zero_inflated=False, dispersion="feature")
            else:
                decoder = api.Output_Module_Ber(output_dim=y.shape[1], output_batch_num=0,
                                                hidden_layer=hidden, infer_library_size=True, sample_factor=False,
                                                feature_factor=False)
            encoder.apply(api.init_weights).to(self.device)
            decoder.apply(api.init_weights).to(self.device)
            model = torch.nn.ModuleList([encoder, decoder])
            before = state(model)
            opt = self.optimizer(api, [encoder, decoder], cfg["lr"], ["output"])
            best, best_state, waiting = float("inf"), None, 0
            for epoch in range(cfg["epochs"]):
                model.train()
                for idx in batches(tr, cfg["batch_size"], np_rng):
                    x_i, y_i = tensor(x[idx], self.device), tensor(y[idx], self.device)
                    lib = y_i.sum(1, keepdim=True) if kind == "nb" else None
                    api.train_net(x_i, y_i, lib, encoder, decoder, opt, likelihood_type=kind)
                model.eval()
                val_loss = 0.
                with torch.no_grad():
                    for idx in batches(va, cfg["batch_size"]):
                        x_i, y_i = tensor(x[idx], self.device), tensor(y[idx], self.device)
                        lib = y_i.sum(1, keepdim=True) if kind == "nb" else None
                        loss = api.eval_net(x_i, y_i, lib, encoder, decoder, likelihood_type=kind)
                        val_loss += loss.item() * len(idx) / len(va)
                self.history.append({"stage": direction + "_predictor", "epoch": epoch + 1,
                                     "validation_native_loss": val_loss})
                if not np.isfinite(val_loss):
                    raise ValueError(f"scPair {direction} loss is nonfinite")
                if val_loss < best:
                    best, best_state, waiting = val_loss, state(model), 0
                else:
                    waiting += 1
                    if waiting >= cfg["patience"]:
                        break
            model.load_state_dict(best_state)
            validate_weights(model, before)
            self.encoders[direction], self.decoders[direction] = encoder.eval(), decoder.eval()
        # The native model also fits mappings between the two modality-specific state spaces.
        # Its gene-level predictor directly decodes the ATAC state, as in scPair_object.predict.
        rows = np.concatenate([tr, va])
        z = {"atac": tensor(self.embed(data.x[rows]), self.device),
             "rna": tensor(self.encode("rna", data.counts[rows]), self.device)}
        for source, target in (("atac", "rna"), ("rna", "atac")):
            api.set_seed(self.seed)
            mapper = api.Module_Module(origin_module_dim=hidden[-1], target_module_dim=hidden[-1],
                                       translational_hidden_nodes=None, non_neg=False,
                                       activation=torch.nn.LeakyReLU(), layernorm=False,
                                       batchnorm=False, dropout_rate=0.)
            mapper.apply(api.init_weights).to(self.device)
            before = state(mapper)
            opt = self.optimizer(api, [mapper], cfg["mapping_lr"], "bias")
            best, best_state, waiting = float("inf"), None, 0
            for epoch in range(cfg["epochs"]):
                mapper.train()
                for idx in batches(np.arange(len(tr)), cfg["batch_size"], np_rng):
                    opt.zero_grad()
                    loss = api.scaled_loss(z[target][idx], mapper(z[source][idx]))
                    loss.backward()
                    opt.step()
                mapper.eval()
                with torch.no_grad():
                    loss = api.scaled_loss(z[target][len(tr):], mapper(z[source][len(tr):])).item()
                self.history.append({"stage": f"map_{source}_to_{target}", "epoch": epoch + 1,
                                     "validation_native_loss": loss})
                if not np.isfinite(loss):
                    raise ValueError("scPair mapping loss is nonfinite")
                if loss < best:
                    best, best_state, waiting = loss, state(mapper), 0
                else:
                    waiting += 1
                    if waiting >= cfg["patience"]:
                        break
            mapper.load_state_dict(best_state)
            validate_weights(mapper, before)
            self.mappers[source] = mapper.eval()
        self.parameters = sum(p.numel() for mod in [*self.encoders.values(), *self.decoders.values(),
                                                     *self.mappers.values()] for p in mod.parameters())
        return self

    @staticmethod
    def optimizer(api, modules, lr, excluded):
        groups = []
        for module in modules:
            decay, no_decay, *_ = api.add_weight_decay(module, output_layer=excluded)
            groups.extend([{"params": decay, "weight_decay": 1e-9}, {"params": no_decay, "weight_decay": 0.}])
        return torch.optim.AdamW(groups, lr=lr)

    @torch.no_grad()
    def encode(self, modality, x):
        encoder = self.encoders[modality]
        return np.concatenate([encoder(tensor(x[idx], self.device), None)[0].cpu().numpy()
                               for idx in batches(np.arange(x.shape[0]), self.cfg["batch_size"])])

    def embed(self, x):
        return self.encode("atac", x)

    @torch.no_grad()
    def paired_embedding(self, x, counts, y):
        atac_z = tensor(self.embed(x), self.device)
        mapped = self.mappers["atac"](atac_z).cpu().numpy()
        rna_z = self.encode("rna", counts)
        return (mapped + rna_z) / 2

    @torch.no_grad()
    def predict(self, x):
        result = []
        for idx in batches(np.arange(x.shape[0]), self.cfg["batch_size"]):
            z, _ = self.encoders["atac"](tensor(x[idx], self.device), None)
            rho, *_ = self.decoders["atac"](z, None, torch.ones(1, device=self.device), None)
            result.append(torch.log1p(10000 * rho).cpu().numpy())
        return np.concatenate(result)

    def checkpoint(self):
        modules = {"encoder": self.encoders, "decoder": self.decoders, "mapping": self.mappers}
        return {k: {name: state(m) for name, m in group.items()} for k, group in modules.items()}


class ScPairing:
    def __init__(self, cfg, seed, device):
        self.cfg, self.seed, self.device = cfg, seed, device

    def fit(self, data):
        import anndata as ad
        from scPairing import scPairing
        from scPairing.trainers.UnsupervisedTrainer import UnsupervisedTrainer

        tr = data.rows("train")
        self.lsi = LSI(50, self.seed).fit(data.x[tr])
        self.rna = RNAProjection(2000, 50, self.seed).fit(data.y[tr])
        names = pd.DataFrame(index=data.obs.iloc[tr].id.to_numpy())
        rna = ad.AnnData(data.counts[tr], obs=names.copy(), var=pd.DataFrame(index=data.genes))
        atac = ad.AnnData(data.x[tr], obs=names.copy(), var=pd.DataFrame(index=data.peaks))
        rna.obsm["native_input"] = self.rna.transform(data.y[tr])
        atac.obsm["native_input"] = self.lsi.transform(data.x[tr])
        self.model = scPairing(rna, atac, transformed_obsm="native_input", use_decoder=True,
                               seed=self.seed, device=self.device)
        before = state(self.model.model)
        # The author sampler cycles across shuffled epoch boundaries for full batches.
        bs = min(len(tr), self.cfg["batch_size"])
        trainer = UnsupervisedTrainer(self.model.model, rna, atac, counts_layer=[None, None],
                                      transformed_obsm=["native_input", "native_input"],
                                      batch_size=bs, init_lr=self.cfg["lr"])
        self.model.trainer = trainer
        with TemporaryDirectory(prefix="scpairing-log-") as tmp:
            log = Path(tmp) / "updates.tsv"
            trainer.train(n_epochs=self.cfg["epochs"], need_reconstruction=True, batch_col=None,
                          seed=self.seed, record_log_path=str(log))
            updates = pd.read_csv(log, sep="\t")
        if not np.isfinite(updates["loss"]).all():
            raise ValueError("scPairing native loss is nonfinite")
        updates["epoch"] = np.floor(updates.epoch).astype(int) + 1
        self.history = (updates.groupby("epoch", as_index=False).mean()
                        .rename(columns={"loss": "train_loss"}).assign(stage="native_fit", batch_size=bs)
                        .to_dict(orient="records"))
        validate_weights(self.model.model, before)
        self.parameters = sum(p.numel() for p in self.model.model.parameters())
        return self

    @torch.no_grad()
    def embed(self, x):
        z = self.lsi.transform(x)
        model = self.model.model.eval()
        vec = [torch.nn.functional.normalize(model.mod2_encoder(tensor(z[idx], self.device))).cpu().numpy()
               for idx in batches(np.arange(len(z)), 128)]
        return np.concatenate(vec)

    @torch.no_grad()
    def paired_embedding(self, x, counts, y):
        rna_input = self.rna.transform(y)
        model = self.model.model.eval()
        atac_z = self.embed(x)
        rna_z = np.concatenate([
            torch.nn.functional.normalize(model.mod1_encoder(tensor(rna_input[idx], self.device))).cpu().numpy()
            for idx in batches(np.arange(len(rna_input)), 128)
        ])
        combined = rna_z + atac_z
        return combined / np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-8)

    @torch.no_grad()
    def predict(self, x):
        z = self.lsi.transform(x)
        result = []
        model = self.model.model.eval()
        for idx in batches(np.arange(len(z)), 128):
            out = model.pred_mod2_mod1_forward({"cells_1_transformed": tensor(z[idx], self.device)})
            rho = out["reconstruction"]
            if rho.shape[1] != model.mod1_output_dim or not torch.allclose(
                    rho.sum(1), torch.ones(len(idx), device=self.device), atol=1e-4):
                raise ValueError("scPairing did not return RNA frequencies over the target genes")
            result.append(torch.log1p(10000 * rho).cpu().numpy())
        return np.concatenate(result)

    def checkpoint(self):
        return state(self.model.model)
