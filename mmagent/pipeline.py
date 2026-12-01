"""Train, freeze the selection, then execute test with separately defined task inputs."""
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from .agent import select_model
from .data import Data, SPLITS, dense, hvg
from .metrics import classification, cluster, cluster_scores, fit_classifier, regression, spatial_expression, spatial_labels
from .linear import RidgeModel, l2
from .preprocess import LSI, RNAReference
from .report import confusion_plot, embedding_plot, marker_plot, spatial_plot, training_plot, write_report


def json_value(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not a JSON value: {type(obj).__name__}")


def write_json(path, value, lock=False):
    if lock and path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, default=json_value, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_for(family, cfg, seed, device):
    if family == "Ridge":
        return RidgeModel(cfg, seed)
    import torch

    device = torch.device(device)
    torch.set_num_threads(cfg["torch_threads"])
    if family in ("scPair", "scPairing"):
        from .native import ScPair, ScPairing

        return {"scPair": ScPair, "scPairing": ScPairing}[family](cfg, seed, device)

    from .spatial import SpatialModel

    return SpatialModel(family, cfg, seed, device)


def verify_embedding(z):
    if not np.isfinite(z).all() or not (np.var(z, axis=0) > 1e-12).any():
        raise ValueError("Frozen embedding is degenerate or nonfinite")


def write_assets(model, method, out):
    if method == "Ridge":
        weights = out / "model.joblib"
        joblib.dump(model, weights)
        return weights
    import torch

    weights = out / "weights.pt"
    torch.save(model.checkpoint(), weights)
    if method == "scPairing":
        joblib.dump({"rna_pca": model.rna, "atac_lsi": model.lsi}, out / "transforms.joblib")
    elif method in ("S1", "S2"):
        joblib.dump({"image": model.image_scaler, "rna": model.rna_scaler}, out / "transforms.joblib")
        if method == "S1":
            np.savez(out / "reference.npz", expression=model.reference, embedding=model.reference_latent)
    return weights


def expression_metrics(dataset, data, rows, pred, aux, summary_only=False):
    if dataset == "stimage":
        return spatial_expression(data.y[rows], pred, data.obs.iloc[rows].slide.to_numpy(), aux, summary_only)
    return regression(data.y[rows], pred, aux, summary_only)


def run_dataset(dataset, data: Data, cfg, global_cfg, marker_dictionary, out, device, plan,
                demo=False, provenance=None, *, decision_client=None, write_pdf=True,
                test_all_candidates=True):
    seed = global_cfg["seed"]
    planner = global_cfg["planner"]
    tasks = plan["tasks"]
    expression = "expression_prediction" in tasks
    classify = "cell_type_prediction" in tasks
    cluster_regions = "spatial_clustering" in tasks
    tr, va, te = [data.rows(s) for s in SPLITS]
    data.info["split_manifest"].to_csv(out / "split_manifest.csv", index=False)
    write_json(out / "data_manifest.json", {
        "counts": {s: len(data.rows(s)) for s in SPLITS}, "adapter": dataset,
        "input_dim": data.x.shape[1], "target_genes": len(data.genes),
        **{k: v for k, v in data.info.items() if k != "split_manifest"},
    })
    write_json(out / "feature_schema.json", {"genes": data.genes, "gene_symbols": data.symbols, "peaks": data.peaks})
    write_json(out / "candidates.json", {"runs": plan["candidates"], "provenance": provenance})
    aux = data.auxiliary or {}
    if dataset == "pbmc" and expression:
        aux = {"train_HVG": hvg(data.y[tr], 2000)}
    if classify:
        reference = RNAReference(cfg["annotation"], marker_dictionary, seed).fit(data)
        ltr, lva = reference.label(data, tr, training=True), reference.label(data, va)
        labels_tr, labels_va = [t.agent_cell_type.to_numpy() for t in (ltr, lva)]
        joblib.dump(reference, out / "rna_reference.joblib")
        write_json(out / "marker_dictionary.json", marker_dictionary)
        write_json(out / "annotation_evidence.json", {"clusters": reference.evidence, "distance_threshold": reference.max_distance})
        marker_plot(out / "marker_scores.png", reference.evidence)
    write_json(out / "evaluation_gene_sets.json", {k: data.genes[v] for k, v in aux.items()})
    records, models, probes, failures = {}, {}, {}, {}
    for item in plan["candidates"]:
        family = item["family"]
        candidate = item["candidate"]
        config = item["configuration"]
        path = out / candidate
        path.mkdir()
        try:
            begin = time.perf_counter()
            model = model_for(family, {**config, "torch_threads": global_cfg["torch_threads"]},
                              seed, device).fit(data)
            seconds = time.perf_counter() - begin
            scores = {}
            if expression:
                validation = expression_metrics(dataset, data, va, model.predict(data.x[va]), aux, summary_only=True)
                scores.update({key: validation[key] for key in ("gene_pearson", "mse")})
            if classify:
                ztr, zva = model.embed(data.x[tr]), model.embed(data.x[va])
                verify_embedding(zva)
                head, probe = fit_classifier(ztr, labels_tr, zva, labels_va, seed, cfg["classifier_c"])
                if head is not None:
                    evaluated = classification(labels_va, head.predict(zva), probe["classes"])
                    scores.update({key: evaluated[key] for key in ("macro_f1", "accuracy")})
                probes[candidate] = (head, probe, ztr)
            if cluster_regions:
                spatial = spatial_scores(data, va, model, cfg, seed, baselines=False)
                scores.update(spatial["mean"]["joint"])
            weights = write_assets(model, family, path)
            write_json(path / "training.json", model.history)
            training_plot(path / "training.png", model.history)
            artifacts = {p.name: sha256(p) for p in path.iterdir() if p.name in
                         {weights.name, "transforms.joblib", "reference.npz"}}
            records[candidate] = {"method": family, "training_config": config, "validation_metrics": scores,
                                  "validation_gene_pearson": scores.get("gene_pearson"),
                                  "seconds": seconds, "parameters": model.parameters, "artifacts": artifacts}
            models[candidate] = model
        except Exception as exc:
            import traceback

            (path / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            failures[candidate] = f"{type(exc).__name__}: {exc}"
            print(f"{candidate}: {failures[candidate]}", flush=True)
        finally:
            if device.startswith("cuda"):
                import torch

                torch.cuda.empty_cache()
    write_json(out / "candidate_failures.json", failures)
    if not records:
        raise RuntimeError(f"All {dataset} candidates failed. Inspect {out / 'candidate_failures.json'}")
    if failures:
        raise RuntimeError(f"Candidate comparison incomplete. Inspect {out / 'candidate_failures.json'}")
    decision = select_model(planner, plan, records, decision_client=decision_client)
    winner = decision["winner"]
    best_model = models[winner]
    lock = {"winner": winner, "seed": seed, "config_sha256": global_cfg["config_sha256"],
            "tasks": tasks, "selection_rule": plan["selection_rule"], "validation_decision": decision,
            "validation_snapshot": records, "data_sha256": sha256(out / "split_manifest.csv"),
            "plan_sha256": sha256(out / "plan.json"),
            "candidate_manifest_sha256": sha256(out / "candidates.json"),
            "feature_schema_sha256": sha256(out / "feature_schema.json"),
            "evaluation_gene_sets_sha256": sha256(out / "evaluation_gene_sets.json"),
            "agent_decision": {"origin": plan["origin"], "decision_type": plan["decision_type"],
                               "api": plan["api"], "executed_candidates": list(records)}}
    lsi = lsi_head = None
    if classify:
        classifier, cls_config, ztr = probes[winner]
        lock["classifier"] = cls_config
        lock["annotation"] = {p: sha256(out / p) for p in
                              ("rna_reference.joblib", "marker_dictionary.json", "annotation_evidence.json")}
        if classifier is not None:
            joblib.dump(classifier, out / "classification_head.joblib")
            lock["classifier_sha256"] = sha256(out / "classification_head.joblib")
        if cfg["lsi_baseline"]:
            lsi = LSI(50, seed).fit(data.x[tr])
            lsi_head, lsi_cfg = fit_classifier(lsi.transform(data.x[tr]), labels_tr, lsi.transform(data.x[va]),
                                               labels_va, seed, cfg["classifier_c"])
            joblib.dump((lsi, lsi_head), out / "lsi_baseline.joblib")
            lock["lsi_baseline"] = {**lsi_cfg, "sha256": sha256(out / "lsi_baseline.joblib")}
    if cluster_regions:
        lock["cluster_protocol"] = cfg["cluster_protocol"]
    write_json(out / "selection_lock.json", lock, lock=True)
    for candidate, record in records.items():
        for name, expected in record["artifacts"].items():
            if sha256(out / candidate / name) != expected:
                raise RuntimeError(f"Frozen artifact changed: {candidate}/{name}")

    # Test predictions, measurements and downstream reference labels are opened after the decision is frozen.
    winner_prediction = baseline_summary = None
    if expression:
        test_obs = data.obs.iloc[te].reset_index(drop=True)
        test_obs[["id", "split"]].to_csv(out / "prediction_rows.csv", index=False)
        test_models = models.items() if test_all_candidates else [(winner, best_model)]
        for candidate, model in test_models:
            pred = model.predict(data.x[te])
            np.save(out / candidate / "test_predictions.npy", pred)
            score, table = expression_metrics(dataset, data, te, pred, aux)
            table["gene"] = data.genes[table["gene_index"].to_numpy()] if dataset == "stimage" else data.genes
            table.to_csv(out / candidate / "test_gene_metrics.csv", index=False)
            records[candidate]["test_expression"] = score
            if candidate == winner:
                winner_prediction = pred
        baseline = np.broadcast_to(np.asarray(data.y[tr].mean(axis=0)).ravel(), data.y[te].shape)
        baseline_summary = expression_metrics(dataset, data, te, baseline, aux)[0]
    downstream = {"status": "not_requested"}
    if classify:
        lte = reference.label(data, te)
        labels = pd.concat([t.assign(split=s) for t, s in zip((ltr, lva, lte), SPLITS)], ignore_index=True)
        labels.to_csv(out / "cell_labels.csv", index=False)
        y = lte.agent_cell_type.to_numpy()
        downstream = {"status": cls_config.get("status", "evaluated"),
                      "coverage_by_split": {s: float((labels.loc[labels.split == s, "agent_cell_type"] != "unknown").mean())
                                            for s in SPLITS},
                      "type_support_by_split": {s: labels.loc[labels.split == s, "agent_cell_type"].value_counts().to_dict()
                                                for s in SPLITS}}
        ztest = best_model.embed(data.x[te])
        np.savez(out / "atac_embeddings.npz", train=ztr, val=best_model.embed(data.x[va]), test=ztest,
                 train_ids=ltr.id.to_numpy(str), val_ids=lva.id.to_numpy(str), test_ids=lte.id.to_numpy(str))
        if classifier is not None:
            pred = classifier.predict(ztest)
            classes = cls_config["classes"]
            downstream["classification"] = classification(y, pred, classes)
            majority = pd.Series(labels_tr[labels_tr != "unknown"]).value_counts().sort_index().idxmax()
            downstream["majority"] = classification(y, np.repeat(majority, len(y)), classes)
            lte.assign(predicted_type=pred).join(pd.DataFrame(classifier.predict_proba(ztest),
                                                             columns=classifier.classes_)).to_csv(
                out / "test_types.csv", index=False)
            confusion_plot(out / "confusion.png", downstream["classification"])
        if lsi_head is not None:
            downstream["ATAC_LSI"] = classification(y, lsi_head.predict(lsi.transform(data.x[te])), lsi_cfg["classes"])
        if cfg.get("plot_umap", True):
            all_ids = pd.concat([ltr.id, lte.id]).to_numpy()
            embedding_plot(out / "atac_umap.png", ztr, ztest, labels_tr, y, all_ids,
                           "Frozen ATAC representation", seed)
            paired_tr = best_model.paired_embedding(data.x[tr], data.counts[tr], data.y[tr])
            paired_te = best_model.paired_embedding(data.x[te], data.counts[te], data.y[te])
            embedding_plot(out / "paired_umap.png", paired_tr, paired_te, labels_tr, y, all_ids,
                           "Paired RNA and ATAC representation", seed)
    elif cluster_regions:
        downstream = spatial_scores(data, te, best_model, cfg, seed, baselines=cfg["cluster_baselines"],
                                    out=out, pred=winner_prediction)
    results = {"candidates": records, "train_mean_baseline": baseline_summary,
               "downstream_summary": downstream, "agent_decision": lock["agent_decision"],
               "validation_decision": decision, "selection_rule": plan["selection_rule"]}
    write_json(out / "metrics.json", results)
    write_report(out, 1 if dataset == "pbmc" else 2, dataset, plan, lock, results, failures, planner, demo,
                 write_pdf=write_pdf)
    return winner, failures


def spatial_scores(data, rows, model, cfg, seed, *, baselines, out=None, pred=None):
    obs = data.obs.iloc[rows].reset_index(drop=True)
    za, zb = l2(model.embed(data.x[rows])), l2(model.embed_rna(data.y[rows]))
    zsum = za + zb
    modalities = {"joint": l2(zsum)}
    if baselines:
        modalities.update({"image_embedding": za, "rna_embedding": zb, "CLIP_only": l2(data.x[rows]),
                           "RNA_only": l2(model.rna_scaler.transform(data.y[rows]))})
    if out is not None:
        np.savez(out / "spot_embeddings.npz", image=za, rna=zb, joint=modalities["joint"], ids=obs.id.to_numpy(str))
    assignments = pd.DataFrame({"id": obs.id, "slide": obs.slide})
    k_for_slide = {}
    for slide, idx in obs.groupby("slide").indices.items():
        k = 5 if cfg["cluster_protocol"] == "published_5_7" and str(slide) in {
            "151669", "151670", "151671", "151672"} else 7
        k_for_slide[slide] = k
        for key, matrix in modalities.items():
            assignments.loc[idx, key] = cluster(matrix[idx], k, seed)
        if baselines:
            assignments.loc[idx, "random"] = np.random.default_rng(seed).integers(0, k, size=len(idx))
    keys = list(assignments.columns[2:])
    assignments[keys] = assignments[keys].astype(int)
    # Annotations are opened after the assignments for the evaluation split are fixed.
    truth = spatial_labels(obs)
    assignments["reference_region"] = truth
    if out is not None:
        assignments.to_csv(out / "spatial_clusters.csv", index=False)
    metrics = {}
    panel = [(int(i), data.genes[int(i)]) for i in data.auxiliary["HVG"][:2]] if pred is not None else []
    for slide, idx in obs.groupby("slide").indices.items():
        k = k_for_slide[slide]
        metrics[slide] = {key: cluster_scores(truth[idx], assignments[key].to_numpy()[idx], k) for key in keys}
        if out is not None:
            spatial_plot(out / f"slide_{slide}.png", obs.iloc[idx], truth[idx],
                         assignments.joint.to_numpy()[idx], panel, data.y[rows[idx]],
                         pred[idx] if pred is not None else None)
    return {"status": "evaluated", "per_slide": metrics,
            "near_zero_joint_vectors": int((np.linalg.norm(zsum, axis=1) < 1e-8).sum()),
            "mean": {key: {m: float(np.mean([record[key][m] for record in metrics.values()]))
                           for m in ("ari", "nmi")} for key in keys}}
