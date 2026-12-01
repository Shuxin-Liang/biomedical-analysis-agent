import csv
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, is_zipfile

from .state import digest, write_json

GENERATIVE_TASKS = ("generation", "imputation", "anomaly_detection", "class_balancing",
                    "representation_learning", "uncertainty_quantification")
ROOT = Path(__file__).resolve().parent.parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_computational_tool(source, seed, *, explorer_options=None):
    if source.is_file() and source.suffix.lower() == ".csv":
        return DimensionReductionTool(source, seed, explorer_options)
    if source.is_file() and source.suffix.lower() == ".npz" and is_zipfile(source):
        with ZipFile(source) as archive:
            keys = set(archive.namelist())
        formats = [name for name, required in {
            "matrix": {"matrix.npy"},
            "sparse_matrix": {"data.npy", "shape.npy", "format.npy"},
            "image": {f"{split}_images.npy" for split in ("train", "val", "test")},
            "counts": {"gene_names.npy", *(f"{split}_counts.npy" for split in ("train", "val", "test"))},
        }.items() if required <= keys]
        if len(formats) != 1:
            raise ValueError("Supply one NPZ format: matrix, sparse matrix, split images, or split counts with gene names.")
        if formats[0] in {"matrix", "sparse_matrix"}:
            return DimensionReductionTool(source, seed, explorer_options)
        return GenerativeModelingTool(source, seed)
    if source.is_dir() or source.suffix.lower() in {".h5", ".hdf5"}:
        return MultimodalLearningTool(source, seed)
    raise ValueError("Supply a CSV, NPZ dataset, paired 10x HDF5, or Visium directory.")


def pca_coordinates(train, matrices, directory):
    import numpy as np

    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or min(train.shape) < 2 or not np.isfinite(train).all():
        raise ValueError("PCA needs a finite matrix with at least two rows and two columns.")
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    standardized = (train - center) / scale
    _, singular, axes = np.linalg.svd(standardized, full_matrices=False)
    energy = np.square(singular)
    if energy.sum() == 0:
        raise ValueError("PCA needs nonconstant training features.")
    coords = {}
    for split, values in matrices.items():
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != train.shape[1] or not np.isfinite(values).all():
            raise ValueError("Each PCA partition must share the finite training feature schema.")
        coords[split] = ((values - center) / scale) @ axes[:2].T
    np.savez_compressed(directory / "coordinates.npz", **coords)
    np.savez_compressed(directory / "transform.npz", mean=center, scale=scale, components=axes[:2])
    with (directory / "coordinates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "row_in_split", "PC1", "PC2"])
        for split, values in coords.items():
            writer.writerows((split, i, *row) for i, row in enumerate(values))
    plot = make_pca_plot(coords, directory)
    return {"method": "standardized PCA", "fit_partition": "train",
            "explained_variance_ratio": (energy[:2] / energy.sum()).tolist(),
            "rows": {split: len(values) for split, values in coords.items()},
            "coordinates": "coordinates.csv", "figure": plot}


def make_pca_plot(coords, directory):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return None
    figure = Figure(figsize=(6, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for split, values in coords.items():
        axes.scatter(*values.T, s=10, alpha=.65, label=split)
    axes.set(xlabel="PC1", ylabel="PC2", title="Standardized PCA")
    axes.legend()
    figure.savefig(directory / "pca.png", dpi=150)
    return "pca.png"


class DimensionReductionTool:
    name = "dimension_reduction"

    def __init__(self, source, seed, options=None):
        self.source = source
        self.seed = seed
        self.options = options or {}

    def profile(self, directory):
        from project1.data import describe, load_dataset

        self.dataset = load_dataset(self.source, label=self.options.get("label"), row_id=self.options.get("row_id"))
        profile = describe(self.dataset)
        profile.update(format=self.source.suffix.lower()[1:], sampling_unit="row", exploratory_only=True,
                       modalities=["feature_matrix"])
        return profile

    def capabilities(self, profile):
        return ["dimension_reduction_eda"]

    def execute(self, objective, route, client, directory, settings):
        from project1.pipeline import GEOMETRIES, analyze
        from .state import enum, object_schema

        def plan(profile, preprocessing, default, available, budget):
            schema = object_schema(geometry=enum(*GEOMETRIES), rationale={"type": "string"}, candidates={
                "type": "array", "minItems": 1, "maxItems": budget, "items": object_schema(
                    method=enum(*available), reason={"type": "string"})})
            answer, receipt = client.query("p1_plan", (
                "Choose the geometry to preserve and a small set of available dimension reduction candidates. "
                "Include a compatible linear baseline when evaluating nonlinear alternatives unless the goal "
                "explicitly requests another single method. Hyperparameters come from the supplied catalog. "
                "The evaluation measures neighborhood preservation and rank correlation of pairwise distances. "
                "Report how the preprocessed geometry relates to the question, and treat labels as plot metadata."),
                {"goal": objective, "profile": profile, "preprocessing_steps": preprocessing["steps"],
                 "used_rows": preprocessing["used_rows"], "output_features": preprocessing["output_features"],
                 "proposal": default, "available_methods": available}, schema)
            choices = answer["candidates"]
            if len({item["method"] for item in choices}) != len(choices):
                raise ValueError("The EDA plan contains duplicate candidate methods.")
            return {**answer, "origin": "literature_aware_planner", "receipt": receipt,
                    "linear_probe_variance_ratio": default["linear_probe_variance_ratio"],
                    "candidates": [{**available[item["method"]], **item} for item in choices]}

        result = analyze(self.dataset, directory / "eda", seed=self.seed, max_methods=settings.max_candidates,
                         max_samples=self.options.get("max_samples", 2000), counts=self.options.get("counts", False),
                         planner=plan, threads=settings.threads)
        return {**result, "report": "specialist/eda/report.md",
                "limitations": ["Embedding scores describe observed geometry. Supplied labels are used for visualization."]}


class GenerativeModelingTool:
    name = "generative_modeling"

    def __init__(self, source, seed):
        self.source = source
        self.seed = seed

    def profile(self, directory):
        from genagent.objectives import load_objective_data

        self.args = SimpleNamespace(source=str(self.source), seed=self.seed, train_cap=0,
                                    eval_cap=0, genes=512, cache=str(directory / "cache"))
        self.prepared = load_objective_data("custom", self.args, directory)
        _, _, _, profile, _, _ = self.prepared
        # Test summaries remain in the specialist artifacts and outside the shared decision context.
        safe = {key: value for key, value in profile.items()
                if key not in {"test_n", "actual_missing_fraction", "evaluation_subsampled"}}
        safe["training_missing_fraction"] = profile["actual_missing_fraction"]["train"]
        return safe

    def capabilities(self, profile):
        return [task for task in GENERATIVE_TASKS if not (task == "class_balancing" and not profile["labels_available"])
                and not (task == "generation" and profile["training_missing_fraction"] > 0)]

    def execute(self, objective, route, client, directory, settings):
        import torch
        from genagent.objectives import run_objective_dataset
        from genagent.pipeline import run_generation

        torch.set_num_threads(settings.threads)
        task = route["tasks"][0]
        args = SimpleNamespace(**vars(self.args), out=str(directory), objective=objective, task=task,
                               codex="codex", resume=False, max_trials=settings.max_candidates,
                               max_epochs=settings.max_epochs, train_seconds=settings.train_seconds,
                               device=settings.device, fid_batch=16, mask_rate=.2, mc_samples=32,
                               interval_level=.9, anomaly_quantile=.95, max_synthetic=4096)
        masks = self.prepared[-1]
        # A client that bounds requests also removes test-only profile details passed by legacy code.
        from .orchestrator import TrainingDecisionClient

        agent = TrainingDecisionClient(client)
        if task == "generation":
            if any(mask.any() for mask in masks.values()):
                raise ValueError("The generation evaluator requires complete train, validation and test inputs.")
            run = run_generation("custom", args, decision_client=agent, prepared=self.prepared)
        else:
            run = run_objective_dataset("custom", args, decision_client=agent, prepared=self.prepared)
        result = {"status": run.get("status", "completed"), "plan": run["plan"],
                  "validation": [{k: row[k] for k in ("trial_id", "status", "metrics")} for row in run["trials"]],
                  "selection": run.get("review"), "test": run["test_results"],
                  "limitations": run.get("limitations", []), "report": "specialist/generated_report.pdf"}
        if route["embedding_eda"] and result["status"] == "completed":
            import numpy as np

            selected = result["selection"]["selected_trials"][0]
            src = directory / "custom" / "final" / selected / "task_outputs.npz"
            exploration = directory.parent / "embedding_eda"
            exploration.mkdir()
            with np.load(src, allow_pickle=False) as embeddings:
                partitions = {"train": embeddings["train_embedding"],
                              "val": embeddings["validation_embedding"], "test": embeddings["embedding"]}
            result["exploration"] = pca_coordinates(partitions["train"], partitions, exploration)
            result["exploration"]["source_sha256"] = digest(src)
        return result


class MultimodalLearningTool:
    name = "multimodal_learning"

    def __init__(self, source, seed):
        self.source = source
        self.seed = seed

    def profile(self, directory):
        from mmagent.data import inspect_dataset
        from .exploration import multimodal_profile

        self.dataset, profile = inspect_dataset(self.source, self.seed)
        return multimodal_profile(self.source, self.dataset, profile)

    def explore(self, directory):
        from .exploration import pbmc_exploration, spatial_exploration

        directory.mkdir()
        runner = pbmc_exploration if self.dataset == "pbmc" else spatial_exploration
        return runner(self.source, directory, self.seed)

    def capabilities(self, profile):
        if self.dataset == "pbmc":
            return ["expression_prediction", "cell_type_prediction"]
        return ["expression_prediction"] + (["spatial_clustering"] if profile["region_annotations"] else [])

    def execute(self, objective, route, client, directory, settings, *, scientific_context, record_plan):
        import yaml
        from threadpoolctl import threadpool_limits
        from mmagent.__main__ import NATIVE, execution_settings, native_sources
        from mmagent.agent import recommend
        from mmagent.data import prepare_st, read_pbmc, read_st
        from mmagent.pipeline import run_dataset

        cfg = yaml.safe_load((settings.multimodal_config or ROOT / "configs/submission.yaml").read_text())
        dictionary = yaml.safe_load((settings.markers or ROOT / "configs/markers.yaml").read_text())
        cfg.update(seed=self.seed, torch_threads=settings.threads)
        cfg["planner"].update(model=settings.planner_model, max_candidates=settings.max_candidates)
        specific = cfg[self.dataset]
        specific["methods"] = {family: spec for family, spec in specific["methods"].items()
                               if family not in NATIVE or (settings.native_root / family).is_dir()}
        profile = load_json(directory.parent / "dataset_profile.json")
        tasks = set(route["tasks"])
        baselines = ["train-mean RNA"] if "expression_prediction" in tasks else []
        if "cell_type_prediction" in tasks:
            baselines.append("majority class")
            if specific["lsi_baseline"]:
                baselines.append("ATAC LSI")
        if "spatial_clustering" in tasks and specific["cluster_baselines"]:
            baselines.extend(["unimodal image", "unimodal RNA", "random"])
        plan = recommend(cfg["planner"], self.dataset, objective, profile, specific, decision_client=client,
                         requested_tasks=route["tasks"], scientific_context={**scientific_context,
                             "fixed_protocol": {"split_unit": profile["split_unit"],
                                 "cluster_protocol": specific.get("cluster_protocol") if "spatial_clustering" in tasks else None,
                                 "baselines": baselines}})
        write_json(directory / "plan.json", plan)
        record_plan("analysis_plan", plan)
        applied = execution_settings(self.dataset, specific, plan)
        write_json(directory / "applied_preprocessing.json", plan["preprocessing"])
        cfg["settings"] = applied
        write_json(directory / "effective_config.json", cfg)
        cfg["config_sha256"] = digest(directory / "effective_config.json")
        native = sorted({item["family"] for item in plan["candidates"]} & NATIVE.keys())
        provenance = native_sources(settings.native_root, families=native)
        with threadpool_limits(limits=settings.threads):
            if self.dataset == "pbmc":
                data = read_pbmc(self.source, applied, self.seed)
            else:
                import torch
                from mmagent.spatial import ClipFeatures

                frames = read_st(self.source, settings.image_cache or directory / "clip_cache")
                extractor = ClipFeatures(applied, torch.device(settings.device))
                features = [extractor.extract(slide, coords, image, cached)
                            for slide, _, _, coords, image, _, cached in frames]
                del extractor
                data = prepare_st(frames, features, applied)
            winner, failures = run_dataset(self.dataset, data, applied, cfg, dictionary, directory,
                                           settings.device, plan, provenance=provenance,
                                           decision_client=client, write_pdf=False, test_all_candidates=False)
        metrics = load_json(directory / "metrics.json")
        selected = metrics["candidates"][winner]
        return {"status": "completed", "plan": plan,
                "selection": {"winner": winner, "family": selected["method"],
                              "training_config": selected["training_config"], "failures": failures},
                "validation": {cid: row["validation_metrics"] for cid, row in metrics["candidates"].items()},
                "test": {"expression": selected.get("test_expression"),
                         "train_mean_baseline": metrics["train_mean_baseline"],
                         "downstream": metrics["downstream_summary"]},
                "limitations": ["PBMC cell splits evaluate within-dataset performance. RNA-based cell types are reference labels."
                                if self.dataset == "pbmc" else
                                "Joint clustering uses measured RNA and histology. Expression prediction uses histology alone."],
                "report": "specialist/generated_report_1.md" if self.dataset == "pbmc" else
                          "specialist/generated_report_2.md"}


# Compatibility names for archived replay cases and earlier imports. New code uses
# the domain names above.
inspect_source = select_computational_tool
Explorer = DimensionReductionTool
Generative = GenerativeModelingTool
Multimodal = MultimodalLearningTool
