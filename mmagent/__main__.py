"""Run the configured suite or execute a short integration run."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import yaml
from threadpoolctl import threadpool_limits

from .agent import TrainingPlanError, fixture_plan, recommend, require_planner_key
from .data import acquire_pbmc, acquire_st, inspect_dataset, prepare_st, read_pbmc, read_st
from .demo import pbmc_demo, spatial_demo
from .pipeline import run_dataset, write_json

NATIVE = {
    "scPair": ("https://github.com/quon-titative-biology/scPair.git",
               "c585949ca8ea1314f5e68b260e3d9c5b2dabe61c", ".", "scpair"),
    "scPairing": ("https://github.com/Ding-Group/scPairing.git",
                  "65b73be8577d2fd8ea94f4413fe2b05aaec55fe6", "src", "scPairing"),
}


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def native_sources(root, fetch=False, families=None):
    provenance = {}
    for name in NATIVE if families is None else families:
        remote, revision, package_root, module = NATIVE[name]
        location = root / name
        if fetch and not location.exists():
            location.parent.mkdir(parents=True, exist_ok=True)
            git("clone", "--quiet", "--no-checkout", remote, str(location))
            git("checkout", "--quiet", "--detach", revision, cwd=location)
        if not location.is_dir():
            raise FileNotFoundError(f"{location} is missing. Run python -m mmagent setup-native")
        actual = git("rev-parse", "HEAD", cwd=location)
        if revision != actual or git("status", "--porcelain", "--untracked-files=no", cwd=location):
            raise RuntimeError(f"{name}: expected a clean checkout of {revision}, found {actual}")
        package_path = str((location / package_root).resolve())
        if package_path not in sys.path:
            sys.path.insert(0, package_path)
        provenance[name] = {"source": remote, "commit": actual}
        if importlib.util.find_spec(module) is None:
            raise ImportError(f"Cannot import {module} from {location}")
    return provenance


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mmagent")
    parser.add_argument("command", choices=["setup-native", "prepare-data", "run-suite", "smoke-test"])
    parser.add_argument("--config", type=Path, default=Path("configs/submission.yaml"))
    parser.add_argument("--dataset", choices=["both", "pbmc", "stimage"], default="both")
    parser.add_argument("--data", type=Path, help="Paired dataset file or directory. Its contents determine the adapter.")
    parser.add_argument("--goal", help="User goal in natural language, replacing the preset's goal if supplied.")
    parser.add_argument("--image-cache", type=Path, help="Override the Visium image-feature cache location.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native-root", type=Path, default=Path("vendor"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.data and args.command != "run-suite":
        parser.error("--data is available for run-suite")
    return args


def device_for(value, demo):
    if demo or value == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if value == "auto":
            return "cpu"
        raise
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    torch.device(value)
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("Requested CUDA device is not available")
    return value


def execution_settings(dataset, settings, plan):
    resolved = {**settings, **plan["preprocessing"]}
    if dataset == "pbmc":
        resolved["annotation"] = {**settings["annotation"],
                                  "clusterer": plan["preprocessing"]["annotation_clusterer"]}
        resolved.pop("annotation_clusterer")
    return resolved


def main(argv=None):
    args = parse(argv)
    if args.command == "setup-native":
        for name, item in native_sources(args.native_root.resolve(), fetch=True).items():
            print(f"{name}: {item['commit']}")
        return 0
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    presets = ["pbmc", "stimage"] if args.dataset == "both" else [args.dataset]
    if args.command == "prepare-data":
        if "pbmc" in presets:
            acquire_pbmc(cfg["pbmc"]["root"])
        if "stimage" in presets:
            acquire_st(cfg["stimage"]["root"], cfg["stimage"]["revision"])
        return 0
    demo = args.command == "smoke-test"
    if demo:
        cfg["planner"].update(enabled=False, require_training_plan=False)
        cfg["pbmc"].update(min_genes=10, plot_umap=False)
        cfg["pbmc"]["annotation"]["clusterer"] = "kmeans"
        cfg["stimage"]["n_genes"] = 75
    try:
        require_planner_key(cfg["planner"])
        device = device_for(args.device, demo)
    except (TrainingPlanError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    seed = cfg["seed"]
    inputs = [("supplied", args.data)] if args.data else [
        (name, Path(cfg[name]["root"])) for name in presets]
    cfg["run_inputs"] = {"sources": {k: str(v) for k, v in inputs}, "explicit_goal": args.goal,
                         "image_cache": str(args.image_cache) if args.image_cache else None}
    cfg["config_sha256"] = hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()
    out = args.output or Path("runs/smoke" if demo else cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "effective_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    dictionary = yaml.safe_load(Path(cfg["marker_dictionary"]).read_text(encoding="utf-8"))
    summary, failed = {}, False
    with threadpool_limits(limits=cfg["torch_threads"]):
        for preset, source in inputs:
            name = preset
            try:
                if demo:
                    profile = {"format": "synthetic_fixture", "region_annotations": True}
                else:
                    name, profile = inspect_dataset(source, seed)
                if name in summary:
                    raise ValueError(f"More than one input resolved to the {name} adapter; run them separately")
                goal = args.goal if args.goal is not None else cfg.get("goals", {}).get(name, "")
                if not isinstance(goal, str) or not goal.strip():
                    raise ValueError("Supply a nonempty user goal through --goal or the YAML goals section")
                goal = goal.strip()
                plan = (fixture_plan(name, goal, profile, cfg[name]) if demo else
                        recommend(cfg["planner"], name, goal, profile, cfg[name]))
                target = out / name
                target.mkdir()
                write_json(target / "plan.json", plan)
                write_json(target / "evidence_snapshot.json", plan["evidence"])
                settings = execution_settings(name, cfg[name], plan)
                if args.image_cache:
                    settings["image_cache"] = str(args.image_cache)
                write_json(target / "applied_preprocessing.json", plan["preprocessing"])
                if name == "stimage" and settings["cluster_protocol"] not in {"fixed_7", "published_5_7"}:
                    raise ValueError("Invalid spatial cluster protocol")
                native = sorted({c["family"] for c in plan["candidates"]} & NATIVE.keys())
                provenance = native_sources(args.native_root.resolve(), families=native) if native else {}
                if name == "pbmc":
                    data = (pbmc_demo(settings, dictionary, seed) if demo
                            else read_pbmc(source, settings, seed))
                elif demo:
                    data = spatial_demo(settings, out, seed)
                else:
                    import torch

                    from .spatial import ClipFeatures

                    torch.set_num_threads(cfg["torch_threads"])
                    frames = read_st(source, settings["image_cache"])
                    extractor = ClipFeatures(settings, torch.device(device))
                    features = [extractor.extract(slide, coords, image, cached)
                                for slide, _, _, coords, image, _, cached in frames]
                    del extractor
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    data = prepare_st(frames, features, settings)
                    del frames, features
                winner, failures = run_dataset(name, data, settings, cfg, dictionary, target, device, plan,
                                               demo, provenance)
                summary[name] = {"winner": winner, "candidate_failures": failures}
            except Exception as exc:
                import traceback

                (out / f"{preset}_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
                summary[preset] = {"error": f"{type(exc).__name__}: {exc}"}
                failed = True
            print(preset, summary.get(preset, summary.get(name)), flush=True)
    write_json(out / "suite_summary.json", {"synthetic": demo, "device": device, "datasets": summary})
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
