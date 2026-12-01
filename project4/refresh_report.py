"""Regenerate a Project 4 report from a completed, frozen run."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from .llm import OpenAIClient
from .policy import PolicyClient, fingerprint, load_policy, read_json, snapshot
from .skills.scientific_reporting import build_report
from .shared_analysis_state import digest, write_json


INPUT_STAGES = ("dataset_profile", "exploration", "scientific_task", "literature",
                "literature_recommendations", "analysis_plan", "result")


def refresh(source, output, client_factory):
    source, output = source.resolve(strict=True), output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose a fresh output directory outside the original run.")
    state = json.loads((source / "state.json").read_text(encoding="utf-8"))
    stages = {row["name"]: row for row in state["stages"]}
    if state["status"] != "completed" or any(name not in stages for name in INPUT_STAGES):
        raise ValueError("Report refresh requires a completed multimodal run.")
    for name in INPUT_STAGES:
        if digest(source / f"{name}.json") != stages[name]["sha256"]:
            raise ValueError(f"Frozen run artifact changed: {name}.")

    output.mkdir(parents=True, exist_ok=False)
    filenames = [f"{name}.json" for name in INPUT_STAGES]
    filenames.extend(("knowledge/literature_notes.md", "specialist/data_manifest.json", "specialist/selection_lock.json",
                      "specialist/effective_config.json", "specialist/metrics.json"))
    for folder in ("exploration", "specialist"):
        filenames.extend(path.relative_to(source).as_posix() for path in (source / folder).rglob("*.png"))
    for name in filenames:
        if (source / name).is_file():
            (output / name).parent.mkdir(parents=True, exist_ok=True)
            copyfile(source / name, output / name)

    inputs = [json.loads((output / f"{name}.json").read_text(encoding="utf-8"))
              for name in INPUT_STAGES if name != "analysis_plan"]
    dataset = inputs[-1]["plan"]["dataset"]
    stem = {"stimage": "generated_report_1", "pbmc": "generated_report_2"}[dataset]
    policy_path = source / "agent_policy.json"
    policy = read_json(policy_path) if policy_path.is_file() else load_policy()
    recorded = state.get("agent_policy")
    if recorded and (not policy_path.is_file() or fingerprint(policy) != recorded["sha256"]):
        raise ValueError("The recorded run policy could not be verified.")
    policy_receipt = snapshot(output, policy)
    client = PolicyClient(client_factory(output / "decisions"), policy, output / "policy_replay")
    report = build_report(client, output, state["objective"], *inputs, stem)
    write_json(output / "report_status.json", report)
    write_json(output / "report_refresh.json", {"source_run": source.name,
               "agent_policy": policy_receipt,
               "input_sha256": {name: stages[name]["sha256"] for name in INPUT_STAGES}, "report": report})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--planner-model", default="gpt-5.6-terra")
    parser.add_argument("--reviewer-model", default="gpt-5.6-sol")
    args = parser.parse_args(argv)
    try:
        report = refresh(args.run, args.out, lambda directory: OpenAIClient(
            directory, args.planner_model, args.planner_model, args.reviewer_model))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Report refresh: {exc}\n")
    print(f"{report['status']}: {args.out / report['final']}")


if __name__ == "__main__":
    main()
