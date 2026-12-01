import argparse
import json
import os
from pathlib import Path

from .llm import CodexClient, OpenAIClient
from .orchestrator import analyze


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan and run a biomedical analysis on local data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--require-task", dest="required_tasks", action="append", default=[],
                        help="Require a named task to be routed. Repeat for multiple tasks.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--policy-dir", type=Path, default=os.environ.get("PROJECT4_POLICY_DIR"),
                        help="Read the active versioned decision policy from this directory")
    parser.add_argument("--rsi-cases", type=Path,
                        help="After a completed analysis, try one policy update using this labeled replay suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast-model", default="gpt-5.6-luna")
    parser.add_argument("--planner-model", default="gpt-5.6-terra")
    parser.add_argument("--reviewer-model", default="gpt-5.6-sol")
    parser.add_argument("--llm-backend", choices=("api", "codex"), default="api")
    parser.add_argument("--offline-literature", action="store_true", help="Read scholarly cache only")
    parser.add_argument("--papers-file", type=Path, help="Use supplied scholarly metadata for evidence extraction")
    parser.add_argument("--paper-cache", type=Path)
    parser.add_argument("--search-timeout", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=20, help="Generative-model epoch limit per candidate")
    parser.add_argument("--train-seconds", type=int, default=180,
                        help="Generative-model training time budget per candidate")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--multimodal-config", type=Path)
    parser.add_argument("--markers", type=Path)
    parser.add_argument("--native-root", type=Path, default=Path("vendor"))
    parser.add_argument("--image-cache", type=Path)
    parser.add_argument("--pbmc-donors", type=int, help="Known donor count from the PBMC dataset metadata")
    parser.add_argument("--eda-label", help="Label column for exploratory CSV input")
    parser.add_argument("--eda-row-id", help="Row ID column for exploratory CSV input")
    parser.add_argument("--eda-counts", action="store_true", help="Apply raw-count normalization for exploration")
    parser.add_argument("--eda-max-samples", type=int, default=2000, help="Row limit for exploratory analysis")
    parser.add_argument("--p1-label", dest="eda_label", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p1-row-id", dest="eda_row_id", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p1-counts", dest="eda_counts", action="store_true",
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p1-max-samples", dest="eda_max_samples", type=int,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.rsi_cases and not args.policy_dir:
        parser.error("--rsi-cases requires --policy-dir.")
    if (not args.goal.strip() or not 1 <= args.max_candidates <= 6 or not 1 <= args.search_timeout <= 20
            or not 5 <= args.eda_max_samples <= 10000 or args.seed < 0 or (args.pbmc_donors is not None and args.pbmc_donors < 1)
            or min(args.max_epochs, args.train_seconds, args.threads) < 1):
        parser.error("Supply a nonempty goal and valid search and training budgets.")
    try:
        client = OpenAIClient if args.llm_backend == "api" else CodexClient

        def client_factory(directory):
            return client(directory, args.planner_model, args.fast_model, args.reviewer_model)

        if args.rsi_cases:
            from .policy_rsi import initialize

            initialize(args.policy_dir)
        state = analyze(args.data, args.goal.strip(), args.out, args, client_factory)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Project 4: {exc}\n")
    output = args.out.resolve()
    status_path = output / "report_status.json"
    report = json.loads(status_path.read_text(encoding="utf-8"))["final"] if status_path.is_file() else "report.md"
    print(f"{state['status']}: {output / report}")
    if args.rsi_cases and state["status"] == "completed":
        from .policy_rsi import improve
        from .shared_analysis_state import write_json

        try:
            update = improve(args.policy_dir, [output], args.rsi_cases, client_factory)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            update = {"status": "skipped", "reason": str(exc)}
        write_json(output / "policy_update.json", update)
        print(f"Policy update {update['status']}: {output / 'policy_update.json'}")
    return 0 if state["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
