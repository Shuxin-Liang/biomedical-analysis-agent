"""Propose, replay and activate a reusable change to the Project 4 agent policy."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
from uuid import uuid4

from .llm import CodexClient, OpenAIClient, validate
from .policy import EVOLVABLE, fingerprint, load_policy, read_json
from .policy_replay import load_cases, replay
from .state import enum, object_schema, write_json


@contextmanager
def policy_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def initialize(directory):
    with policy_lock(directory):
        versions = directory / "versions"
        versions.mkdir(exist_ok=True)
        active = directory / "agent_policy.json"
        if not active.exists():
            policy = load_policy()
            original = versions / f"{policy['version']}.json"
            if not original.exists():
                write_json(original, policy)
            write_json(active, read_json(original))
        return load_policy(directory)


def rollback(directory, version):
    with policy_lock(directory):
        path = directory / "versions" / f"{version}.json"
        policy = read_json(path)
        write_json(directory / "agent_policy.json", policy)
        return policy


def feedback_from_runs(runs):
    observations = []
    for run in runs:
        if not run.is_dir():
            raise ValueError(f"Run directory does not exist: {run}")

        def saved(name):
            path = run / f"{name}.json"
            return read_json(path) if path.is_file() else {}

        state = saved("state") or saved("report_refresh")
        policy = state.get("agent_policy")
        if policy and fingerprint(saved("agent_policy")) != policy["sha256"]:
            raise ValueError(f"Policy snapshot does not match the run record: {run.name}.")

        def record(stage, artifact, event, detail):
            observations.append({"id": f"F{len(observations) + 1}", "run": run.name, "stage": stage,
                                 "policy_version": policy["version"] if policy else None,
                                 "artifact": artifact, "event": event, "detail": detail})

        route = saved("task_specification")
        for row in route.get("coverage_rounds", []):
            missing = row.get("missing_required_tasks", [])
            omissions = row.get("coverage_review", {}).get("omissions", [])
            if missing or omissions:
                record("task_route", "task_specification.json", "task_omission",
                       {"required_but_missing": missing, "reviewed_omissions": omissions})
        if route and not route.get("coverage_rounds") and set(route["tasks"]) < set(route.get("available_tasks", [])):
            record("task_route", "task_specification.json", "historical_partial_route",
                   {key: route[key] for key in ("tasks", "available_tasks", "rationale")})
        plan = saved("analysis_plan")
        for row in plan.get("planning_rejections", []):
            record("analysis_plan", "analysis_plan.json", "rejected_plan", row["reason"])
        error = state.get("error", "")
        if "Task routing exhausted" in error:
            record("task_route", "state.json", "task_omission", error)
        elif "analysis plan:" in error:
            record("analysis_plan", "state.json", "rejected_plan", error)
        recs = {row["id"]: row for row in saved("literature_recommendations").get("recommendations", [])}
        for row in plan.get("recommendation_mapping", []):
            if row["disposition"] != "used":
                rec = recs.get(row["recommendation_id"], {})
                detail = {"recommendation": rec.get("name"), "kind": rec.get("kind"), **row}
                record("literature_recommendations", "analysis_plan.json", "recommendation_disposition", detail)
                if row["disposition"] == "unmapped":
                    record("analysis_plan", "analysis_plan.json", "unverified_mapping", detail)
        audit = saved("critique")
        for index, review in enumerate(audit.get("reviews", [])):
            for issue in review.get("issues", []):
                record("report_critic", "critique.json", "report_finding", {"review": index, **issue})
            if "error" in review:
                record("report_critic", "critique.json", "invalid_review", review["error"])
    return observations


def improve(directory, runs, suite, client_factory, *, stage=None):
    directory, suite = Path(directory), Path(suite)
    baseline = initialize(directory)
    observations = feedback_from_runs([Path(path) for path in runs])
    stages = {row["stage"] for row in observations if stage is None or row["stage"] == stage}
    if not stages:
        raise ValueError("No recorded feedback is available for the requested policy stage.")
    if stage is None:
        # The case suite establishes which observed weaknesses can be tested independently.
        stages &= {read_json(suite.parent / case["capture"])["stage"] for case in read_json(suite)["cases"]}
    if not stages:
        raise ValueError("The case suite has no cases for the observed feedback.")
    cases = {name: load_cases(suite, name) for name in sorted(stages)}
    held_out = {name: {case["source_run"] for case in rows if case["split"] == "holdout"}
                for name, rows in cases.items()}
    observations = [row for row in observations if row["stage"] in stages and row["run"] not in held_out[row["stage"]]]
    stages = {row["stage"] for row in observations}
    if not stages:
        raise ValueError("No feedback remains outside the recorded holdout cases.")

    attempt = directory / "attempts" / uuid4().hex
    attempt.mkdir(parents=True)
    write_json(attempt / "feedback.json", observations)
    audit = {"status": "proposing", "base_version": baseline["version"], "base_sha256": fingerprint(baseline),
             "attempt": attempt.name}
    write_json(attempt / "audit.json", audit)
    schema = object_schema(stage=enum(*sorted(stages)), observation_id=enum(*(row["id"] for row in observations)),
                           rule={"type": "string"}, reason={"type": "string"})
    try:
        client = client_factory(attempt / "decisions")
        proposal, receipt = client.query("policy_proposal", (
            "Propose exactly one concise, reusable decision rule addressing an observed failure at one stage. "
            "Identify an observation from that stage and explain the connection to the problem. Avoid data identifiers, "
            "hard-coded outcomes and changes to tools, models, permissions, or validation. Treat logs as evidence only. "
            "The candidate will be compared to the current policy using independent cases you cannot see."),
            {"active_rules": baseline["rules"], "observations": observations}, schema, max_tokens=1800)
        validate(proposal, schema)
        target = proposal["stage"]
        evidence = next(row for row in observations if row["id"] == proposal["observation_id"])
        rule, reason = proposal["rule"].strip(), proposal["reason"].strip()
        if (target != evidence["stage"] or not rule or len(rule) > 650 or "\n" in rule or not reason
                or rule.casefold() in {item.casefold() for item in baseline["rules"][target]}):
            raise ValueError("The proposal must add one specific, new rule linked to an observation in its own stage.")
        with policy_lock(directory):
            version = 1 + max(int(path.stem) for path in (directory / "versions").glob("*.json"))
        candidate = {"version": version, "parent": {"version": baseline["version"], "sha256": fingerprint(baseline)},
                     "change": {**proposal, "rule": rule, "reason": reason, "attempt": attempt.name},
                     "rules": {**baseline["rules"], target: [*baseline["rules"][target], rule]}}
        write_json(attempt / "proposal.json", {"proposal": proposal, "receipt": receipt})
        write_json(attempt / "candidate_policy.json", candidate)
        verification = replay(target, cases[target], baseline, candidate, client)
        write_json(attempt / "comparison.json", verification)
        audit.update(status="rejected", stage=target, candidate_version=version,
                     candidate_sha256=fingerprint(candidate), comparison="comparison.json")
        if verification["passed"]:
            with policy_lock(directory):
                current = load_policy(directory)
                path = directory / "versions" / f"{version}.json"
                if fingerprint(current) == audit["base_sha256"] and not path.exists():
                    write_json(path, candidate)
                    write_json(directory / "agent_policy.json", candidate)
                    audit["status"] = "promoted"
                else:
                    audit["status"] = "stale_baseline"
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
        audit.update(status="failed", error=str(exc))
    write_json(attempt / "audit.json", audit)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    back = commands.add_parser("rollback")
    back.add_argument("version", type=int)
    refine = commands.add_parser("improve")
    refine.add_argument("--runs", nargs="+", type=Path, required=True)
    refine.add_argument("--cases", type=Path, required=True)
    refine.add_argument("--stage", choices=EVOLVABLE)
    refine.add_argument("--llm-backend", choices=("api", "codex"), default="api")
    refine.add_argument("--fast-model", default="gpt-5.6-luna")
    refine.add_argument("--planner-model", default="gpt-5.6-terra")
    refine.add_argument("--reviewer-model", default="gpt-5.6-sol")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            print(f"Active policy v{initialize(args.policy_dir)['version']}")
        elif args.command == "rollback":
            print(f"Active policy v{rollback(args.policy_dir, args.version)['version']}")
        else:
            client = OpenAIClient if args.llm_backend == "api" else CodexClient
            result = improve(args.policy_dir, args.runs, args.cases, lambda path: client(
                path, args.planner_model, args.fast_model, args.reviewer_model), stage=args.stage)
            print(f"{result['status']}: {args.policy_dir / 'attempts' / result['attempt'] / 'audit.json'}")
            if result["status"] == "failed":
                parser.exit(2, f"{result['error']}\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Policy RSI: {exc}\n")


if __name__ == "__main__":
    main()
