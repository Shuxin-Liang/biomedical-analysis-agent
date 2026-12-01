"""Replay fixed decision inputs and score them against independently specified cases."""
from .llm import validate
from .policy import EVOLVABLE, PolicyClient, fingerprint, read_json
from .skills.analysis_planning import validate_execution_fields


def load_cases(path, stage):
    suite = read_json(path)
    cases = []
    seen = set()
    for case in suite["cases"]:
        capture = read_json(path.parent / case["capture"])
        if capture["stage"] != stage:
            continue
        key = fingerprint({"instruction": capture["instruction"], "evidence": capture["evidence"]})
        if key in seen or any(row["id"] == case["id"] for row in cases):
            raise ValueError("Evaluation cases must have distinct IDs and inputs.")
        seen.add(key)
        if case["split"] not in {"development", "holdout"}:
            raise ValueError("Case split must be development or holdout.")
        labeled = {"task_route": "tasks", "analysis_plan": "tasks",
                   "literature_recommendations": "recommendations", "report_critic": "issues"}[stage]
        if not isinstance(case["expected"].get(labeled), list):
            raise ValueError(f"Case {case['id']} needs an explicit expected {labeled} list.")
        cases.append({**case, "source_run": case.get("source_run", capture.get("source_run")),
                      "input": capture, "input_sha256": fingerprint(capture)})
    if {row["split"] for row in cases} != {"development", "holdout"}:
        raise ValueError(f"{stage} needs both development and holdout cases.")
    return cases


def score_route(answer, evidence, expectation):
    from .skills.understanding_task import route_is_valid

    selected = set(answer["tasks"])
    target = set(expectation["tasks"])
    return {"valid": int(route_is_valid(answer, evidence["specialist"], evidence["allowed_tasks"])),
            "tasks_covered": len(selected & target), "no_unrequested_task": int(selected <= target),
            "embedding_goal_preserved": int(answer["embedding_eda"] == expectation.get("embedding_eda", False))}


def score_literature(answer, evidence, expectation):
    eligible = {item["paper_id"] for item in evidence["validated_excerpts"] if item["supported_claim"].strip()}
    rows = answer["recommendations"]
    required = {(row["task"], row["kind"]) for row in expectation["recommendations"]}
    supported = {(row["task"], row["kind"]) for row in rows
                 if row["evidence_refs"] and set(row["evidence_refs"]) <= eligible}
    return {"recommendations_covered": len(required & supported),
            "citations_valid": int(all(row["evidence_refs"] and set(row["evidence_refs"]) <= eligible for row in rows)),
            "substantive_fields": int(all(all(row[key].strip() for key in ("name", "rationale", "applicability_limit"))
                                           for row in rows))}


def score_plan(answer, receipt, evidence, expectation):
    from mmagent.agent import METRICS, TrainingPlanError, validate_plan

    target = set(expectation["tasks"])
    tasks = set(answer["tasks"])
    eligible = set(evidence["eligible_evidence_refs"])
    refs = [ref for row in answer["candidates"] for ref in row["evidence_refs"]]
    refs += answer["evaluation_evidence_refs"] + answer["preprocessing_evidence_refs"]
    valid = answer["status"] == "unsupported" and not target and not tasks
    if answer["status"] == "supported":
        settings = evidence["preprocessing_defaults"]
        cfg = {**settings, "annotation": {"clusterer": settings.get("annotation_clusterer")}}
        context = evidence["scientific_context"]
        dataset = expectation["dataset"]
        try:
            plan = validate_plan(answer, dataset, evidence["user_goal"], evidence["data_profile"], cfg,
                                 evidence["max_candidates"], evidence["models"], receipt, "policy_replay")
            validate_execution_fields(answer, list(target), METRICS, context["recommendations"],
                                      context["fixed_protocol"], plan["preprocessing"])
            valid = tasks == target
        except (ValueError, TrainingPlanError):
            valid = False
    return {"plan_valid": int(valid), "tasks_covered": len(tasks & target),
            "no_unrequested_task": int(tasks <= target), "citations_valid": int(set(refs) <= eligible),
            "citations_used_when_required": int(bool(refs) or not expectation.get("require_citations", False))}


def score_critic(answer, evidence, expectation):
    from .skills.scientific_reporting import validate_critique

    sections = evidence["draft_sections"]
    actual = answer["issues"]
    try:
        validate_critique(actual, sections)
        valid = 1
    except ValueError:
        valid = 0
    unmatched = actual.copy() if valid else []
    matched = 0
    for wanted in expectation["issues"]:
        for index, issue in enumerate(unmatched):
            anchor = wanted.get("excerpt", "").casefold()
            actual_anchor = issue["excerpt"].strip().casefold()
            if (issue["section"] == wanted["section"] and issue["category"] == wanted["category"]
                    and ("severity" not in wanted or issue["severity"] == wanted["severity"])
                    and (not anchor or (actual_anchor and (anchor in actual_anchor or actual_anchor in anchor)))
                    and all(word.casefold() in issue["issue"].casefold() for word in wanted.get("issue_contains", []))):
                unmatched.pop(index)
                matched += 1
                break
    return {"anchors_valid": valid, "findings_detected": matched,
            "no_spurious_findings": -len(unmatched) if valid else -len(actual)}


def score(stage, answer, receipt, case):
    evidence, expectation = case["input"]["evidence"], case["expected"]
    if stage == "analysis_plan":
        return score_plan(answer, receipt, evidence, expectation)
    grader = {"task_route": score_route, "literature_recommendations": score_literature,
              "report_critic": score_critic}[stage]
    return grader(answer, evidence, expectation)


def replay(stage, cases, baseline, candidate, client):
    if stage not in EVOLVABLE:
        raise ValueError("Unknown replay stage.")
    rows = []
    for case in cases:
        call = case["input"]
        row = {key: case[key] for key in ("id", "split", "input_sha256")}
        rows.append(row)
        for label, policy in (("baseline", baseline), ("candidate", candidate)):
            try:
                answer, receipt = PolicyClient(client, policy).query(
                    stage, call["instruction"], call["evidence"], call["schema"], **call["options"])
                validate(answer, call["schema"])
                metrics = score(stage, answer, receipt, case)
                row[label] = {"answer": answer, "receipt": receipt, "metrics": metrics}
            except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                row[label] = {"error": str(exc)}
        if all("metrics" in row[label] for label in ("baseline", "candidate")):
            original, proposed = row["baseline"], row["candidate"]
            identity = lambda record: (record["receipt"].get("backend"), record["receipt"].get("model"))
            if identity(original) == identity(proposed) and all(identity(original)):
                row["delta"] = {key: proposed["metrics"][key] - value for key, value in original["metrics"].items()}
                hard = {"valid", "no_unrequested_task", "embedding_goal_preserved", "plan_valid", "citations_valid",
                        "substantive_fields", "anchors_valid", "citations_used_when_required"}
                row["candidate_contracts_pass"] = all(value == 1 for key, value in proposed["metrics"].items() if key in hard)
    passed = (bool(rows) and all("delta" in row and row["candidate_contracts_pass"]
                                and all(value >= 0 for value in row["delta"].values()) for row in rows)
              and any(row["split"] == "holdout" and any(value > 0 for value in row.get("delta", {}).values())
                      for row in rows))
    return {"passed": passed, "stage": stage, "cases": rows}
