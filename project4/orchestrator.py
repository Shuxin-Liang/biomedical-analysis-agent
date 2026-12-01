from pathlib import Path

from .llm import EvidenceClient
from .knowledge_tools.evidence_extraction import research_literature
from .policy import PolicyClient, load_policy, snapshot
from .scientific import TEXT, array
from .skills.understanding_data import select_computational_tool
from .shared_analysis_state import SharedAnalysisState, enum, object_schema


class TrainingDecisionClient:
    def __init__(self, client):
        self.client = client

    def call(self, name, instruction, evidence, schema):
        if name not in {"interpretation", "task_interpretation"} and "profile" in evidence:
            missing = evidence["profile"].get("actual_missing_fraction", {})
            evidence = {**evidence, "profile": {
                key: value for key, value in evidence["profile"].items()
                if key not in {"test_n", "evaluation_subsampled", "actual_missing_fraction"}
            }}
            if "train" in missing:
                evidence["profile"]["training_missing_fraction"] = missing["train"]
        return self.client.call(name, instruction, evidence, schema)


def route_is_valid(answer, specialist, tasks):
    selected = answer["tasks"]
    return not (not answer["rationale"].strip() or len(selected) != len(set(selected)) or set(selected) - set(tasks)
                or (answer["status"] == "supported") != bool(selected)
                or (specialist not in {"multimodal_learning", "p3_multimodal"} and len(selected) > 1)
                or (answer["embedding_eda"] and
                    (specialist not in {"generative_modeling", "p2_generative"}
                     or selected != ["representation_learning"])))


def route_goal(client, specialist, objective, profile, tasks, required_tasks=()):
    required = set(required_tasks)
    if required - set(tasks):
        raise ValueError(f"Required tasks lack dataset prerequisites: {', '.join(sorted(required - set(tasks)))}.")
    if not tasks:
        return {"status": "unsupported", "tasks": [], "embedding_eda": False,
                "rationale": "The input does not meet the prerequisites of an available analysis."}
    schema = object_schema(status=enum("supported", "unsupported"),
                           tasks={"type": "array", "items": enum(*tasks)},
                           embedding_eda={"type": "boolean"}, rationale={"type": "string"})
    multimodal = specialist in {"multimodal_learning", "p3_multimodal"}
    instruction = (
        "Map the user's goal to executable tasks. Reject unsupported directions, modalities, causal or clinical "
        "claims, and goals outside the registered capabilities. The multimodal specialist can execute multiple tasks. "
        "Include every supported analysis explicitly requested for that specialist. The other specialists accept a single "
        "task. Set embedding_eda only for the generative representation_learning task when a downstream exploration or "
        "visualization of the learned embedding is part of the goal. Multimodal expression prediction maps ATAC "
        "or histology to RNA, cell type prediction uses RNA-derived reference labels, and spatial clustering uses "
        "observed RNA and histology. Dimension reduction EDA accepts descriptive visualization and geometric "
        "exploration of a feature matrix. Include required tasks and preserve previously selected tasks on revision. "
        "If unsupported, return no tasks.")
    evidence = {"goal": objective, "specialist": specialist, "profile": profile, "allowed_tasks": tasks}
    rounds = []
    previous = []
    omissions = []
    for attempt in range(3):
        answer, receipt = client.query("task_route", instruction, {
            **evidence, "required_tasks": sorted(required), "previous_tasks": previous, "omissions": omissions,
        }, schema, role="fast", max_tokens=1500)
        selected = answer["tasks"]
        if not route_is_valid(answer, specialist, tasks):
            raise ValueError("The routed tasks violate the registered capabilities.")
        record = {"attempt": attempt, "route": answer, "receipt": receipt}
        rounds.append(record)
        required.update(previous)
        missing = required - set(selected)
        record["missing_required_tasks"] = sorted(missing)
        remaining = sorted(set(tasks) - set(selected))
        if multimodal and not missing and remaining:
            audit, audit_receipt = client.query("task_route_critic", (
                "Check whether this route omitted any explicitly requested and technically supported analysis. "
                "The multimodal specialist accepts multiple tasks. Report only omitted tasks, each supported by an "
                "exact nonempty excerpt from the user's objective, and explain why that excerpt requests that task. "
                "ATAC-to-RNA or histology-to-RNA maps to expression_prediction, ATAC-to-RNA reference labels maps "
                "to cell_type_prediction, and spatial clustering of measured RNA and histology maps to spatial_clustering."),
                {"goal": objective, "route": answer, "unselected_capabilities": remaining},
                object_schema(omissions=array(object_schema(task=enum(*remaining), excerpt=TEXT, reason=TEXT),
                                              0, len(remaining))), role="review", max_tokens=1500)
            omissions = audit["omissions"]
            if (len({row["task"] for row in omissions}) != len(omissions)
                    or any(not row["excerpt"].strip() or row["excerpt"] not in objective or not row["reason"].strip()
                           for row in omissions)):
                raise ValueError("The task coverage review supplied an invalid objective excerpt.")
            record["coverage_review"] = {**audit, "receipt": audit_receipt}
            required.update(row["task"] for row in omissions)
            missing = required - set(selected)
        if not missing:
            return {**answer, "receipt": receipt, "coverage_rounds": rounds}
        previous = selected
    raise ValueError(f"Task routing exhausted its improvement budget with missing tasks: {', '.join(sorted(missing))}.")


def decision_references(plan):
    return sorted({*plan.get("evaluation_evidence_refs", []), *plan.get("preprocessing_evidence_refs", []),
                   *(ref for row in plan.get("candidates", []) for ref in row.get("evidence_refs", []))})


def write_report(directory, objective, specialist, route, literature=None, result=None):
    lines = ["# Project 4 analysis", "", f"Objective — {objective}", "", f"Specialist — `{specialist}`", "",
             f"Task decision — {route['rationale']}"]
    if route["status"] == "unsupported":
        lines.extend(["", "The requested analysis is outside the supported tasks for this input."])
    if literature is not None:
        lines.extend(["", "## Literature and planning", "",
                      f"Retrieval status — `{literature['retrieval_status']}`."])
        references = decision_references((result or {}).get("plan", {}))
        if references:
            by_id = {record["paper_id"]: record for record in literature["papers"]}
            lines.extend(["", "Sources cited in the executable plan", ""])
            for ref in references:
                paper = by_id[ref]
                lines.append(f"- [{paper['title']}]({paper['url']}) (`{paper['retrieval_scope']}`)")
        else:
            lines.extend(["", "The executable plan carries no source citations."])
        lines.extend(["", "See [literature notes](knowledge/literature_notes.md) and the [saved results](result.json)."])
    if result is not None:
        lines.extend(["", "## Results", "", f"Execution status — `{result['status']}`."])
        selection = result.get("selection") or {}
        chosen = selection.get("winner") or ", ".join(selection.get("selected_trials", []))
        if chosen:
            lines.extend(["", f"Validation-selected candidate — `{chosen}`."])
        if result.get("winner"):
            lines.extend(["", f"Recommended exploratory embedding — `{result['winner']}`."])
        if result.get("report"):
            lines.extend(["", f"[Specialist report]({result['report']})"])
        if result.get("exploration"):
            subdir = "embedding_eda" if route["embedding_eda"] else "specialist"
            ratios = result["exploration"]["explained_variance_ratio"]
            lines.extend(["", f"First two PCA axes explain {sum(ratios):.1%} of variance in the fitted data.", "",
                          f"[PCA coordinates]({subdir}/coordinates.csv)"])
            if result["exploration"]["figure"]:
                lines.extend(["", f"[PCA figure]({subdir}/pca.png)"])
        if result.get("limitations"):
            lines.extend(["", "## Limitations", "", *(f"- {limit}" for limit in result["limitations"])])
    lines.extend(["", "[Run state](state.json)", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(source, objective, output, settings, client_factory):
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if source.is_dir() and output.is_relative_to(source):
        raise ValueError("Place run outputs outside the input dataset directory.")
    policy = load_policy(getattr(settings, "policy_dir", None))
    state = SharedAnalysisState(output, objective, settings.seed, source)
    try:
        state.record["agent_policy"] = snapshot(state.directory, policy)
        state.save()
        specialist = select_computational_tool(source, settings.seed, explorer_options={
            "label": getattr(settings, "eda_label", getattr(settings, "p1_label", None)),
            "row_id": getattr(settings, "eda_row_id", getattr(settings, "p1_row_id", None)),
            "counts": getattr(settings, "eda_counts", getattr(settings, "p1_counts", False)),
            "max_samples": getattr(settings, "eda_max_samples", getattr(settings, "p1_max_samples", 2000)),
        })
        work = state.directory / "specialist"
        work.mkdir()
        profile = specialist.profile(work)
        multimodal = specialist.name == "multimodal_learning"
        if multimodal and specialist.dataset == "pbmc" and getattr(settings, "pbmc_donors", None) is not None:
            profile["groups"]["donors"] = settings.pbmc_donors
            profile["donor_count_source"] = "Provided on the command line as dataset metadata"
        state.stage("dataset_profile", profile)
        exploration = state.stage("exploration", specialist.explore(state.directory / "exploration")) if multimodal else None
        tasks = specialist.capabilities(profile)
        client = (PolicyClient(client_factory(state.directory / "decisions"), policy, state.directory / "policy_replay")
                  if tasks else None)
        route = state.stage("task_specification", {
            "specialist": specialist.name, "available_tasks": tasks,
            **route_goal(client, specialist.name, objective, profile, tasks, getattr(settings, "required_tasks", ())),
        })
        if route["status"] == "unsupported":
            write_report(state.directory, objective, specialist.name, route)
            state.finish("unsupported")
            return state.record
        knowledge = state.directory / "knowledge"
        knowledge.mkdir()
        specification = None
        if multimodal:
            from .skills.understanding_task import task_specification

            specification = state.stage("scientific_task", task_specification(client, objective, route, profile, exploration))
        literature = state.stage("literature", research_literature(
            client, profile, objective, knowledge, settings.offline_literature,
            settings.papers_file, settings.search_timeout, settings.paper_cache, scientific_task=specification))
        extra = {}
        if multimodal:
            from .skills.analysis_planning import literature_recommendations

            recommendations = state.stage("literature_recommendations", literature_recommendations(client, specification, literature))
            extra = {"scientific_context": {"specification": specification, "exploration": exploration,
                                           "recommendations": recommendations}, "record_plan": state.stage}
        result = state.stage("result", specialist.execute(
            objective, route, EvidenceClient(client, literature), work, settings, **extra))
        if multimodal:
            from .skills.scientific_reporting import build_report

            stem = "generated_report_1" if specialist.dataset == "stimage" else "generated_report_2"
            report = build_report(client, state.directory, objective, profile, exploration,
                                  specification, literature, recommendations, result, stem)
            state.stage("report_status", report)
        else:
            write_report(state.directory, objective, specialist.name, route, literature, result)
        state.finish(result["status"])
    except Exception as exc:
        state.finish("failed", f"{type(exc).__name__}: {exc}")
        raise
    return state.record


# Compatibility name for extensions written before the architecture rename.
TrainingClient = TrainingDecisionClient
