from .state import enum, object_schema

TEXT = {"type": "string"}


def array(schema, low=0, high=12):
    return {"type": "array", "items": schema, "minItems": low, "maxItems": high}


def facts_for(profile, exploration):
    facts = {f"profile.{key}": value for key, value in profile.items() if value is not None and key != "source_sha256"}
    for key, value in exploration.items():
        if value is not None and key != "artifacts":
            facts[f"exploration.{key}"] = value
    return facts


def task_specification(client, objective, route, profile, exploration):
    facts = facts_for(profile, exploration)
    tasks = route["tasks"]
    schema = object_schema(
        questions=array(object_schema(task=enum(*tasks), question=TEXT, predictor_inputs=array(TEXT, 1, 5),
                                      target_or_reference=TEXT, interpretation_scope=TEXT), 1, len(tasks)),
        challenges=array(object_schema(challenge=TEXT, fact_ids=array(enum(*facts), 1, 5), implications=TEXT,
                                       design_response=TEXT), 1, 6),
    )
    value, receipt = client.query("understand_task", (
        "Translate the requested tasks into scientific questions and identify material challenges from observed facts. "
        "Specify prediction inputs, targets or evaluation references, and scope. Expression prediction takes only "
        "ATAC or histology as predictors. Cell-type prediction takes ATAC, with RNA-derived targets. Joint spatial "
        "clustering can use measured RNA plus histology. Explain appropriate split units, pairing, label limitations "
        "and potential confounding where evidenced. A sparse zero is distinct from missing; lack of metadata does "
        "not demonstrate an absence of batch effects. Cite one or more fact IDs for every challenge."),
        {"objective": objective, "tasks": tasks, "observations": facts}, schema, max_tokens=3500)
    if sorted(row["task"] for row in value["questions"]) != sorted(tasks):
        raise ValueError("Task specification must describe every routed task exactly once.")
    return {**value, "routed_tasks": tasks, "receipt": receipt}


def literature_recommendations(client, specification, literature):
    notes = [note for note in literature["reading"]["notes"] if note["supported_claim"].strip()]
    if not notes:
        return {"status": "insufficient_evidence", "recommendations": [],
                "gaps": ["No retrieved excerpts supported a substantive method or evaluation recommendation."]}
    ids = sorted({item["paper_id"] for item in notes})
    papers = {item["paper_id"]: {k: item[k] for k in ("title", "retrieval_scope")}
              for item in literature["papers"] if item["paper_id"] in ids}
    schema = object_schema(recommendations=array(object_schema(
        task=enum(*specification["routed_tasks"]), kind=enum("method", "metric", "baseline", "protocol"),
        name=TEXT, rationale=TEXT, applicability_limit=TEXT, evidence_refs=array(enum(*ids), 1, 4)), 0, 10),
        gaps=array(TEXT, 0, 8))
    decision, receipt = client.query("literature_recommendations", (
        "Discover and recommend named methods, metrics, baselines and protocols from these references. Prioritize "
        "task and input compatibility. No inventory of local implementations is supplied; recommendations may require "
        "new tools. Ground each recommendation in an available excerpt. If the supplied evidence lacks implementation "
        "or evaluation details, state the gap. Exclude speculative attributions and do not report experimental results."),
        {"scientific_task": specification["questions"], "challenges": specification["challenges"],
         "papers": papers, "validated_excerpts": notes}, schema, max_tokens=4500)
    rows = [{"id": f"R{i}", **row} for i, row in enumerate(decision["recommendations"], 1)]
    return {**decision, "recommendations": rows, "status": "recommended" if rows else "insufficient_evidence",
            "receipt": receipt}


def execution_fields(tasks, metrics, recommendations):
    references = [row["id"] for row in recommendations["recommendations"]]
    mapping = (array(object_schema(recommendation_id=enum(*references),
                                  disposition=enum("used", "substituted", "not_executed"),
                                  executed_choice=TEXT, reason=TEXT), len(references), len(references))
               if references else array(TEXT, 0, 0))
    return {"task_metrics": array(object_schema(task=enum(*tasks), metric=enum(*metrics), reason=TEXT),
                                 len(tasks), len(tasks)), "recommendation_mapping": mapping}


def validate_execution_fields(value, tasks, metrics, recommendations, protocol, preprocessing, *, allow_unmapped=False):
    declared = value["task_metrics"]
    if (sorted(item["task"] for item in declared) != sorted(tasks)
            or any(metrics[item["metric"]][0] != item["task"] or not item["reason"].strip() for item in declared)
            or value["metric"] not in {item["metric"] for item in declared}):
        raise ValueError("Declare one compatible primary metric per task and select the model by one of them.")
    fixed_protocol = {key: protocol[key] for key in ("split_unit", "cluster_protocol") if protocol.get(key) is not None}
    choices = {"method": {item["family"].casefold() for item in value["candidates"]},
               "metric": {item["metric"].casefold() for item in declared},
               "baseline": {name.casefold() for name in protocol["baselines"]},
               "protocol": {str(setting).casefold() for setting in fixed_protocol.values()}}
    parameters = {f"{key}={setting}".casefold() for key, setting in {**preprocessing, **fixed_protocol}.items()}
    mapped, issues = [], []
    for recommendation in recommendations["recommendations"]:
        rid, kind = recommendation["id"], recommendation["kind"]
        rows = [item for item in value["recommendation_mapping"] if item["recommendation_id"] == rid]
        if len(rows) == 1:
            item, = rows
            choice = item["executed_choice"].strip().casefold()
            if not item["reason"].strip() or (item["disposition"] == "not_executed" and choice):
                error = f"{rid}: Give a reason and leave executed_choice empty for not_executed."
            elif item["disposition"] == "not_executed" or choice in choices[kind] or (
                kind == "protocol" and {"=".join(side.strip() for side in entry.split("="))
                                        for entry in choice.split(";")} <= parameters
            ):
                mapped.append(item)
                continue
            else:
                allowed = choices[kind] | (parameters if kind == "protocol" else set())
                error = (f"{rid}: Executed {kind} choice {choice!r} does not match the plan. "
                         f"Valid choices are {', '.join(sorted(allowed)) or 'none'}.")
        else:
            error = f"{rid}: Expected one disposition, received {len(rows)}."
        issues.append(error)
        mapped.append({"recommendation_id": rid, "disposition": "unmapped", "executed_choice": "",
                       "reason": error})
    if issues and not allow_unmapped:
        raise ValueError(" ".join(issues))
    return mapped, issues
