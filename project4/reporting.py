from collections import Counter
import json
from shutil import copyfile

from .policy import fingerprint
from .scientific import TEXT, array
from .state import enum, object_schema, write_json


SECTIONS = {"data": "Data and analytical challenges", "strategy": "Recommended and executed strategy",
            "findings": "Findings", "limits": "Limitations and next steps"}
MAX_REPORT_REVISIONS = 3
TRAIN_MEAN_PEARSON = "test.train_mean_baseline.gene_pearson"


def numbers(prefix, value, rows):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"confusion", "subsets"}:
                continue
            numbers(f"{prefix}.{key}", item, rows)
    elif type(value) in (float, int):
        rows[prefix] = value


def protocol_notes(profile, exploration, result):
    notes = {}
    spatial = profile["format"] == "visium_paired_file_layout"
    if spatial:
        notes["training_preview_scope"] = (
            f"The depth and registration diagnostics covered {exploration['previewed_training_spots']} spots "
            f"from {exploration['previewed_training_slides']} of {exploration['training_slides']} training slides.")
        if exploration["RNA"]["status"] == "completed":
            notes["training_embedding_scope"] = (
                f"The RNA embedding and its association with RNA depth use {exploration['sampled_embedding_spots']} "
                "sampled spots from the previewed training slide.")
    else:
        notes["training_preview_scope"] = (
            f"The RNA and ATAC exploration sampled {exploration['sampled_train_cells']} of "
            f"{exploration['eligible_training_cells']} eligible training cells.")
    if result["test"]["expression"] is not None:
        depth = "all measured genes per spot" if spatial else "retained RNA genes per cell after filtering"
        mse = ("mean squared error per spot–gene entry within each held-out slide, averaged equally across slides"
               if spatial else "mean squared error per cell–gene entry across held-out cells and retained genes")
        notes.update(
            expression_target=f"RNA targets are log1p(count × 10,000 / total counts across {depth}).",
            expression_mse=f"Test MSE is the {mse}, on the log-normalized RNA scale (squared units).",
            expression_count_scope="Predictive performance was evaluated on log-normalized RNA. The run did not measure "
                                   "prediction error or likelihood on the original count scale.",
            gene_pearson="Gene-wise Pearson excludes constant targets and assigns a scoring value of zero when a "
                         "prediction is constant for a varying target. Pearson itself is undefined for those genes.",
            train_mean_baseline="The training-mean baseline predicts the same value per gene for every held-out "
                                "observation. Its gene-wise Pearson is undefined and shown as N/A. The raw metrics "
                                "retain the evaluator's zero scoring convention. Use MSE for comparison with this baseline.",
        )
    selection = result["selection"]
    losses = {
        "Ridge": "The Ridge expression head fits squared error on the log-normalized RNA targets with an L2 penalty.",
        "S1": {"infonce": "The S1 encoders train with symmetric InfoNCE on paired, standardized modalities.",
               "soft": "The S1 encoders train with symmetric soft-target cross-entropy on paired, standardized modalities."},
        "S2": "The S2 encoders and decoders train with self- and cross-reconstruction MSE on standardized modalities "
              "and a weighted squared-distance alignment loss on paired embeddings.",
        "scPair": "The native scPair adapter trains negative-binomial RNA and Bernoulli ATAC prediction stages, then fits latent mappings.",
        "scPairing": "The scPairing adapter uses the upstream unsupervised trainer with reconstruction enabled.",
    }
    loss = losses.get(selection["family"])
    if isinstance(loss, dict):
        loss = loss.get(selection["training_config"].get("objective"))
    if loss:
        notes["selected_training_objective"] = loss
    return notes


def evidence_bundle(spec, profile, exploration, literature, recommendations, result, directory, figures):
    plan = result["plan"]
    measurements = {}
    numbers("validation", result["validation"], measurements)
    numbers("test", result["test"], measurements)
    refs = {ref for row in recommendations["recommendations"] for ref in row["evidence_refs"]}
    notes = protocol_notes(profile, exploration, result)
    policy_path = directory / "agent_policy.json"
    policy_receipt = None
    if policy_path.is_file():
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy_receipt = {"version": policy["version"], "sha256": fingerprint(policy)}
    manifest = directory / "specialist/data_manifest.json"
    metadata = {}
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        metadata.update({key: saved[key] for key in ("counts", "input_dim", "target_genes", "qc") if key in saved})
        partition_sizes = ", ".join(f"{split} {count:,}" for split, count in saved["counts"].items())
        notes["evaluated_partition_sizes"] = f"Retained observations by partition after preprocessing: {partition_sizes}."
        if saved.get("donor_splits"):
            donors = Counter(saved["donor_splits"].values())
            metadata["observed_donors_by_partition"] = dict(donors)
            notes["spatial_donor_split"] = (
                f"The saved execution manifest assigns each donor to one partition only: {donors['train']} train, "
                f"{donors['val']} validation and {donors['test']} test. This was one fixed partition, with no "
                "leave-one-donor-out cross-validation. The training-mean baseline uses spots in the training partition.")
    downstream = result["test"]["downstream"]
    if "classification" in downstream:
        notes["cell_type_classifier"] = (
            "The classification result measures the frozen logistic regression head on the validation-selected "
            "ATAC representation. It was scored on cells with known RNA-derived reference labels. The ATAC_LSI "
            "result, when present, is a separately fitted baseline.")
        lock = directory / "specialist/selection_lock.json"
        if lock.is_file():
            saved = json.loads(lock.read_text(encoding="utf-8"))
            metadata["classifier"] = saved["classifier"]
        config = directory / "specialist/effective_config.json"
        if config.is_file():
            saved = json.loads(config.read_text(encoding="utf-8"))
            metadata["rna_reference_annotation"] = saved["settings"]["annotation"]
    if "joint" in downstream.get("mean", {}):
        family = result["selection"]["family"]
        aligned = ("The image branch projects histology-predicted RNA into the training RNA PCA basis. "
                   "The RNA branch projects observed RNA into that same PCA basis." if family == "Ridge" else
                   "The image and RNA branches use the selected model's modality-specific encoders.")
        notes["spatial_clustering"] = (
            f"{aligned} Joint clustering uses their normalized sum. K-means fits separately to each slide, "
            "using region annotations only to score the resulting assignments. When present, RNA_only uses standardized "
            "observed RNA features, while rna_embedding uses the model's representation of observed RNA.")
    notes["uncertainty"] = "The evaluation reports point estimates. No uncertainty intervals were computed in this run."
    return {"tasks": spec["questions"], "challenges": spec["challenges"], "data_profile": profile,
            "training_exploration": exploration, "recommendations": recommendations["recommendations"],
            "retrieval_status": literature["retrieval_status"], "recommendation_gaps": recommendations["gaps"],
            "recommendation_mapping": plan["recommendation_mapping"], "candidates": plan["candidates"],
            "task_metrics": plan["task_metrics"], "selection_rule": plan["selection_rule"],
            "selection": result["selection"], "limitations": result["limitations"], "measurements": measurements,
            "downstream_status": downstream["status"], "evaluation_metadata": metadata,
            "figures": {name: path for name, path in figures}, "protocol_notes": notes, "agent_policy": policy_receipt,
            "references": [{key: row[key] for key in ("paper_id", "title", "url", "retrieval_scope")}
                           for row in literature["papers"] if row["paper_id"] in refs]}


def render(objective, sections, evidence, figures, status):
    rows = ["# Project 4 · Complex Biomedical Data Analysis", "", f"Objective — {objective}", "",
            f"Report review status — `{status}`.", ""]
    for key, heading in SECTIONS.items():
        rows.extend([f"## {heading}", "", sections[key], ""])
    rows.extend(["## Decision record", "", f"Literature retrieval — `{evidence['retrieval_status']}`.", ""])
    if evidence["agent_policy"]:
        rows.extend([f"Decision policy — version {evidence['agent_policy']['version']}.", ""])
    for challenge in evidence["challenges"]:
        rows.append(f"- {challenge['challenge']} → {challenge['design_response']} (facts: " +
                    ", ".join(challenge["fact_ids"]) + ")")
    recommendation_by_id = {row["id"]: row for row in evidence["recommendations"]}
    for row in evidence["recommendation_mapping"]:
        paper = recommendation_by_id[row["recommendation_id"]]
        decision = " ".join(part for part in (row["disposition"], row["executed_choice"]) if part)
        rows.append(f"- {paper['task']} · {paper['kind']} · **{paper['name']}** ({', '.join(paper['evidence_refs'])}) "
                    f"→ {decision}. {row['reason']}")
    rows.extend(f"- Evidence gap: {gap}" for gap in evidence["recommendation_gaps"])
    if evidence["references"]:
        rows.extend(["", "### Retrieved references", ""])
        rows.extend(f"- `{ref['paper_id']}` · [{ref['title']}]({ref['url']}) ({ref['retrieval_scope']})"
                    for ref in evidence["references"])
    rows.extend(["", "## Executed evaluation", ""])
    rows.extend(f"- {note}" for note in evidence["protocol_notes"].values())
    if evidence["downstream_status"] != "not_requested":
        rows.append(f"- Downstream evaluation status — `{evidence['downstream_status']}`.")
    for row in evidence["task_metrics"]:
        rows.append(f"- {row['task']} · **{row['metric']}**. {row['reason']}")
    rule = evidence["selection_rule"]
    rows.extend(["", f"Model selection used validation `{rule['metric']}` ({rule['direction']}). "
                 f"Selected `{evidence['selection']['winner']}`.", "", "| Measured outcome | Value |", "| --- | ---: |"])
    primary_keys = set(row["metric"] for row in evidence["task_metrics"])
    display = primary_keys | {"gene_pearson", "mse", "ari", "nmi", "macro_f1", "accuracy", "coverage"}
    if "train_mean_baseline" in evidence["protocol_notes"]:
        rows.append(f"| {TRAIN_MEAN_PEARSON} | N/A (constant predictions) |")
    for key, value in evidence["measurements"].items():
        if key == TRAIN_MEAN_PEARSON:
            continue
        if (key.startswith("test.downstream.coverage_by_split.")
                or key.rsplit(".", 1)[-1] in display and ".per_slide." not in key and ".per_type." not in key
                or ".per_slide." in key and key.endswith(".joint.coverage")):
            rows.append(f"| {key} | {value:.5g} |")
    rows.extend(["", "## Figures", "", *(f"![{name}]({path})" for name, path in figures), "",
                 "## Run artifacts", "", "[Dataset profile](dataset_profile.json) · [Training exploration](exploration.json) · "
                 "[Scientific questions](scientific_task.json) · [Literature recommendations](literature_recommendations.json) · "
                 "[Analysis plan](analysis_plan.json) · [Metrics](specialist/metrics.json) · "
                 "[Self-improvement history](critique.json)", ""])
    return "\n".join(rows)


def critique(client, sections, evidence):
    schema = object_schema(issues=array(object_schema(section=enum(*SECTIONS), severity=enum("major", "minor"),
                                                      category=enum("overclaim", "contradiction", "missing_context",
                                                                    "unsupported_citation", "evaluation_error"),
                                                      excerpt=TEXT, issue=TEXT, evidence_pointer=TEXT, change=TEXT), 0, 12))
    value, receipt = client.query("report_critic", (
        "Act as an independent scientific critic. Find overclaims and omissions in the draft using only the run evidence. "
        "Flag unseen-donor generalization from a single PBMC donor, pseudo-labels presented as independent ground truth, "
        "measured spatial RNA confused with histology-only prediction, aggregate scores treated as biological proof, "
        "unexecuted literature recommendations presented as measured outcomes, missing baselines or label coverage, "
        "and omitted limitations. Check any claim about missing analyses, figures or settings against figures and "
        "evaluation_metadata. Check that classification and ATAC_LSI are described as separate result entries. "
        "Protocol notes, label coverage and the primary metrics are rendered in the report, "
        "so account for them when flagging omissions. The train-mean Pearson "
        "is rendered as N/A regardless of the raw scoring convention. Use an exact excerpt from the selected section; "
        "leave it empty only for missing_context. "
        "Identify the actual evidence field and propose a concrete wording fix. Do not request model reselection."),
        {"draft_sections": sections, "evidence": evidence}, schema, role="review", max_tokens=3800)
    validate_critique(value["issues"], sections)
    return {**value, "receipt": receipt}


def validate_critique(issues, sections):
    for item in issues:
        excerpt = item["excerpt"].strip()
        if (excerpt and excerpt not in sections[item["section"]]) or (
            not excerpt and item["category"] != "missing_context"
        ) or not all(item[key].strip() for key in ("issue", "evidence_pointer", "change")):
            raise ValueError("Critic returned an invalid claim anchor or evidence explanation.")


def conservative_sections(evidence):
    profile = evidence["data_profile"]
    tasks = ", ".join(f"`{row['task']}`" for row in evidence["tasks"])
    modalities = ", ".join(profile["modalities"])
    notes = evidence["protocol_notes"]
    return {"data": f"The input pairs {modalities}. " + notes.get("training_preview_scope", ""),
            "strategy": f"The analysis plan specified {tasks}. " + notes.get("selected_training_objective", ""),
            "findings": "See the executed evaluation for the held-out measurements and baseline results.",
            "limits": " ".join(evidence["limitations"]) + " The narrative requires human review."}


def improve_report(client, sections, evidence, instruction, schema, save_revision):
    """Review each changed draft and retain the best reviewed version eligible for release."""
    rounds = [{"attempt": 0, "artifact": "report_draft.md"}]
    history = []
    best = None
    try:
        review = critique(client, sections, evidence)
    except (RuntimeError, ValueError) as exc:
        rounds[0].update(error=str(exc), failure_stage="review")
        return conservative_sections(evidence), "needs_human_review", "initial_review_failed", None, rounds
    rounds[0]["review"] = review
    for attempt in range(MAX_REPORT_REVISIONS + 1):
        if attempt:
            record = {"attempt": attempt}
            rounds.append(record)
            stage = "revision"
            try:
                candidate, receipt = client.query("report_revision", instruction + (
                    "Apply each critic fix using the recorded evidence. Remove claims that cannot be supported. "
                    "Preserve corrections already made and avoid reintroducing earlier findings. The returned sections "
                    "will be independently checked again."),
                    {"draft": sections, "critic": review["issues"], "earlier_findings": history[:-1],
                     "evidence": evidence}, schema, max_tokens=3600)
                record["receipt"] = receipt
                if any(not text.strip() for text in candidate.values()):
                    raise ValueError("Revision must cover all report sections.")
                record["artifact"] = save_revision(attempt, candidate)
                if all(candidate[key].strip() == sections[key].strip() for key in SECTIONS):
                    record["outcome"] = "unchanged"
                    continue
                stage = "review"
                candidate_review = critique(client, candidate, evidence)
            except (RuntimeError, ValueError) as exc:
                record.update(error=str(exc), failure_stage=stage)
                continue
            sections, review = candidate, candidate_review
            record["review"] = review
        issues = review["issues"]
        if not issues:
            return sections, "reviewed", "no_remaining_issues", attempt, rounds
        history.append(issues)
        if not any(item["severity"] == "major" for item in issues) and (best is None or len(issues) < best[0]):
            best = len(issues), attempt, sections
    if best is not None:
        return best[2], "reviewed_with_remaining_items", "revision_budget_exhausted", best[1], rounds
    return conservative_sections(evidence), "needs_human_review", "revision_budget_exhausted", None, rounds


def build_report(client, directory, objective, profile, exploration, spec, literature, recommendations, result, stem):
    figures = []
    overview = directory / "exploration/data_overview.png"
    if overview.is_file():
        figures.append(("Training data overview", "exploration/data_overview.png"))
    registration = directory / "exploration/registration.png"
    if registration.is_file():
        figures.insert(0, ("Training spot registration and RNA structure", "exploration/registration.png"))
    for name in ("confusion.png", "atac_umap.png", "paired_umap.png"):
        if (directory / "specialist" / name).is_file():
            figures.append((name.removesuffix(".png"), f"specialist/{name}"))
    slides = sorted((directory / "specialist").glob("slide_*.png"))
    figures.extend((path.stem, path.relative_to(directory).as_posix()) for path in slides[:2])
    evidence = evidence_bundle(spec, profile, exploration, literature, recommendations, result, directory, figures)
    write_json(directory / "report_evidence.json", evidence)
    schema = object_schema(**dict.fromkeys(SECTIONS, TEXT))
    instruction = ("Write concise English prose for a course analysis report. Interpret patterns and tradeoffs only from evidence. "
                   "The program renders measured scores, protocol_notes, and recommendation dispositions separately. "
                   "Preserve validation/test boundaries, keep recommendations distinct from execution, and include limitations. "
                   "Use MSE when comparing with the constant training-mean baseline. Limit preview statements to the previewed data. "
                   "Check evaluation_metadata and figures before claiming that a diagnostic or artifact was absent. "
                   "Report intervals as uncomputed. Restrict uncertainty about donor transfer to between-donor inference. "
                   "For STimage, use the observed donor-split evidence to describe this fixed run. Distinguish the "
                   "absolute test MSE difference from evidence for broad generalization. "
                   "Aim for at most 500 words across the four prose sections. Avoid repeating the evidence tables.")
    sections, draft_receipt = client.query("report_draft", instruction, evidence, schema, max_tokens=3600)
    if any(not paragraph.strip() for paragraph in sections.values()):
        raise ValueError("Draft must cover all report sections.")
    (directory / "report_draft.md").write_text(render(objective, sections, evidence, figures, "draft"), encoding="utf-8")

    def save_revision(attempt, candidate):
        path = directory / f"report_revision_{attempt}.md"
        path.write_text(render(objective, candidate, evidence, figures, "revision_candidate"), encoding="utf-8")
        return path.relative_to(directory).as_posix()

    sections, status, reason, released, rounds = improve_report(client, sections, evidence, instruction, schema, save_revision)
    reviews = [item["review"] if "review" in item else {"error": item["error"]}
               for item in rounds if "review" in item or "error" in item]
    write_json(directory / "critique.json", {"status": status, "stop_reason": reason, "released_round": released,
                                            "max_revisions": MAX_REPORT_REVISIONS, "rounds": rounds,
                                            "reviews": reviews, "draft": draft_receipt})
    path = directory / f"{stem}.md"
    path.write_text(render(objective, sections, evidence, figures, status), encoding="utf-8")
    copyfile(path, directory / "report.md")
    from .report_pdf import render_pdf

    pdf = render_pdf(path)
    return {"status": status, "stop_reason": reason, "released_round": released, "revision_attempts": len(rounds) - 1,
            "draft": "report_draft.md", "critique": "critique.json", "final": pdf.name, "markdown": path.name}
