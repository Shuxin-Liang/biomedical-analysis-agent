import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from project4.llm import EvidenceClient, validate
from project4.policy_replay import score_plan
from project4.refresh_report import refresh
from project4.orchestrator import analyze
from project4.computational_tools import (
    DimensionReductionTool,
    GenerativeModelingTool,
    MultimodalLearningTool,
)
from project4.shared_analysis_state import digest, object_schema
from project4.skills.analysis_planning import validate_execution_fields
from project4.skills.scientific_reporting import MAX_REPORT_REVISIONS, improve_report
from project4.skills.understanding_task import route_goal
from test_policy import PolicyFixture, RULE, SUITE, feedback_fixture


PAPER = {"paper_id": "fixture:p1", "title": "Synthetic test record", "url": "https://example.invalid/p1",
         "abstract": "The fixture supports comparing dispersion across models."}


class FixtureClient:
    def __init__(self, task):
        self.task = task
        self.calls = []
        self.critic_calls = 0
        self.revision_calls = 0

    def query(self, name, instruction, evidence, schema, **kwargs):
        self.calls.append((name, evidence))
        refs = [PAPER["paper_id"]]
        tasks = self.task if isinstance(self.task, list) else [self.task]
        primary = {"expression_prediction": "mse", "spatial_clustering": "ari", "cell_type_prediction": "macro_f1"}
        if name == "task_route":
            answer = {"status": "supported", "tasks": tasks, "rationale": "Test fixture route",
                      "embedding_eda": self.task == "representation_learning"}
        elif name == "task_route_critic":
            answer = {"omissions": []}
        elif name == "research_queries":
            answer = {"queries": ["synthetic test"], "rationale": "Test", "information_needed": []}
        elif name == "literature_reading_1":
            answer = {"notes": [{"paper_id": PAPER["paper_id"], "relevance": "Test",
                                 "evidence_excerpt": PAPER["abstract"], "supported_claim": "Compare dispersion",
                                 "limitations": "Synthetic fixture"}], "synthesis": "Fixture evidence"}
        elif name in {"plan_1", "task_plan_1"}:
            candidate = {"model": "count_nb_vae", "epochs": 1, "batch_size": 16, "learning_rate": .001,
                         "latent_dim": 8, "width": 16, "reason": "Test", "hyperparameter_reasoning": "Test",
                         "expected_strengths": [], "expected_failure_modes": [], "evidence_refs": refs}
            answer = {"objective_interpretation": "Test", "data_reasoning": "Test", "candidates": [candidate],
                      "evaluation_reason": "Test", "limitations": [], "evaluation_evidence_refs": refs,
                      "preprocessing_evidence_refs": []}
            if name == "plan_1":
                answer.update(proceed=True, decision_summary="Test", excluded_models=[],
                              evaluation_policy="variance_mse", checkpoint_reasoning="Test")
                answer["candidates"].append({**candidate, "model": "count_poisson_vae"})
            else:
                answer.update(evaluation_policy="reconstruction_mse", downstream_use_plan="Test")
        elif name == "review":
            answer = {"selected_trials": evidence["eligible_trials"], "candidate_assessments": [],
                      "selection_reason": "Test", "decision_comparison": "Test", "recommendations": [],
                      "limitations": [], "needs_further_work": False}
        elif name in {"interpretation", "task_interpretation"}:
            answer = {"findings": ["Fixture completed"], "recommendations": [], "limitations": []}
        elif name == "analysis_plan":
            choices = [{"name": "min_genes", "value": 1}] if "min_genes" in evidence["preprocessing_bounds"] else []
            answer = {"status": "supported", "reason": "Test", "tasks": tasks,
                      "preprocessing": choices, "preprocessing_reason": "Test",
                      "metric": primary[tasks[0]], "tolerance": 0, "evaluation_evidence_refs": [], "preprocessing_evidence_refs": [],
                      "candidates": [{"family": "Ridge", "parameters": [{"name": "alpha", "value": alpha}],
                                      "reason": "Test", "evidence_refs": refs} for alpha in (.3, 3.)]}
            if "scientific_context" in evidence:
                answer.update(task_metrics=[{"task": task, "metric": primary[task], "reason": "Fixture metric"} for task in tasks],
                              recommendation_mapping=[{"recommendation_id": "R1", "disposition": "substituted",
                                                       "executed_choice": "Ridge", "reason": "No matching adapter"}])
                if "spatial_clustering" in tasks:
                    genes = 256 if "validation_error" in evidence else 511
                    answer["recommendation_mapping"].append({"recommendation_id": "R2", "disposition": "used",
                         "executed_choice": f"n_genes={genes}; min_detection_fraction=0.01", "reason": "Fixture filtering"})
        elif name == "understand_task":
            answer = {"questions": [{"task": task, "question": "Fixture question", "predictor_inputs": ["source modality"],
                                     "target_or_reference": "Task reference", "interpretation_scope": "Within dataset"} for task in tasks],
                      "challenges": [{"challenge": "Sparse input", "fact_ids": ["profile.modalities"],
                                      "implications": "Fixture", "design_response": "Preserve pairing"}]}
        elif name == "literature_recommendations":
            answer = {"recommendations": [{"task": tasks[0], "kind": "method", "name": "External method not installed",
                       "rationale": "Fixture recommendation", "applicability_limit": "Synthetic evidence", "evidence_refs": refs}], "gaps": []}
            if "spatial_clustering" in tasks:
                answer["recommendations"].append({"task": "spatial_clustering", "kind": "protocol",
                    "name": "Training RNA feature filtering", "rationale": "Fixture recommendation",
                    "applicability_limit": "Synthetic evidence", "evidence_refs": refs})
        elif name in {"report_draft", "report_revision"}:
            if name == "report_revision":
                self.revision_calls += 1
            findings = ["The result generalizes to new donors.", "The result identifies a causal mechanism.",
                        "The result describes the held-out data."][min(self.revision_calls, 2)]
            answer = {"data": "Paired input.", "strategy": "Ridge was executed.", "limits": "Within-dataset evaluation.",
                      "findings": findings}
        elif name == "report_critic":
            self.critic_calls += 1
            answer = {"issues": []}
            if self.critic_calls == 1:
                answer["issues"].append({"section": "findings", "severity": "major", "category": "overclaim",
                                        "excerpt": "generalizes to new donors", "issue": "Unsupported scope.",
                                        "evidence_pointer": "limitations", "change": "Limit to the recorded data."})
            elif self.critic_calls == 2:
                answer["issues"].append({"section": "findings", "severity": "major", "category": "overclaim",
                                        "excerpt": "identifies a causal mechanism", "issue": "Unsupported causality.",
                                        "evidence_pointer": "limitations", "change": "Describe the held-out data."})
        elif name == "p1_plan":
            answer = {"geometry": "local", "rationale": "Test", "evaluation_evidence_refs": refs,
                      "preprocessing_evidence_refs": [], "candidates": [
                          {"method": "pca", "reason": "Test", "evidence_refs": refs}]}
        elif name == "validation_decision":
            answer = {"winner": evidence["eligible_candidates"][0], "reason": "Test"}
        else:
            raise AssertionError(f"Unexpected decision {name}")
        validate(answer, schema)
        return answer, {"backend": "test_fixture", "model": "test_fixture", "completion_id": name}

    def call(self, name, instruction, evidence, schema):
        return self.query(name, instruction, evidence, schema)[0]


class TestContracts(unittest.TestCase):
    def test_domain_named_architecture_is_importable(self):
        self.assertEqual(DimensionReductionTool.name, "dimension_reduction")
        self.assertEqual(GenerativeModelingTool.name, "generative_modeling")
        self.assertEqual(MultimodalLearningTool.name, "multimodal_learning")

    def test_unverified_recommendation_mapping_cannot_claim_execution(self):
        tasks = ["expression_prediction"]
        metrics = {"mse": (tasks[0], "min")}
        recommendations = {"recommendations": [{"id": "R1", "kind": "baseline"}, {"id": "R2", "kind": "protocol"}]}
        protocol = {"baselines": ["train-mean RNA"], "split_unit": "donor"}
        decision = {"metric": "mse", "task_metrics": [{"task": tasks[0], "metric": "mse", "reason": "Fixture"}],
                    "candidates": [{"family": "S2"}], "recommendation_mapping": [
                        {"recommendation_id": "R1", "disposition": "used", "executed_choice": "S2", "reason": "Test"},
                        {"recommendation_id": "R2", "disposition": "used", "executed_choice": "split_unit=donor", "reason": "Test"},
                    ]}
        with self.assertRaisesRegex(ValueError, "R1: Executed baseline choice"):
            validate_execution_fields(decision, tasks, metrics, recommendations, protocol, {})
        mapped, issues = validate_execution_fields(decision, tasks, metrics, recommendations, protocol, {}, allow_unmapped=True)
        self.assertEqual(mapped[1], decision["recommendation_mapping"][1])
        self.assertEqual(mapped[0]["disposition"], "unmapped")
        self.assertEqual(mapped[0]["executed_choice"], "")
        self.assertEqual(len(issues), 1)
        with self.assertRaisesRegex(ValueError, "compatible primary metric"):
            validate_execution_fields({**decision, "task_metrics": []}, tasks, metrics, recommendations, protocol, {},
                                      allow_unmapped=True)

    def test_multimodal_coverage_review_repairs_omitted_pbmc_task(self):
        task_names = ["expression_prediction", "cell_type_prediction"]
        goal = "Predict RNA from ATAC and predict RNA-reference cell types from ATAC."
        client = FixtureClient(task_names[0])
        query = client.query

        def answer(name, instruction, evidence, schema, **kwargs):
            if name == "task_route_critic":
                return {"omissions": [{"task": task_names[1], "excerpt": "predict RNA-reference cell types from ATAC",
                                       "reason": "The second clause explicitly requests ATAC-only cell typing."}]}, {}
            if evidence.get("required_tasks"):
                self.assertEqual(evidence["previous_tasks"], task_names[:1])
                client.task = task_names
            return query(name, instruction, evidence, schema, **kwargs)

        with patch.object(client, "query", side_effect=answer):
            route = route_goal(client, "multimodal_learning", goal, {}, task_names)
        self.assertEqual(route["tasks"], task_names)
        self.assertEqual(len(route["coverage_rounds"]), 2)
        self.assertEqual(route["coverage_rounds"][0]["coverage_review"]["omissions"][0]["task"], task_names[1])

    def test_unresolved_required_task_stops_before_training(self):
        tasks = ["expression_prediction", "cell_type_prediction"]
        client = FixtureClient(tasks[0])
        with self.assertRaisesRegex(ValueError, "budget.*cell_type_prediction"):
            route_goal(client, "multimodal_learning", "Predict both.", {}, tasks, required_tasks=tasks)
        self.assertEqual(len(client.calls), 3)

    def test_unchanged_major_issue_exhausts_budget_without_releasing_draft(self):
        sections = {"data": "Paired input.", "strategy": "Ridge was executed.", "limits": "Within-dataset evaluation.",
                    "findings": "The result generalizes to new donors."}
        evidence = {"data_profile": {"modalities": ["ATAC", "RNA"]}, "tasks": [{"task": "expression_prediction"}],
                    "limitations": ["Within-dataset evaluation."], "protocol_notes": {}}
        client = FixtureClient("expression_prediction")
        query = client.query

        def answer(name, instruction, evidence, schema, **kwargs):
            if name == "report_revision":
                return sections.copy(), {}
            return query(name, instruction, evidence, schema, **kwargs)

        with patch.object(client, "query", side_effect=answer):
            final, status, reason, released, rounds = improve_report(
                client, sections, evidence, "", {}, lambda attempt, _: f"round{attempt}.md")
        self.assertEqual((status, reason, released), ("needs_human_review", "revision_budget_exhausted", None))
        self.assertNotIn("new donors", final["findings"])
        self.assertEqual(client.critic_calls, 1)
        self.assertEqual([item["outcome"] for item in rounds[1:]], ["unchanged"] * MAX_REPORT_REVISIONS)

    def test_rejects_unknown_evidence_reference(self):
        client = FixtureClient("generation")
        wrapper = EvidenceClient(client, {"reading": {"notes": [{"paper_id": PAPER["paper_id"], "supported_claim": ""}]}})
        candidate = object_schema(model={"type": "string"})
        schema = object_schema(candidates={"type": "array", "items": candidate})
        with patch.object(client, "query", return_value=({"candidates": [{"evidence_refs": [PAPER["paper_id"]]}],
                          "evaluation_evidence_refs": [], "preprocessing_evidence_refs": []}, {})):
            with self.assertRaisesRegex(ValueError, "validated claim"):
                wrapper.query("plan_1", "Test", {}, schema)

    def test_rejects_cross_specialist_composition_without_embedding(self):
        client = FixtureClient("representation_learning")
        with self.assertRaisesRegex(ValueError, "registered capabilities"):
            route_goal(client, "multimodal_learning", "test", {}, ["representation_learning"])


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("numpy", "scipy", "pandas", "torch", "h5py", "sklearn", "yaml", "reportlab", "matplotlib")),
                     "Scientific Python dependencies are required for integration checks")
class TestIntegration(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        papers = self.root / "papers.json"
        papers.write_text(json.dumps([PAPER]))
        self.settings = SimpleNamespace(seed=42, max_candidates=2, max_epochs=1, train_seconds=12,
                                        offline_literature=True, papers_file=papers, paper_cache=None,
                                        search_timeout=4, threads=1, device="cpu", multimodal_config=None,
                                        markers=None, image_cache=None, native_root=self.root / "vendor",
                                        planner_model="test_fixture")

    def counts(self):
        import numpy as np

        rng = np.random.default_rng(31)
        source = self.root / "counts.npz"
        np.savez_compressed(source, gene_names=np.array([f"gene-{i}" for i in range(16)]),
                            **{f"{split}_counts": rng.poisson(2, size=(n, 16)).astype(np.int32)
                               for split, n in (("train", 40), ("val", 12), ("test", 12))})
        return source

    def run_analysis(self, task, source, goal=None):
        client = FixtureClient(task)
        out = self.root / "result"
        state = analyze(source, goal or task, out, self.settings, lambda _: client)
        self.assertEqual(state["status"], "completed")
        expected = (["dataset_profile", "exploration", "task_specification", "scientific_task", "literature",
                     "literature_recommendations", "analysis_plan", "result", "report_status"]
                    if source.suffix == ".h5" else ["dataset_profile", "task_specification", "literature", "result"])
        self.assertEqual([x["name"] for x in state["stages"]], expected)
        for stage in state["stages"]:
            self.assertEqual(stage["sha256"], digest(out / stage["artifact"]))
        calls = ["task_route", "research_queries", "literature_reading_1"]
        if source.suffix == ".h5":
            calls.insert(1, "understand_task")
        self.assertEqual([name for name, _ in client.calls[:len(calls)]], calls)
        return out, client, json.loads((out / "result.json").read_text())

    def test_p2_count_generation_uses_retrieved_evidence_and_frozen_primary_metric(self):
        out, client, result = self.run_analysis("generation", self.counts())
        self.assertEqual(result["plan"]["evaluation_policy"], "variance_mse")
        self.assertEqual(result["plan"]["evaluation_evidence_refs"], [PAPER["paper_id"]])
        self.assertEqual(client.calls[3][0], "plan_1")
        self.assertNotIn("test_n", client.calls[3][1]["profile"])
        self.assertEqual(len(result["validation"]), 2)
        best = min(result["validation"], key=lambda r: r["metrics"]["variance_mse"])
        self.assertEqual(result["test"][0]["trial_id"], best["trial_id"])
        self.assertEqual(result["selection"]["selected_trials"][0], best["trial_id"])
        self.assertTrue((out / result["report"]).is_file())
        self.assertIn(PAPER["title"], (out / "report.md").read_text())

    def test_p1_shared_route_runs_evidence_aware_exploration(self):
        import numpy as np

        source = self.root / "matrix.npz"
        np.savez(source, matrix=np.random.default_rng(42).normal(size=(38, 6)))
        out, client, result = self.run_analysis("dimension_reduction_eda", source)
        self.assertEqual(client.calls[3][0], "p1_plan")
        self.assertEqual(result["winner"], "pca")
        self.assertEqual(result["plan"]["candidates"][0]["evidence_refs"], [PAPER["paper_id"]])
        self.assertTrue((out / result["report"]).exists())

    def test_p2_representation_flows_to_train_fitted_pca(self):
        import numpy as np

        out, _, result = self.run_analysis("representation_learning", self.counts())
        self.assertEqual(result["exploration"]["rows"], {"train": 40, "val": 12, "test": 12})
        with np.load(out / "embedding_eda/coordinates.npz", allow_pickle=False) as data:
            self.assertTrue(np.allclose(data["train"].mean(axis=0), 0))
            self.assertEqual(data["test"].shape, (12, 2))

    def test_p3_paired_h5_locks_before_selected_only_test(self):
        import h5py
        import numpy as np
        import yaml
        from scipy import sparse

        rng = np.random.default_rng(99)
        source = self.root / "paired.h5"
        n, genes, peaks = 100, 22, 32
        rna, atac = rng.poisson(4, (n, genes)), rng.binomial(1, .32, (n, peaks))
        rna[:n//2, :3] += 25
        rna[n//2:, 3:6] += 25
        atac[:n//2, :8] = 1
        atac[n//2:, 8:16] = 1
        x = sparse.csc_matrix(np.column_stack((rna, atac)).T)
        with h5py.File(source, "w") as file:
            matrix = file.create_group("matrix")
            for name in ("data", "indices", "indptr", "shape"):
                matrix[name] = getattr(x, name)
            matrix["barcodes"] = np.array([f"cell-{i}" for i in range(n)], dtype="S")
            features = matrix.create_group("features")
            features["feature_type"] = np.array(["Gene Expression"] * genes + ["Peaks"] * peaks, dtype="S")
            names = [f"feature-{i}" for i in range(genes + peaks)]
            features["id"] = np.array(names, dtype="S")
            names[:6] = ["CD3D", "CD3E", "IL7R", "MS4A1", "CD79A", "CD79B"]
            features["name"] = np.array(names, dtype="S")
        cfg_path = Path(__file__).resolve().parents[1] / "configs/submission.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["pbmc"]["annotation"]["clusterer"] = "kmeans"
        cfg["pbmc"]["plot_umap"] = False
        self.settings.multimodal_config = self.root / "config.yaml"
        self.settings.multimodal_config.write_text(yaml.safe_dump(cfg))
        tasks = ["expression_prediction", "cell_type_prediction"]
        self.settings.required_tasks = tasks
        out, client, result = self.run_analysis(tasks, source, "Predict RNA and RNA-reference cell types from ATAC.")
        selected = result["selection"]["winner"]
        lock = out / "specialist/selection_lock.json"
        self.assertEqual(json.loads(lock.read_text())["winner"], selected)
        self.assertEqual(result["plan"]["tasks"], tasks)
        self.assertIn("macro_f1", result["test"]["downstream"]["classification"])
        self.assertEqual(list((out / "specialist").glob("*/test_predictions.npy")),
                         [out / "specialist" / selected / "test_predictions.npy"])
        self.assertEqual(result["plan"]["candidates"][0]["evidence_refs"], [PAPER["paper_id"]])
        requests = dict(client.calls)
        self.assertNotIn("test", requests["validation_decision"])
        self.assertNotIn("models", requests["literature_recommendations"])
        self.assertEqual(result["plan"]["recommendation_mapping"][0]["disposition"], "substituted")
        self.assertTrue((out / "exploration/RNA/truncated_svd/embedding.png").exists())
        self.assertIn("generalizes to new donors", (out / "report_draft.md").read_text())
        self.assertIn("causal mechanism", (out / "report_revision_1.md").read_text())
        final = (out / "generated_report_2.md").read_text()
        self.assertNotIn("generalizes to new donors", final)
        self.assertNotIn("causal mechanism", final)
        self.assertIn("N/A (constant predictions)", final)
        self.assertIn("retained RNA genes per cell after filtering", final)
        self.assertIn("with an L2 penalty", final)
        self.assertIn("test.downstream.coverage_by_split.test", final)
        critique = json.loads((out / "critique.json").read_text())
        self.assertEqual((critique["status"], critique["released_round"]), ("reviewed", 2))
        report_status = json.loads((out / "report_status.json").read_text())
        self.assertEqual(report_status["final"], "generated_report_2.pdf")
        self.assertTrue((out / report_status["final"]).read_bytes().startswith(b"%PDF-"))
        capture = json.loads(next((out / "policy_replay").glob("*_analysis_plan.json")).read_text())
        answer, receipt = FixtureClient(tasks).query("analysis_plan", "", capture["evidence"], capture["schema"])
        grades = score_plan(answer, receipt, capture["evidence"], {"tasks": tasks, "dataset": "pbmc"})
        self.assertEqual((grades["plan_valid"], grades["citations_valid"]), (1, 1))
        answer["candidates"][0]["evidence_refs"] = ["unsupported-reference"]
        grades = score_plan(answer, receipt, capture["evidence"], {"tasks": tasks, "dataset": "pbmc"})
        self.assertEqual(grades["citations_valid"], 0)
        self.assertEqual([len(review["issues"]) for review in critique["reviews"]], [1, 1, 0])
        revision_requests = [item for name, item in client.calls if name == "report_revision"]
        self.assertEqual(revision_requests[1]["earlier_findings"][0][0]["excerpt"], "generalizes to new donors")
        evidence = json.loads((out / "report_evidence.json").read_text())
        self.assertEqual(evidence["figures"]["confusion"], "specialist/confusion.png")
        self.assertIn("chosen_c", evidence["evaluation_metadata"]["classifier"])
        self.assertIn("test", evidence["evaluation_metadata"]["counts"])
        refreshed_out = self.root / "refreshed"
        refreshed = refresh(out, refreshed_out, lambda _: FixtureClient(tasks))
        self.assertEqual(refreshed["status"], "reviewed")
        self.assertTrue((refreshed_out / refreshed["final"]).read_bytes().startswith(b"%PDF-"))
        for artifact in ("result.json", "analysis_plan.json"):
            self.assertEqual(digest(out / artifact), digest(refreshed_out / artifact))
        self.assertEqual(digest(out / "specialist/confusion.png"), digest(refreshed_out / "specialist/confusion.png"))

    def test_p3_spatial_scientific_workflow_with_mock_image_features(self):
        import numpy as np
        import pandas as pd
        from PIL import Image

        root = self.root / "spatial"
        for path in ("Visium/gene_exp", "Visium/coord", "Visium/image", "annotation"):
            (root / path).mkdir(parents=True)
        names = ["slide0", "slide1", "slide2"]
        pd.DataFrame({"slide": names, "donor": ["d0", "d1", "d2"]}).to_csv(root / "slide_donors.csv", index=False)
        rng = np.random.default_rng(8)
        for name in names:
            n = 35
            ids = [f"spot{i}" for i in range(n)]
            pd.DataFrame(rng.poisson(3, (n, 22)), index=ids, columns=[f"Gene{i}" for i in range(22)]).to_csv(
                root / f"Visium/gene_exp/{name}_count.csv")
            pd.DataFrame({"xaxis": np.arange(n) + 5, "yaxis": np.arange(n) + 6, "r": 2}, index=ids).to_csv(
                root / f"Visium/coord/{name}_coord.csv")
            pd.DataFrame({"label": [f"layer{i % 3}" for i in range(n)]}, index=ids).to_csv(
                root / f"annotation/{name}_anno.csv")
            Image.new("RGB", (60, 60), "gray").save(root / f"Visium/image/{name}.png")
        client = FixtureClient(["expression_prediction", "spatial_clustering"])
        from project4.policy_rsi import improve

        self.settings.policy_dir = self.root / "policies"
        update = improve(self.settings.policy_dir, [feedback_fixture(self.root / "observed")], SUITE,
                         lambda _: PolicyFixture())
        self.assertEqual(update["status"], "promoted")
        query = client.query

        def check_policy(name, instruction, evidence, schema, **kwargs):
            if name == "task_route":
                self.assertIn(RULE, instruction)
            return query(name, instruction, evidence, schema, **kwargs)

        out = self.root / "spatial-result"
        def vectors(_, slide, coords, image, cached):
            return rng.normal(size=(len(coords), 14)).astype(np.float32)
        with patch("mmagent.spatial.ClipFeatures.extract", new=vectors), patch.object(client, "query", side_effect=check_policy):
            state = analyze(root, "Test both spatial tasks", out, self.settings, lambda _: client)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["agent_policy"]["version"], 2)
        self.assertEqual(json.loads((out / "agent_policy.json").read_text())["change"]["attempt"], update["attempt"])
        result = json.loads((out / "result.json").read_text())
        self.assertEqual(set(result["plan"]["tasks"]), {"expression_prediction", "spatial_clustering"})
        self.assertEqual(result["plan"]["recommendation_mapping"][1]["executed_choice"],
                         "n_genes=256; min_detection_fraction=0.01")
        rejections = result["plan"]["planning_rejections"]
        self.assertEqual(len(rejections), 1)
        self.assertIn("R2: Executed protocol choice", rejections[0]["reason"])
        self.assertIn("ari", result["test"]["downstream"]["mean"]["joint"])
        self.assertTrue((out / "exploration/registration.png").exists())
        final = (out / "generated_report_1.md").read_text()
        self.assertTrue((out / "generated_report_1.pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("Decision policy — version 2", final)
        self.assertIn("1 of 1 training slides", final)
        self.assertIn("sampled spots from the previewed training slide", final)
        self.assertIn("all measured genes per spot", final)
        self.assertIn("averaged equally across slides", final)


if __name__ == "__main__":
    unittest.main()
