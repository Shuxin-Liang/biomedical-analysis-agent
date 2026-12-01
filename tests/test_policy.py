from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from project4.policy import load_policy, read_json
from project4.policy_rsi import improve, rollback
from project4.shared_analysis_state import write_json


SUITE = Path(__file__).resolve().parents[1] / "configs/policy_cases/routing.json"
RULE = ("Account for each independently requested work product explicitly, including secondary evaluations, "
        "and preserve an explicit restriction to a single work product.")


class PolicyFixture:
    """Deterministic model double reproducing the historical task omission."""

    def __init__(self, regress=False):
        self.regress = regress

    def query(self, name, instruction, evidence, schema, **kwargs):
        if name == "policy_proposal":
            feedback = evidence["observations"][0]
            answer = {"stage": "task_route", "observation_id": feedback["id"], "rule": RULE,
                      "reason": "The router discarded a requested secondary analysis despite technical support."}
        else:
            has_repair = RULE in instruction
            single = "Limit the analysis" in evidence["goal"]
            allowed = evidence["allowed_tasks"]
            tasks = allowed if has_repair and (not single or self.regress) else ["expression_prediction"]
            answer = {"status": "supported", "tasks": tasks, "rationale": "Routing fixture", "embedding_eda": False}
        return answer, {"backend": "fixture", "model": "fixture", "completion_id": name}


def feedback_fixture(directory):
    directory.mkdir()
    write_json(directory / "task_specification.json", {"tasks": ["expression_prediction"],
               "available_tasks": ["expression_prediction", "cell_type_prediction"],
               "rationale": "Only one primary task was routed even though both were requested."})
    return directory


class TestPolicyRSI(unittest.TestCase):
    def test_promotes_holdout_improvement_and_preserves_rollback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "policies"
            attempt = improve(store, [feedback_fixture(root / "observed")], SUITE, lambda _: PolicyFixture())
            self.assertEqual(attempt["status"], "promoted")
            active = load_policy(store)
            self.assertEqual(active["version"], 2)
            self.assertEqual(active["rules"]["task_route"][-1], RULE)
            old = rollback(store, 1)
            self.assertEqual(load_policy(store), old)
            self.assertEqual(read_json(store / "versions/2.json"), active)

    def test_guardrail_regression_prevents_activation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "policies"
            attempt = improve(store, [feedback_fixture(root / "observed")], SUITE, lambda _: PolicyFixture(regress=True))
            self.assertEqual(attempt["status"], "rejected")
            self.assertEqual(load_policy(store)["version"], 1)
            audit = read_json(store / 'attempts' / attempt['attempt'] / 'comparison.json')
            self.assertEqual(audit['cases'][-1]['delta']['no_unrequested_task'], -1)
            self.assertFalse((store / "versions/2.json").exists())
