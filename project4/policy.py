"""Versioned prompt guidance for Project 4 decisions."""
from hashlib import sha256
import json
from pathlib import Path

from .state import write_json


DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "configs/agent_policy.json"
EVOLVABLE = ("task_route", "literature_recommendations", "analysis_plan", "report_critic")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def load_policy(directory=None):
    path = Path(directory) / "agent_policy.json" if directory else DEFAULT_POLICY
    policy = read_json(path)
    if type(policy["version"]) is not int or policy["version"] < 1 or any(
            not isinstance(rules, list) or not all(isinstance(rule, str) and rule.strip() for rule in rules)
            for rules in policy["rules"].values()):
        raise ValueError("Invalid agent policy version or rules.")
    if directory and fingerprint(read_json(path.parent / "versions" / f"{policy['version']}.json")) != fingerprint(policy):
        raise ValueError("The active agent policy does not match its archived version.")
    return policy


def guidance(policy, name, instruction):
    stage = "literature_reading" if name.startswith("literature_reading_") else name
    rules = policy["rules"].get(stage, [])
    if not rules:
        return instruction
    return instruction + "\nAdditional agent policy guidance within the fixed contracts above:\n" + "\n".join(rules)


def snapshot(directory, policy):
    write_json(directory / "agent_policy.json", policy)
    return {"version": policy["version"], "sha256": fingerprint(policy), "artifact": "agent_policy.json"}


class PolicyClient:
    def __init__(self, client, policy, replay_directory=None):
        self.client = client
        self.policy = policy
        self.replay_directory = replay_directory
        self.sequence = 0

    def query(self, name, instruction, evidence, schema, **kwargs):
        if self.replay_directory is not None and name in EVOLVABLE:
            self.sequence += 1
            self.replay_directory.mkdir(exist_ok=True)
            write_json(self.replay_directory / f"{self.sequence:03d}_{name}.json", {
                "stage": name, "instruction": instruction, "evidence": evidence, "schema": schema, "options": kwargs,
                "source_run": self.replay_directory.parent.name,
            })
        return self.client.query(name, guidance(self.policy, name, instruction), evidence, schema, **kwargs)

    def call(self, name, instruction, evidence, schema):
        role = "fast" if name == "research_queries" else "plan"
        if name in {"review", "interpretation", "task_interpretation"}:
            role = "review"
        return self.query(name, instruction, evidence, schema, role=role)[0]
