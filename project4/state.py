import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


class RunState:
    def __init__(self, directory, objective, seed, source):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.record = {"version": 1, "objective": objective, "seed": seed,
                       "source": str(source), "status": "running", "stages": []}
        self.save()

    def save(self):
        write_json(self.directory / "state.json", self.record)

    def stage(self, name, value):
        path = self.directory / f"{name}.json"
        write_json(path, value)
        self.record["stages"].append({"name": name, "artifact": path.name, "sha256": digest(path)})
        self.save()
        return value

    def finish(self, status, error=None):
        self.record["status"] = status
        if error is not None:
            self.record["error"] = error
        self.save()
