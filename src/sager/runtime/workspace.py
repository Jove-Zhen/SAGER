"""Fresh run workspaces and provenance; no automatic resume or profile discovery."""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import re
import shutil

from sager.config import redact
from .integrity import record_integrity, validate_integrity


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


@dataclass(frozen=True)
class RunWorkspace:
    root: Path

    @property
    def skills(self):
        return self.root / "skills"

    @property
    def user_skills(self):
        return self.root / "user_skills"

    @property
    def traces(self):
        return self.root / "traces"

    @classmethod
    def create(cls, output_root, dataset, run_id=None):
        tag = run_id or f"{dataset}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", tag):
            raise ValueError("run-id must be a simple directory name (letters/digits/_.-)")
        root = Path(output_root).expanduser().resolve() / tag
        root.mkdir(parents=True, exist_ok=False)
        workspace = cls(root)
        for name in ("user_skills", "traces", "inputs", "debug_prompts"):
            (root / name).mkdir()
        # Copy only packaged templates into the new run.
        shutil.copytree(str(files("sager").joinpath("assets", "skills")), workspace.skills)
        return workspace

    def status(self, state, **extra):
        write_json(self.root / "status.json", {"state": state,
                   "updated_at": datetime.now(timezone.utc).isoformat(), **redact(extra)})

    def claim(self, config, dataset):
        """Atomically prevent direct API callers from executing an old run twice."""
        status_file = self.root / "status.json"
        if not status_file.is_file() or json.loads(status_file.read_text())["state"] != "prepared":
            raise ValueError("Execution requires a newly prepared workspace; resume is unsupported")
        if any(self.user_skills.iterdir()) or any(self.traces.iterdir()):
            raise ValueError("The workspace contains generated skills or traces; create a fresh run")
        manifest = json.loads((self.root / "manifest.json").read_text())
        current = {p.name: sha256(p) for p in self.skills.glob("*.md")}
        if manifest["skill_templates_sha256"] != current:
            raise ValueError("Skill templates changed after preflight; create a fresh run")
        validate_integrity(self.root, config, dataset)
        with (self.root / ".started").open("x", encoding="utf-8") as handle:
            handle.write(datetime.now(timezone.utc).isoformat() + "\n")

    def record(self, config, input_paths, user_ids, *, dataset):
        hashes = {str(Path(p).expanduser().resolve()): sha256(p) for p in input_paths}
        write_json(self.root / "inputs" / "eval_users.json", list(user_ids), exclusive=True)
        write_json(self.root / "config.resolved.json", redact(config), exclusive=True)
        write_json(self.root / "manifest.json", {
            "implementation": "sager-community", "official": False,
            "source": "SAGER community implementation",
            "run_id": self.root.name, "inputs_sha256": hashes,
            "ordered_users_sha256": hashlib.sha256(json.dumps(list(user_ids)).encode()).hexdigest(),
            "n_users": len(user_ids), "fresh_user_skill_directory": not any(self.user_skills.iterdir()),
            "skill_templates_sha256": {p.name: sha256(p) for p in self.skills.glob("*.md")},
            "features": config["features"], "eval_feedback": config["train"]["eval_feedback"],
            "parallel_workers": config["train"]["parallel_workers"],
            "warmup_parallel_workers": config["train"]["warmup_parallel_workers"],
            "pruning_domain": config["pruner"]["domain"],
        }, exclusive=True)
        record_integrity(self.root, config, dataset, hashes)
