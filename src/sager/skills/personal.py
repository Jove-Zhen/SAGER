"""Persist personal policy skills inside one isolated run."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
import os


class PersonalSkillStore:
    def __init__(self, base_skills_dir, user_skills_dir, dataset_name="books"):
        self.base_skills_dir = Path(base_skills_dir)
        self.user_skills_dir = Path(user_skills_dir)
        self.dataset_name = dataset_name.removeprefix("instructrec-")
        self.user_skills_dir.mkdir(parents=True, exist_ok=True)
        self.user_strategy_cache = {}
        self._lock = RLock()

    def path_for(self, user_id):
        return self.user_skills_dir / f"recommendation_strategy_user_{int(user_id)}.md"

    def read(self, user_id, create_if_missing=True):
        with self._lock:
            if user_id in self.user_strategy_cache:
                return self.user_strategy_cache[user_id]
            path = self.path_for(user_id)
            if not path.exists():
                if not create_if_missing:
                    return None
                template = self.base_skills_dir / f"global_strategy_{self.dataset_name}.md"
                if not template.exists():
                    template = self.base_skills_dir / "recommendation_strategy.md"
                self.save(user_id, template.read_text(encoding="utf-8"))
            content = path.read_text(encoding="utf-8")
            self.user_strategy_cache[user_id] = content
            return content

    def _build_runtime_signals_block(self, content):
        """Collect compact runtime preference sections."""
        must_have, core_portrait, soft = [], [], []
        for line in content.splitlines():
            line = line.strip()
            if not line.startswith("-"):
                continue
            lowered = line.lower()
            if "must" in lowered or "require" in lowered:
                must_have.append(line.lstrip("- ").strip())
            elif "vibe" in lowered or "style" in lowered or "lifestyle" in lowered:
                core_portrait.append(line.lstrip("- ").strip())
            else:
                soft.append(line.lstrip("- ").strip())

        def deduplicate(values):
            seen, result = set(), []
            for value in values:
                if not value:
                    continue
                key = value.lower().replace(" ", "")
                if key not in seen:
                    seen.add(key)
                    result.append(value)
            return result

        must_have = deduplicate(must_have)[:5]
        core_portrait = deduplicate(core_portrait)[:5]
        soft = deduplicate(soft)[:5]
        lines = ["## 1.1 Runtime Signals (for Rerank)", "Must-have:"]
        lines.extend(f"- {value}" for value in must_have)
        lines.append("Core-Portrait:")
        lines.extend(f"- {value}" for value in core_portrait)
        lines.append("Soft-prefer:")
        lines.extend(f"- {value}" for value in soft)
        return "\n".join(lines).strip()

    def _ensure_runtime_signals(self, content):
        if not content or "## 1.1 Runtime Signals" in content:
            return content
        import re
        block = self._build_runtime_signals_block(content)
        match = re.search(r"(##\s*1\.\s*Core User Model.*?)(\n##\s*2\.)",
                          content, re.DOTALL | re.IGNORECASE)
        if match:
            prefix = match.group(1).rstrip()
            suffix = content[match.start(2):]
            return prefix + "\n\n" + block + "\n\n" + suffix.lstrip()
        return content.strip() + "\n\n" + block + "\n"

    def save(self, user_id, content):
        if not isinstance(content, str) or not content.strip():
            raise ValueError("A personal skill must be nonempty text")
        content = self._ensure_runtime_signals(content)
        path = self.path_for(user_id)
        with self._lock:
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                        prefix=".skill-", delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(content)
                os.replace(temporary, path)
                self.user_strategy_cache[user_id] = content
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
        return True

    def refresh(self, user_id):
        with self._lock:
            self.user_strategy_cache.pop(user_id, None)
            return self.read(user_id, create_if_missing=False)
