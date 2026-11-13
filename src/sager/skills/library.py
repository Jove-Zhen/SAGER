"""Run-local templates and personal policy skills."""
from typing import Dict, Optional
from pathlib import Path
from .templates import SkillTemplate
from .personal import PersonalSkillStore


class SkillLibrary:
    def __init__(self, skills_dir: str, user_skills_dir: str=None, dataset_name: str='books'):
        self.skills_dir = Path(skills_dir)
        self._skills: Dict[str, SkillTemplate] = {}
        self._load()
        self.personal_skills = None
        if user_skills_dir:
            self.personal_skills = PersonalSkillStore(
                base_skills_dir=str(skills_dir),
                user_skills_dir=user_skills_dir,
                dataset_name=dataset_name,
            )

    def _load(self) -> None:
        if not self.skills_dir.exists():
            raise FileNotFoundError(f'Skills directory not found: {self.skills_dir}')
        skills = {}
        for md_file in self.skills_dir.glob('*.md'):
            if md_file.name.startswith('_meta'):
                continue
            skill = SkillTemplate.from_file(str(md_file))
            skills[skill.name] = skill
        missing = [name for name in ['soul'] if name not in skills]
        if missing:
            raise ValueError(f'Missing required skills: {missing}')
        self._skills = skills

    def get(self, name: str) -> SkillTemplate:
        if name not in self._skills:
            raise KeyError(f'Skill not found: {name}')
        return self._skills[name]

    def reload_all(self) -> None:
        self._load()

    def personal_policy(self, user_id: int, *, create: bool = True) -> Optional[str]:
        if self.personal_skills is not None:
            return self.personal_skills.read(user_id, create_if_missing=create)
        template = self._skills.get('recommendation_strategy')
        return template.raw_text if template is not None else None

    def get_soul_preamble(self) -> str:
        soul = self.get('soul')
        identity = soul.get_section('Identity')
        values = soul.get_section('Values')
        parts = []
        if identity:
            parts.append(f'## Identity\n{identity.raw_content}')
        if values:
            parts.append(f'## Values\n{values.raw_content}')
        return '\n\n'.join(parts)

