"""Markdown template text and its named sections."""
import re
from typing import Dict, Optional
from pathlib import Path
from dataclasses import dataclass, field

@dataclass
class SkillSection:
    name: str
    raw_content: str

@dataclass
class SkillTemplate:
    path: Path
    name: str
    sections: Dict[str, SkillSection] = field(default_factory=dict)
    raw_text: str = ''

    @classmethod
    def from_file(cls, filepath: str) -> 'SkillTemplate':
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f'Skill file not found: {filepath}')
        text = path.read_text(encoding='utf-8')
        sections = cls._parse_sections(text)
        return cls(path=path, name=path.stem, sections=sections, raw_text=text)

    @staticmethod
    def _parse_sections(text: str) -> Dict[str, SkillSection]:
        parts = re.split('(?=^## )', text, flags=re.MULTILINE)
        sections = {}
        for part in parts:
            part = part.strip()
            if not part or not part.startswith('## '):
                continue
            lines = part.split('\n', 1)
            name = lines[0].replace('## ', '').strip()
            content = lines[1] if len(lines) > 1 else ''
            sections[name] = SkillSection(
                name=name,
                raw_content=content,
            )
        return sections

    def get_section(self, name: str) -> Optional[SkillSection]:
        for (section_name, section) in self.sections.items():
            if section_name.lower() == name.lower():
                return section
        return None


def render_template(template: str, variables: Dict[str, str]) -> str:
    result = template

    def replace_conditional(match):
        var_name = match.group(1)
        block_content = match.group(2)
        return block_content if variables.get(var_name) else ''
    result = re.sub(
        '\\{\\{#if (\\w+)\\}\\}(.*?)\\{\\{/if\\}\\}',
        replace_conditional,
        result,
        flags=re.DOTALL,
    )
    for (key, value) in variables.items():
        result = result.replace(f'{{{{{key}}}}}', str(value))
    result = re.sub('\\{\\{\\w+\\}\\}', '', result)
    return result
