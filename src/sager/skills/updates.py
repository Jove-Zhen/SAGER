"""Merge contrastive feedback into confidence-tiered preferences."""

import re


def merge_incremental_preferences(current_strategy: str, incremental_update: dict) -> str:
    """Merge confidence-tiered preference increments into Markdown."""
    new_preferences = incremental_update.get("new_preferences", [])
    reinforced = incremental_update.get("reinforced", [])
    weakened = incremental_update.get("weakened", [])
    preferences = []
    match = re.search(
        r'### Core Preferences\s*\n(.*?)(?=\n###|\n## |\Z)',
        current_strategy, re.DOTALL,
    )
    if match:
        for line in match.group(1).strip().split('\n'):
            parsed = re.match(
                r'-\s*\*\*(.+?)\*\*\s*\(Confidence:\s*(\w+),\s*Source:\s*(\w+)\)',
                line.strip(),
            )
            if parsed:
                preferences.append({"attribute": parsed.group(1), "confidence": parsed.group(2),
                                    "source": parsed.group(3)})
    tiers = ["low", "medium", "high"]
    reinforced_attributes = {entry["attribute"].lower() for entry in reinforced}
    for preference in preferences:
        if preference["attribute"].lower() in reinforced_attributes:
            confidence = preference["confidence"]
            index = tiers.index(confidence) if confidence in tiers else 1
            preference["confidence"] = tiers[min(index + 1, 2)]
            preference["source"] = "confirmed"
    weakened_attributes = {entry["attribute"].lower() for entry in weakened}
    for preference in preferences:
        if preference["attribute"].lower() in weakened_attributes:
            confidence = preference["confidence"]
            index = tiers.index(confidence) if confidence in tiers else 1
            preference["confidence"] = tiers[max(index - 1, 0)]
    existing_attributes = {preference["attribute"].lower() for preference in preferences}
    for entry in new_preferences:
        attribute = entry["attribute"]
        if attribute.lower() not in existing_attributes:
            preferences.append({"attribute": attribute, "confidence": "low", "source": "emerging"})
    lines = [f"- **{p['attribute']}** (Confidence: {p['confidence']}, Source: {p['source']})"
             for p in preferences]
    core = "### Core Preferences\n" + "\n".join(lines)
    if not match:
        return current_strategy
    before = current_strategy[:match.start()]
    boundary = re.search(r'\n(### |\n## )', current_strategy[match.start():])
    after = current_strategy[match.start() + boundary.start():] if boundary else ""
    return before + core + "\n" + after
