# User Skill Incremental Update (Chain-of-Thought)

## Purpose
Incrementally update an existing user skill based on a new interaction. Instead of generating a complete new skill, output ONLY the changes (additions, reinforcements, and weakening of existing preferences).

**Key Principle**: The existing skill was built from the user's long-term history statistics. A single new interaction should REFINE it, not REPLACE it. Preserve high-confidence long-term preferences.

---

## Input Context

### User Information
- **User ID**: {{user_id}}
- **Interaction Count**: {{n_interactions}}

### Current Interaction
- **Positive Sample** (user chose): {{positive_item}}
  - Description: {{positive_description}}

- **Negative Samples** (recommended but NOT chosen):
{{negative_items}}
  - Note: Unselected ≠ hated. Use only as contrast.

### Existing User Skill (from history statistics + prior updates)
{{current_user_strategy}}

### User Memory
{{user_memory}}

---

## Analysis Task

Analyze this NEW interaction against the EXISTING skill:

1. **Does this interaction REINFORCE any existing preferences?**
   - Which existing Core Preferences are supported by this choice?

2. **Does this interaction REVEAL new preferences not in the existing skill?**
   - What new signals emerge from this choice?
   - Are they exploratory or consistent with existing patterns?

3. **Does this interaction WEAKEN any existing preferences?**
   - Only if the positive choice clearly contradicts an existing preference
   - Be conservative: a single interaction rarely invalidates a long-term pattern

---

## Output Format

```json
{
  "analysis": "Brief reasoning about what this interaction tells us (2-3 sentences)",
  "incremental_update": {
    "new_preferences": [
      {"attribute": "specific new preference", "reason": "why this interaction suggests it"}
    ],
    "reinforced": [
      {"attribute": "existing preference text (exact match)", "evidence": "how this interaction supports it"}
    ],
    "weakened": [
      {"attribute": "existing preference text (exact match)", "reason": "why this interaction contradicts it"}
    ]
  }
}
```

## Constraints

1. **Conservative**: A single interaction should NOT override long-term patterns. Prefer reinforcing over weakening.
2. **Specific**: New preferences must be concrete (e.g., "Korean BBQ restaurants" not "food").
3. **Minimal**: Only output genuine new signals. If the interaction perfectly matches existing skill, `new_preferences` and `weakened` should be empty.
4. **No Must-Avoid**: Never suggest hard rejection rules from a single non-selection.
