"""Render domain policies in the shared personal Skill Markdown schema."""

from . import books, movietv, yelp


class HistoryPolicyRenderer:
    def render(self, user_id, aggregates):
        domain = aggregates.get('_domain', '')
        policy = {'books': books, 'movietv': movietv}.get(domain, yelp)
        preferences = policy.core_preferences(aggregates)
        strategy = policy.strategy(aggregates)
        return render_policy(user_id, preferences, strategy)


def render_policy(user_id, prefs, strategy):
    md_lines = [
        f"# Recommendation Strategy (User {user_id})",
        "",
        "## 1. Core User Model",
        "### Core Preferences",
    ]

    for attr, conf, source in prefs:
        md_lines.append(f"- **{attr}** (Confidence: {conf}, Source: {source})")

    md_lines.extend([
        "",
        "### Behavior Pattern",
        "- **Exploration Level**: moderate",
        "- **Diversity Preference**: medium",
        "- **Novelty Tolerance**: medium",
        "",
        "## 2. EVOLVABLE Strategy",
        "<!-- EVOLVABLE_START -->",
        "### Prioritization",
        "**Must Include**:",
    ])
    for mi in strategy['must_include']:
        md_lines.append(f"- {mi}")

    md_lines.append("**Should Include**:")
    for si in strategy['should_include']:
        md_lines.append(f"- {si}")

    md_lines.append("**May Include**:")
    for mi in strategy['may_include']:
        md_lines.append(f"- {mi}")

    md_lines.extend([
        "",
        "### Ranking Criteria",
        f"- **Primary**: {strategy['primary']}",
        f"- **Secondary**: {strategy['secondary']}",
        f"- **Tie Breaker**: {strategy['tie_breaker']}",
        "",
        "### Exploration",
        f"- **Budget**: {strategy['exploration_budget']}",
        "**Directions**:",
    ])
    for d in strategy['exploration_directions']:
        md_lines.append(f"- {d}")

    md_lines.append("<!-- EVOLVABLE_END -->")

    return "\n".join(md_lines)
