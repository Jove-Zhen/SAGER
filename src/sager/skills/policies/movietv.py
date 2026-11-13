"""Build movietv preference and ranking policies from history counts."""

from typing import Dict, List, Tuple


def core_preferences(agg: Dict) -> List[Tuple[str, str, str]]:
    """Assign frequency-based confidence to film preferences."""
    prefs = []
    n_items = agg.get('n_items', 1)

    for genre, count in agg['genres'].most_common(5):
        freq = count / n_items
        if freq >= 0.35:
            conf = 'high'
        elif freq >= 0.15:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((genre, conf, 'confirmed'))

    for director, count in agg['directors'].most_common(2):
        freq = count / n_items
        conf = 'high' if freq >= 0.15 else 'medium'
        prefs.append((f"{director} (director)", conf, 'confirmed'))

    for mood, count in agg['moods'].most_common(2):
        freq = count / n_items
        if freq >= 0.25:
            conf = 'high'
        elif freq >= 0.12:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((f"{mood} tone", conf, 'confirmed'))

    return prefs

def strategy(agg: Dict) -> Dict:
    """Build film prioritization, ranking, and exploration criteria."""

    must_include = []
    top_genres = [g for g, _ in agg['genres'].most_common(3)]
    if top_genres:
        must_include.append(f"Content in core genres: {', '.join(top_genres)}")
    top_directors = [d for d, cnt in agg['directors'].most_common(2) if cnt >= 2]
    if top_directors:
        must_include.append(f"Films by favorite directors: {', '.join(top_directors)}")

    should_include = []
    secondary_genres = [g for g, _ in agg['genres'].most_common(8)[3:]]
    if secondary_genres:
        should_include.append(f"Related genres: {', '.join(secondary_genres)}")
    top_moods = [m for m, _ in agg['moods'].most_common(2)]
    if top_moods:
        should_include.append(f"Content with {', '.join(top_moods)} tone")

    may_include = []
    long_tail_genres = [g for g, cnt in agg['genres'].most_common(15)[8:] if cnt >= 2]
    if long_tail_genres:
        may_include.append(f"Exploratory genres: {', '.join(long_tail_genres[:4])}")
    may_include.append("Award-winning or critically acclaimed films in adjacent genres")

    _top_moods = [m for m, _ in agg['moods'].most_common(2)]

    return {
        'must_include': must_include,
        'should_include': should_include,
        'may_include': may_include,
        'primary': "Genre and director match to user's viewing history",
        'secondary': f"Viewing mood ({', '.join(_top_moods) if _top_moods else 'balanced'})",
        'tie_breaker': "Highly-rated films in core genres; director filmography",
        'exploration_budget': '15%',
        'exploration_directions': [
            "Adjacent genres with similar tone or style",
            "New directors/films in favorite genre with strong reviews",
        ],
    }
