"""Build books preference and ranking policies from history counts."""

from typing import Dict, List, Tuple


def core_preferences(agg: Dict) -> List[Tuple[str, str, str]]:
    """Assign frequency-based confidence to book preferences."""
    prefs = []
    n_items = agg.get('n_items', 1)

    for genre, count in agg['genres'].most_common(5):
        freq = count / n_items
        if freq >= 0.3:
            conf = 'high'
        elif freq >= 0.15:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((genre, conf, 'confirmed'))

    for author, count in agg['authors'].most_common(2):
        freq = count / n_items
        conf = 'high' if freq >= 0.15 else 'medium'
        prefs.append((f"{author} (author)", conf, 'confirmed'))

    for mood, count in agg['moods'].most_common(2):
        freq = count / n_items
        if freq >= 0.2:
            conf = 'high'
        elif freq >= 0.1:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((f"{mood} reads", conf, 'confirmed'))

    return prefs

def strategy(agg: Dict) -> Dict:
    """Build book prioritization, ranking, and exploration criteria."""

    must_include = []
    top_genres = [g for g, _ in agg['genres'].most_common(3)]
    if top_genres:
        must_include.append(f"Books in core genres: {', '.join(top_genres)}")
    top_authors = [a for a, cnt in agg['authors'].most_common(2) if cnt >= 2]
    if top_authors:
        must_include.append(f"Works by favorite authors: {', '.join(top_authors)}")

    should_include = []
    secondary_genres = [g for g, _ in agg['genres'].most_common(8)[3:]]
    if secondary_genres:
        should_include.append(f"Related genres: {', '.join(secondary_genres)}")
    top_moods = [m for m, _ in agg['moods'].most_common(2)]
    if top_moods:
        should_include.append(f"Books with {', '.join(top_moods)} tone")

    may_include = []
    long_tail_genres = [g for g, cnt in agg['genres'].most_common(15)[8:] if cnt >= 2]
    if long_tail_genres:
        may_include.append(f"Exploratory genres: {', '.join(long_tail_genres[:4])}")
    may_include.append("Award-winning or critically acclaimed books in adjacent genres")

    _top_moods = [m for m, _ in agg['moods'].most_common(2)]

    return {
        'must_include': must_include,
        'should_include': should_include,
        'may_include': may_include,
        'primary': "Genre and author match to user's reading history",
        'secondary': f"Reading tone ({', '.join(_top_moods) if _top_moods else 'balanced'})",
        'tie_breaker': "New releases or highly-rated books in core genres",
        'exploration_budget': '15%',
        'exploration_directions': [
            "Adjacent genres with similar tone or themes",
            "New authors in favorite genre with strong reviews",
        ],
    }
