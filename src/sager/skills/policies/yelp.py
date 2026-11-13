"""Build yelp preference and ranking policies from history counts."""

from collections import Counter
from typing import Dict, List, Tuple


def core_preferences(agg: Dict) -> List[Tuple[str, str, str]]:
    """Assign frequency-based confidence to Yelp metadata preferences."""
    prefs = []
    n_items = agg.get('n_items', 1)

    for cat, count in agg['categories'].most_common(5):
        freq = count / n_items
        if freq >= 0.3:
            conf = 'high'
        elif freq >= 0.15:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((cat, conf, 'confirmed'))

    prices = agg.get('prices', [])
    if prices:
        from statistics import median, mode
        try:
            price_mode = mode(prices)
        except Exception:
            price_mode = round(median(prices))
        price_str = {1: '$', 2: '$$', 3: '$$$', 4: '$$$$'}.get(price_mode, f'${price_mode}')

        price_counter = Counter(prices)
        top_price_freq = price_counter.most_common(1)[0][1] / len(prices)
        conf = 'high' if top_price_freq >= 0.5 else 'medium'
        prefs.append((f"{price_str} price range", conf, 'confirmed'))

    for amb, count in agg['ambience'].most_common(3):
        freq = count / n_items
        if freq >= 0.2:
            conf = 'high'
        elif freq >= 0.1:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((f"{amb} ambience", conf, 'confirmed'))

    cities = agg.get('cities', Counter())
    if cities:
        top_city, top_count = cities.most_common(1)[0]
        city_freq = top_count / n_items
        if city_freq >= 0.5:
            conf = 'high'
        elif city_freq >= 0.3:
            conf = 'medium'
        else:
            conf = 'low'
        prefs.append((f"{top_city} area", conf, 'confirmed'))

    stars = agg.get('stars', [])
    if stars:
        avg_stars = sum(stars) / len(stars)
        if avg_stars >= 4.0:
            prefs.append(("high-rated venues (4+ stars)", 'medium', 'confirmed'))
        elif avg_stars >= 3.5:
            prefs.append(("mid-to-high rated venues (3.5-4.5 stars)", 'medium', 'confirmed'))

    return prefs

def strategy(agg: Dict) -> Dict:
    """Build Yelp prioritization, ranking, and exploration criteria."""
    n_items = agg.get('n_items', 1)

    must_include = []
    top_cats = [cat for cat, _ in agg['categories'].most_common(3)]
    if top_cats:
        must_include.append(f"Venues matching core categories: {', '.join(top_cats)}")
    prices = agg.get('prices', [])
    if prices:
        from statistics import median
        med = round(median(prices))
        price_str = {1: '$', 2: '$$', 3: '$$$', 4: '$$$$'}.get(med, f'${med}')
        must_include.append(f"Price range around {price_str}")
    cities = agg.get('cities', Counter())
    if cities:
        top_city = cities.most_common(1)[0][0]
        must_include.append(f"Locations in or near {top_city}")

    should_include = []
    secondary_cats = [cat for cat, _ in agg['categories'].most_common(8)[3:]]
    if secondary_cats:
        should_include.append(f"Related categories: {', '.join(secondary_cats)}")
    top_ambience = [amb for amb, _ in agg['ambience'].most_common(3)]
    if top_ambience:
        should_include.append(f"Venues with {', '.join(top_ambience)} atmosphere")
    top_meals = [m for m, _ in agg['meals'].most_common(3)]
    if top_meals:
        should_include.append(f"Good for: {', '.join(top_meals)}")

    may_include = []
    long_tail_cats = [cat for cat, count in agg['categories'].most_common(15)[8:]
                      if count >= 2]
    if long_tail_cats:
        may_include.append(f"Exploratory categories: {', '.join(long_tail_cats[:5])}")
    may_include.append("Venues with higher-than-average ratings in new categories")

    stars = agg.get('stars', [])
    avg_stars = sum(stars) / len(stars) if stars else 3.5

    return {
        'must_include': must_include,
        'should_include': should_include,
        'may_include': may_include,
        'primary': f"Match to user's top categories and price preference",
        'secondary': f"Ambience fit and rating quality (avg preference: {avg_stars:.1f} stars)",
        'tie_breaker': "Location proximity and novelty within preferred categories",
        'exploration_budget': '15%',
        'exploration_directions': [
            "Adjacent categories related to top preferences",
            "Higher-rated venues in secondary categories",
        ],
    }
