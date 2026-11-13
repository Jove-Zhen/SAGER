"""Pure prompt rendering and response schemas."""

import json
import re
from typing import Dict, List

from sager.skills.templates import render_template


def format_item_summary(item: Dict) -> str:
    """Extract key signals from Yelp item metadata for CoT analysis."""
    title = item.get('title', 'N/A')
    categories = item.get('categories', [])
    desc = item.get('description', '') or ''
    parts = [title]
    if categories:
        cats = categories if isinstance(categories, str) else ', '.join((str(c) for c in categories))
        parts.append(f'Categories: {cats}')
    elif 'categories:' in desc.lower():
        import re
        cat_match = re.search('categories:\\s*([^|]+)', desc, re.IGNORECASE)
        if cat_match:
            parts.append(f'Categories: {cat_match.group(1).strip()}')
    import re
    stars_match = re.search('stars:\\s*([\\d.]+)', desc)
    if stars_match:
        parts.append(f'Stars: {stars_match.group(1)}')
    price_match = re.search('RestaurantsPriceRange2[\'\\"]:\\s*[\'\\"]?(\\d)', desc)
    if price_match:
        price_level = int(price_match.group(1))
        price_str = {1: '$', 2: '$$', 3: '$$$', 4: '$$$$'}.get(price_level, f'${price_level}')
        parts.append(f'Price: {price_str}')
    ambience_match = re.search('Ambience[\'\\"]:\\s*\\"*({[^}]+})', desc)
    if ambience_match:
        try:
            amb_str = ambience_match.group(1).replace("'", '"').replace('True', 'true').replace(
                'False',
                'false',
            )
            amb_dict = json.loads(amb_str)
            active = [k for (k, v) in amb_dict.items() if v]
            if active:
                parts.append(f"Ambience: {', '.join(active)}")
        except:
            pass
    meal_match = re.search('GoodForMeal[\'\\"]:\\s*\\"*({[^}]+})', desc)
    if meal_match:
        try:
            meal_str = meal_match.group(1).replace("'", '"').replace('True', 'true').replace('False', 'false')
            meal_dict = json.loads(meal_str)
            active = [k for (k, v) in meal_dict.items() if v]
            if active:
                parts.append(f"Good for: {', '.join(active)}")
        except:
            pass
    return ' | '.join(parts)


def memory_profile_request(user_memory: str) -> tuple[List[Dict[str, str]], Dict]:
    prompt = (
        "Based on this user's memory, extract their core preferences in exactly this format.\n"
        "Be very concise (max 5 words per item). Only include patterns clearly supported by the memory.\n\n"
        f"User Memory:\n{user_memory[:500]}\n\n"
        'Extract:\n'
        '1. "likes": Top 2-3 preference themes (e.g., "Mexican food", "casual dining")\n'
        '2. "dislikes": 0-1 things they clearly avoid (leave empty if unsure)\n'
        '3. "style": One phrase describing their taste (e.g., "adventurous foodie", "budget-friendly casual")'
    )
    schema = {
        'likes': {
            'type': 'array', 'items': {'type': 'string'},
            'description': '2-3 preference themes, max 5 words each',
        },
        'dislikes': {
            'type': 'array', 'items': {'type': 'string'},
            'description': '0-1 avoidance patterns',
        },
        'style': {'type': 'string', 'description': 'One phrase, max 5 words'},
    }
    return [{'role': 'user', 'content': prompt}], schema


def skill_hints(strategy_content: str, max_bullets: int = 5) -> str:
    if not strategy_content:
        return ''
    core_match = re.search(
        r'Core-Portrait:(.+?)(?=Soft-prefer:|Must-have:|Must-avoid:|##|\Z)',
        strategy_content, re.DOTALL | re.IGNORECASE,
    )
    if not core_match:
        core_match = re.search(
            r'Core[- ]?Portrait[:\s]*\n(.+?)(?=\n[A-Z]|\n##|\Z)',
            strategy_content, re.DOTALL | re.IGNORECASE,
        )
    if not core_match:
        return ''
    raw = core_match.group(1).strip()
    bullets = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        line = re.sub(r'\(confidence:[^)]*\)', '', line, flags=re.IGNORECASE)
        line = re.sub(r'\(source:[^)]*\)', '', line, flags=re.IGNORECASE)
        line = re.sub('[*_`]+', '', line).strip()
        if line.startswith(('-', '*')):
            line = line.lstrip('-*').strip()
        if line and len(line) > 5:
            bullets.append(line)
    if not bullets:
        return ''
    bullets = bullets[:max_bullets]
    lines = [
        '**Long-term Preference Hints** '
        '(from user history; these are hints, prioritize actual memory signals):'
    ]
    for b in bullets:
        lines.append(f'  - {b}')
    return '\n'.join(lines)


def retrieval_prompt(
    template_text: str,
    user_id: int,
    user_mem_bullets: str,
    neighbor_table_json: str,
    candidates_json: str = '',
    n_facets: int = 7,
    instruction: str = None,
) -> List[Dict[str, str]]:
    variables = {
        'user_id': str(user_id),
        'user_mem_bullets': user_mem_bullets if user_mem_bullets else '(No personal memory recorded yet for this user)',
        'neighbor_table_json': neighbor_table_json,
        'candidates_json': candidates_json,
        'n_facets': str(n_facets),
        'instruction': instruction or '',
    }
    rendered = render_template(template_text, variables)
    messages = [{'role': 'user', 'content': rendered}]
    return messages


def retrieval_schema() -> Dict:
    return {
        'facets': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'facet': {'type': 'string'},
                    'confidence': {'type': 'number'},
                    'supporting_neighbors': {'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['facet', 'confidence', 'supporting_neighbors'],
                'additionalProperties': False,
            },
        },
        'support_edges': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'from': {'type': 'string'},
                    'to': {'type': 'string'},
                    'w': {'type': 'number'},
                },
                'required': ['from', 'to', 'w'],
                'additionalProperties': False,
            },
        },
    }


def feedback_context(
    recent_facets: List[Dict],
    user_mem_keys: List[str],
    item_mem_keys: Dict[int, List[str]],
    neighbor_ids: List[str],
    neighbor_details: List[Dict] = None,
    fanout_cap: int = 6,
) -> Dict:
    current_user_memory = user_mem_keys[0] if user_mem_keys else '(No memory recorded yet)'
    current_item_memory = '(No memory recorded yet)'
    if item_mem_keys:
        for (item_id, mem_list) in item_mem_keys.items():
            if mem_list:
                current_item_memory = mem_list[0]
                break
    facets_lines = []
    if recent_facets:
        for (i, f) in enumerate(recent_facets[:5], 1):
            facet_text = f.get('facet', f.get('text', 'N/A'))
            conf = f.get('confidence', 1.0)
            facets_lines.append(f'  {i}. {facet_text} (confidence: {conf:.2f})')
    else:
        facets_lines.append('  (No preference patterns extracted)')
    facets_text = '\n'.join(facets_lines)
    neighbor_lines = []
    if neighbor_ids and len(neighbor_ids) > 0:
        n_neighbors = min(len(neighbor_ids), fanout_cap)
        neighbor_lines.append(f'The following {n_neighbors} neighbors are available:')
        for (i, nb_id) in enumerate(neighbor_ids[:fanout_cap], 1):
            nb_detail = None
            if neighbor_details:
                nb_detail = next((d for d in neighbor_details if d.get('id_str') == nb_id), None)
            if nb_detail:
                score = nb_detail.get('score', 0.0)
                memory_preview = nb_detail.get('memory', 'N/A')
                if memory_preview and len(memory_preview) > 150:
                    memory_preview = memory_preview[:150] + '...'
                neighbor_lines.append(f'  {i}. {nb_id} (strength: {score:.3f})')
                neighbor_lines.append(f"     Current memory: {memory_preview or '(empty)'}")
            else:
                neighbor_lines.append(f'  {i}. {nb_id}')
    else:
        neighbor_lines.append('  (No neighbors available)')
    neighbor_details_text = '\n'.join(neighbor_lines)
    return {
        'current_user_memory': current_user_memory,
        'current_item_memory': current_item_memory,
        'facets_text': facets_text,
        'neighbor_details_text': neighbor_details_text,
    }


def feedback_prompt(
    template_text: str,
    user_id: int,
    feedback: Dict,
    context: Dict,
    clicked_item_info: str = None,
) -> List[Dict[str, str]]:
    current_user_memory = context['current_user_memory']
    current_item_memory = context['current_item_memory']
    facets_text = context['facets_text']
    neighbor_details_text = context['neighbor_details_text']
    variables = {
        'user_id': str(user_id),
        'item_id': str(feedback.get('item_id', 'unknown')),
        'clicked_item_info': clicked_item_info or 'Unknown Item',
        'facets_text': facets_text,
        'current_user_memory': current_user_memory,
        'current_item_memory': current_item_memory,
        'neighbor_details_text': neighbor_details_text,
    }
    rendered = render_template(template_text, variables)
    messages = [{'role': 'user', 'content': rendered}]
    return messages


def feedback_schema() -> Dict:
    return {
        'user_memory': {'type': 'string', 'description': 'Updated user memory'},
        'item_memory': {'type': 'string', 'description': 'Updated item memory'},
        'neighbor_updates': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'neighbor_id': {'type': 'string'},
                    'memory_update': {'type': 'string'},
                    'rationale': {'type': 'string'},
                },
                'required': ['neighbor_id', 'memory_update', 'rationale'],
                'additionalProperties': False,
            },
        },
    }


def contrast_context(
    positive_item: Dict,
    negative_items: List[Dict],
    user_history: List[int],
    item_memories: Dict[int, str] = None,
) -> Dict:
    item_memories = item_memories or {}
    n_interactions = len(user_history)
    negative_items_text = []
    for (i, item) in enumerate(negative_items, 1):
        summary = format_item_summary(item)
        neg_text = f"{i}. Item {item.get('item_id')}: {summary}"
        negative_items_text.append(neg_text)
    negative_items_str = '\n'.join(negative_items_text) if negative_items_text else '(No negatives)'
    pos_summary = format_item_summary(positive_item)
    return {
        'n_interactions': n_interactions,
        'negative_items_str': negative_items_str,
        'pos_summary': pos_summary,
    }


def contrast_prompt(
    template_text: str,
    user_id: int,
    positive_item: Dict,
    user_memory: str,
    current_user_strategy: str,
    context: Dict,
) -> str:
    n_interactions = context['n_interactions']
    negative_items_str = context['negative_items_str']
    pos_summary = context['pos_summary']
    variables = {
        'user_id': str(user_id),
        'n_interactions': str(n_interactions),
        'positive_item': str(positive_item.get('item_id')),
        'positive_description': pos_summary,
        'negative_items': negative_items_str,
        'user_memory': user_memory or '(No memory recorded yet)',
        'current_user_strategy': current_user_strategy or '(No existing skill)',
    }
    rendered = render_template(template_text, variables)
    return rendered


def with_soul_preamble(rendered: str, soul_preamble: str) -> List[Dict[str, str]]:
    full_prompt = f'{soul_preamble}\n\n{rendered}'
    return [{'role': 'user', 'content': full_prompt}]


def preference_delta_schema() -> Dict:
    return {
        'analysis': {'type': 'string'},
        'incremental_update': {
            'type': 'object',
            'properties': {
                'new_preferences': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'attribute': {'type': 'string'},
                            'reason': {'type': 'string'},
                        },
                        'required': ['attribute', 'reason'],
                        'additionalProperties': False,
                    },
                },
                'reinforced': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'attribute': {'type': 'string'},
                            'evidence': {'type': 'string'},
                        },
                        'required': ['attribute', 'evidence'],
                        'additionalProperties': False,
                    },
                },
                'weakened': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'attribute': {'type': 'string'},
                            'reason': {'type': 'string'},
                        },
                        'required': ['attribute', 'reason'],
                        'additionalProperties': False,
                    },
                },
            },
            'required': ['new_preferences', 'reinforced', 'weakened'],
            'additionalProperties': False,
        },
    }

