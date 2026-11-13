"""Deterministic working skills extracted from personal policy text."""

import re
from threading import RLock


_GENERIC_PROFILE_TERMS = {
    'casual dining', 'casual dining experiences', 'casual dining atmosphere',
    'casual dining environments', 'local dining experiences', 'quality dining experiences',
    'high-quality dining experiences', 'dining experiences', 'local dining', 'quality dining',
}


def extract_slim_skill(skill_text: str, max_tokens: int = 50, *, enriched: bool = True) -> str:
    """Extract catalogue preference signals with an approximate token budget."""
    if not skill_text or not skill_text.strip():
        return ''
    enriched_mode = enriched
    try:
        likes = []
        core_pref_match = re.search(
            r'### Core Preferences\s*\n(.*?)(?=\n###|\n## |\Z)', skill_text, re.DOTALL,
        )
        if core_pref_match:
            for line in core_pref_match.group(1).strip().split('\n'):
                line = line.strip()
                if line.startswith('- **'):
                    kw_match = re.match('-\\s*\\*\\*(.+?)\\*\\*', line)
                    if kw_match:
                        keyword = kw_match.group(1).strip()
                        if keyword.lower() not in ('moderate', 'medium', 'high', 'low'):
                            likes.append(keyword)
        if not likes:
            soft_match = re.search('Soft-prefer:\\s*\\n(.*?)(?=\\n## |\\Z)', skill_text, re.DOTALL)
            if soft_match:
                for line in soft_match.group(1).strip().split('\n'):
                    line = line.strip()
                    if line.startswith('- **'):
                        kw_match = re.match('-\\s*\\*\\*(.+?)\\*\\*', line)
                        if kw_match:
                            keyword = kw_match.group(1).strip()
                            if keyword.lower() not in (
                                'exploration level', 'diversity preference', 'novelty tolerance',
                                'moderate', 'medium', 'high', 'low',
                            ):
                                likes.append(keyword)
        if not likes:
            return ''
        if enriched_mode:
            price_keywords = {
                '$', '$$', '$$$', '$$$$', 'price range', 'budget',
                'affordable', 'expensive', 'mid-range',
            }
            ambience_keywords = {
                'ambience', 'atmosphere', 'vibe', 'casual', 'trendy', 'romantic',
                'intimate', 'classy', 'hipster', 'divey', 'touristy', 'upscale',
            }
            location_keywords = {'area', 'city', 'local', 'neighborhood', 'downtown', 'metro'}
            _AUTHOR_KEYWORDS = {'(author)'}
            _DIRECTOR_KEYWORDS = {'(director)'}

            def _is_signal_type(kw, signal_words):
                kw_lower = kw.lower()
                return any((w in kw_lower for w in signal_words))
            price_prefs = [k for k in likes if _is_signal_type(k, price_keywords)]
            ambience_prefs = [k for k in likes if _is_signal_type(k, ambience_keywords)]
            location_prefs = [k for k in likes if _is_signal_type(k, location_keywords)]
            author_prefs = [k for k in likes if _is_signal_type(k, _AUTHOR_KEYWORDS)]
            director_prefs = [k for k in likes if _is_signal_type(k, _DIRECTOR_KEYWORDS)]
            mood_tone_prefs = [k for k in likes if k.endswith(' tone') and k not in director_prefs]
            category_prefs = [
                k for k in likes
                if k not in price_prefs and k not in ambience_prefs
                and k not in location_prefs and k not in author_prefs
                and k not in director_prefs and k not in mood_tone_prefs
                and k.lower() not in _GENERIC_PROFILE_TERMS
            ]
            generic = [k for k in likes if k.lower() in _GENERIC_PROFILE_TERMS]
            if len(category_prefs) < 3:
                should_match = re.search(
                    r'\*\*Should Include\*\*:\s*\n(.*?)(?=\n\*\*|\n###|\n## |\Z)',
                    skill_text, re.DOTALL,
                )
                if should_match:
                    for line in should_match.group(1).strip().split('\n'):
                        line = line.strip()
                        if line.startswith('- '):
                            item = line[2:].strip()
                            if (
                                item and item.lower() not in _GENERIC_PROFILE_TERMS
                                and item not in category_prefs
                                and not _is_signal_type(item, price_keywords)
                                and not _is_signal_type(item, ambience_keywords)
                            ):
                                category_prefs.append(item)
            parts = []
            top_cats = category_prefs[:3]
            if top_cats:
                parts.append(', '.join(top_cats))
            if price_prefs:
                parts.append(price_prefs[0])
            if ambience_prefs:
                parts.append(ambience_prefs[0])
            if author_prefs and (not price_prefs) and (not ambience_prefs):
                short_author = author_prefs[0].replace(' (author)', '').strip()
                if short_author:
                    parts.append(short_author)
            if director_prefs and (not price_prefs) and (not ambience_prefs) and (not author_prefs):
                short_director = director_prefs[0].replace(' (director)', '').strip()
                if short_director:
                    parts.append(short_director)
            if mood_tone_prefs and len(parts) < 3 and (not price_prefs) and (not ambience_prefs):
                parts.append(mood_tone_prefs[0])
            if len(parts) < 2:
                for g in generic:
                    if len(parts) >= 3:
                        break
                    if g not in parts:
                        parts.append(g)
            slim = 'likes: ' + ', '.join(parts)
        else:
            likes = likes[:3]
            slim = 'likes: ' + ', '.join(likes)
        if len(slim) // 4 > max_tokens:
            slim = 'likes: ' + ', '.join(likes[:2])
        return slim
    except Exception:
        return ''


class SlimSkillCache:
    """Keep one working skill per user; content or extraction settings invalidate it."""

    def __init__(self):
        self._entries = {}
        self._lock = RLock()

    def get(self, user_id, skill_text: str, max_tokens: int = 50, *, enriched: bool = True) -> str:
        if not isinstance(skill_text, str):
            raise TypeError("skill_text must be a string")
        if type(max_tokens) is not int:
            raise TypeError("max_tokens must be an integer")
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        if type(enriched) is not bool:
            raise TypeError("enriched must be true or false")
        key = (skill_text, max_tokens, enriched)
        with self._lock:
            cached = self._entries.get(user_id)
            if cached is not None and cached[0] == key:
                return cached[1]
            result = extract_slim_skill(skill_text, max_tokens, enriched=enriched)
            self._entries[user_id] = (key, result)
            return result
