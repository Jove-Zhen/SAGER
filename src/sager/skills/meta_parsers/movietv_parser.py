"""Extract film genres, directors, and viewing moods from catalogue text without LLM calls."""

import ast
import re
from collections import Counter
from typing import Dict, List

from sager.skills.meta_parsers import BaseMetaParser

class MovieTVMetaParser(BaseMetaParser):

    GENRE_KEYWORDS: Dict[str, List[str]] = {
        "action":       ["action film", "action movie", "action-packed",
                          "fight scene", "martial arts", "shoot-out",
                          "chase scene", "stunt performance"],
        "adventure":    ["adventure film", "adventure movie", "treasure hunt",
                          "swashbuckling", "epic journey", "expedition film"],
        "sci-fi":       ["science fiction", "sci-fi", "scifi",
                          "space opera", "spaceship", "robot uprising",
                          "artificial intelligence", "time travel", "cyberpunk",
                          "futuristic world", "alien invasion", "intergalactic"],
        "fantasy":      ["fantasy film", "fantasy movie", "magic", "wizard",
                          "dragon", "mythical creatures", "enchanted",
                          "fairy tale", "elves", "kingdom"],
        "drama":        ["drama", "dramatic", "character-driven",
                          "family drama", "social drama", "period drama",
                          "coming of age", "slice of life", "emotional depth"],
        "comedy":       ["comedy", "comedic film", "funny movie",
                          "humor", "satirical", "parody", "sitcom",
                          "romantic comedy", "rom-com", "stand-up comedy"],
        "horror":       ["horror", "horror film", "horror movie", "slasher",
                          "haunted house", "supernatural horror",
                          "psychological horror", "creature feature",
                          "gore", "cult horror"],
        "thriller":     ["thriller", "suspense", "psychological thriller",
                          "mystery thriller", "crime thriller", "spy thriller",
                          "edge of your seat", "twist ending"],
        "mystery":      ["mystery film", "detective film", "whodunit",
                          "murder mystery", "noir", "private eye",
                          "police procedural"],
        "romance":      ["romance film", "romantic movie", "love story",
                          "love interest", "passionate love",
                          "relationship drama"],
        "documentary":  ["documentary", "documentary film", "docuseries",
                          "nature documentary", "historical documentary",
                          "biographical documentary"],
        "animation":    ["animation", "animated film", "anime", "cartoon",
                          "pixar film", "dreamworks", "studio ghibli",
                          "stop motion"],
        "western":      ["western film", "western movie", "cowboy",
                          "wild west", "gunslinger", "spaghetti western"],
        "war":          ["war film", "war movie", "wartime drama",
                          "wwii film", "world war ii", "vietnam war film",
                          "military drama", "soldiers story", "combat film"],
        "superhero":    ["superhero", "super hero", "marvel cinematic",
                          "avengers", "batman film", "superman film",
                          "spider-man", "x-men", "iron man",
                          "wonder woman", "justice league"],
        "crime":        ["crime drama", "gangster film", "mafia",
                          "heist film", "organized crime", "mob drama",
                          "drug cartel"],
        "biographical": ["biopic", "biographical film",
                          "true account of", "based on true events"],
    }

    _KW_TO_GENRE: Dict[str, str] = {}

    MOOD_KEYWORDS: Dict[str, List[str]] = {
        "gritty":          ["gritty", "disturbing content", "unsettling",
                             "sinister", "brooding", "nihilistic", "bleak story"],
        "uplifting":       ["uplifting", "inspiring", "heartwarming story",
                             "feel-good", "optimistic", "life-affirming", "charming"],
        "suspenseful":     ["suspenseful", "gripping", "keeps you guessing",
                             "edge of your seat", "nail-biting", "tense thriller",
                             "heart-pounding"],
        "funny":           ["hilarious", "laugh-out-loud", "comedic",
                             "witty humor", "amusing", "funny film"],
        "emotional":       ["emotional journey", "moving story", "touching film",
                             "poignant", "tear-jerking", "bittersweet", "heartbreaking"],
        "epic":            ["epic film", "grand scale", "sweeping narrative",
                             "spectacular", "monumental", "iconic film",
                             "blockbuster", "cinematic masterpiece"],
        "thought-provoking": ["thought-provoking", "philosophical",
                               "intellectually challenging", "cerebral",
                               "insightful", "mind-bending"],
        "atmospheric":     ["atmospheric", "visually stunning",
                             "cinematographic", "stylized", "mood-driven",
                             "immersive world"],
    }
    _MOOD_KW_TO_TYPE: Dict[str, str] = {}

    _RE_DIRECTOR_BY = re.compile(
        r'\bdirected\s+by\s+([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+){0,2})(?=[^a-zA-Z]|$)',
        re.IGNORECASE
    )
    _RE_DIRECTOR_FROM = re.compile(
        r'\bfrom\s+(?:the\s+)?director\s+([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+){0,2})(?=[^a-zA-Z]|$)',
        re.IGNORECASE
    )
    _RE_DIRECTOR_POSSESSIVE = re.compile(
        r'([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+){1,2})\'s\s+(?:acclaimed|award-winning|latest|directorial)',
        re.IGNORECASE
    )

    _NOISE_PREFIXES = (
        "vhs", "dvd", "blu-ray", "blu ray", "used:", "used -",
        "condition:", "brand:", "system =", "video types =",
        "ships with", "has \"", "written on label",
        "shelf wear", "case has", "box has",
    )

    _DIRECTOR_STOPWORDS = {
        "new", "york", "times", "this", "film", "movie", "story",
        "the", "a", "an", "in", "on", "of", "for", "is", "it",
        "he", "she", "they", "director", "producer", "writer",
        "edition", "review", "series", "sequel", "oscar", "academy",

        "starring", "featuring", "produced", "narrated", "presented",
        "distributed", "released", "executive",
    }

    def __init__(self):
        if not MovieTVMetaParser._KW_TO_GENRE:
            for genre, kws in self.GENRE_KEYWORDS.items():
                for kw in kws:
                    MovieTVMetaParser._KW_TO_GENRE[kw.lower()] = genre
        if not MovieTVMetaParser._MOOD_KW_TO_TYPE:
            for mood, kws in self.MOOD_KEYWORDS.items():
                for kw in kws:
                    MovieTVMetaParser._MOOD_KW_TO_TYPE[kw.lower()] = mood

    def parse(self, item_id: int, metadata: dict) -> dict:
        """Return genres, directors, and viewing moods from catalogue text."""
        title = (metadata.get('title') or '').strip()
        raw_desc = metadata.get('description') or ''

        desc = self._parse_description(raw_desc)
        clean_desc = self._filter_noise_segments(desc)

        combined = (title + ' ' + clean_desc).lower()

        return {
            'genres':        self._extract_genres(combined),
            'directors':     self._extract_directors(title, clean_desc),
            'viewing_moods': self._extract_moods(combined),
        }

    @staticmethod
    def _parse_description(raw: str) -> str:
        """Normalize plain or list-encoded descriptions and strip HTML."""
        raw = (raw or '').strip()
        if raw.startswith('['):
            try:
                parts = ast.literal_eval(raw)
                if isinstance(parts, list):
                    segments = [str(p).strip() for p in parts if str(p).strip()]
                    raw = ' '.join(segments)
            except Exception:
                raw = raw.strip("[]").replace("', '", " ").replace('", "', " ")
        raw = re.sub(r'<[^>]+>', ' ', raw)
        return raw

    def _filter_noise_segments(self, desc: str) -> str:
        """Remove sentences describing physical media packaging and condition."""

        sentences = re.split(r'(?<=[.!?])\s+', desc)
        clean_parts = []
        for sent in sentences:
            sent_lower = sent.lower().strip()
            if any(sent_lower.startswith(prefix) for prefix in self._NOISE_PREFIXES):
                continue

            if '* ' in sent and sent.count('*') >= 3:
                continue
            if re.match(r'^[A-Z]+\s*=', sent):
                continue
            clean_parts.append(sent)
        return ' '.join(clean_parts) if clean_parts else desc

    def _extract_genres(self, combined_lower: str) -> List[str]:
        """Match genre labels in lowercase catalogue text."""
        matched: Counter = Counter()
        for kw, genre in self._KW_TO_GENRE.items():
            if kw in combined_lower:
                matched[genre] += 1
        return [g for g, _ in matched.most_common()]

    def _extract_directors(self, title: str, desc: str) -> List[str]:
        """Extract at most two directors from catalogue text."""
        candidates: List[str] = []
        text = title + ' ' + desc

        for pattern in (self._RE_DIRECTOR_BY, self._RE_DIRECTOR_FROM,
                        self._RE_DIRECTOR_POSSESSIVE):
            for m in pattern.finditer(text):
                name = m.group(1).strip().rstrip('.,;:')
                name_words = name.lower().split()
                if (len(name_words) >= 2
                        and all(w not in self._DIRECTOR_STOPWORDS for w in name_words)
                        and len(name) <= 40):
                    canonical = ' '.join(w.capitalize() for w in name_words)
                    if canonical not in candidates:
                        candidates.append(canonical)
                    if len(candidates) >= 2:
                        break
            if len(candidates) >= 2:
                break

        return candidates[:2]

    def _extract_moods(self, combined_lower: str) -> List[str]:
        """Return at most two matching viewing moods."""
        matched: Counter = Counter()
        for kw, mood in self._MOOD_KW_TO_TYPE.items():
            if kw in combined_lower:
                matched[mood] += 1
        return [m for m, _ in matched.most_common(2)]
