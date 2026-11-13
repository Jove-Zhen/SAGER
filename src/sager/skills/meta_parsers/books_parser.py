"""Extract book genres, authors, and reading moods from catalogue text without LLM calls."""

import ast
import re
from collections import Counter
from typing import Dict, List

from sager.skills.meta_parsers import BaseMetaParser

class BooksMetaParser(BaseMetaParser):

    GENRE_KEYWORDS: Dict[str, List[str]] = {
        "fantasy":          ["fantasy", "magic", "dragon", "wizard", "sorcerer",
                              "enchant", "fairy tale", "faerie", "fae", "elves",
                              "dwarf", "mythical", "magical realm", "magic system"],
        "science fiction":  ["science fiction", "sci-fi", "scifi", "dystopian",
                              "dystopia", "space opera", "spaceship", "robot",
                              "artificial intelligence", "time travel", "cyberpunk",
                              "futuristic", "alien civilization", "intergalactic"],
        "mystery":          ["mystery", "detective", "whodunit", "crime fiction",
                              "sleuth", "murder mystery", "cozy mystery",
                              "forensic", "private investigator", "noir",
                              "murder investigation"],
        "thriller":         ["thriller", "psychological thriller",
                              "legal thriller", "political thriller", "spy thriller",
                              "action thriller", "techno-thriller", "suspense thriller"],
        "romance":          ["romance", "romantic novel", "love story", "love interest",
                              "happily ever after", "contemporary romance",
                              "historical romance", "paranormal romance"],
        "historical fiction": ["historical fiction", "historical novel",
                                "medieval", "ancient rome", "ancient egypt",
                                "victorian era", "world war ii", "civil war era",
                                "renaissance", "regency era"],
        "horror":           ["horror", "supernatural horror", "ghost story",
                              "haunted house", "gothic horror",
                              "psychological horror", "dark fiction", "terror"],
        "literary fiction": ["literary fiction", "literary novel",
                              "character study", "family saga", "beautifully written",
                              "lyrical prose", "literary masterpiece"],
        "biography":        ["biography", "memoir", "autobiography",
                              "nonfiction", "non-fiction", "true account",
                              "real-life story"],
        "self-help":        ["self-help", "self help", "personal development",
                              "productivity", "mindfulness", "leadership",
                              "business success", "how to succeed"],
        "cookbook":         ["cookbook", "cooking", "recipes", "culinary",
                              "chef", "baking", "gastronomy", "gourmet"],
        "young adult":      ["young adult", "ya fiction", "young adult fiction",
                              "teen fiction", "coming-of-age story", "young readers"],
        "children":         ["children's book", "picture book", "middle grade",
                              "bedtime story", "children's fiction"],
        "adventure":        ["adventure novel", "action adventure", "survival story",
                              "wilderness adventure", "explorer story"],
        "graphic novel":    ["graphic novel", "manga", "comic book", "illustrated novel"],
    }

    _KW_TO_GENRE: Dict[str, str] = {}

    MOOD_KEYWORDS: Dict[str, List[str]] = {
        "dark":          ["haunting", "disturbing", "chilling", "sinister",
                           "ominous", "grim tale", "bleak story"],
        "uplifting":     ["uplifting", "inspiring", "heartwarming", "feel-good",
                           "optimistic", "hopeful", "charming story"],
        "emotional":     ["emotional", "moving story", "touching", "poignant",
                           "tear-jerking", "bittersweet"],
        "witty":         ["witty", "humorous", "comedic", "satirical",
                           "ironic", "laugh-out-loud", "clever humor"],
        "suspenseful":   ["suspenseful", "gripping", "page-turner",
                           "edge of your seat", "keeps you guessing"],
        "atmospheric":   ["atmospheric", "immersive", "evocative",
                           "richly detailed world", "vivid prose"],
        "thought-provoking": ["thought-provoking", "philosophical",
                               "insightful", "intellectual depth"],
    }
    _MOOD_KW_TO_TYPE: Dict[str, str] = {}

    _RE_AUTHOR_WRITTEN = re.compile(
        r'\bwritten\s+by\s+([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+){0,2})(?=[^a-zA-Z]|$)',
        re.IGNORECASE
    )
    _RE_AUTHOR_BY = re.compile(
        r'\bby\s+([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+){0,2})(?=[^a-zA-Z]|$)',
        re.IGNORECASE
    )

    _AUTHOR_STOPWORDS = {
        "new", "york", "times", "this", "book", "novel", "story", "books",
        "the", "a", "an", "in", "on", "of", "for", "is", "it",
        "he", "she", "they", "author", "reader", "publisher",
        "edition", "review", "series", "sequel",
        "award", "bestseller", "bestselling",

        "published", "illustrated", "edited", "foreword", "introduction",
        "translated", "narrated", "contributed",
    }

    def __init__(self):
        if not BooksMetaParser._KW_TO_GENRE:
            for genre, kws in self.GENRE_KEYWORDS.items():
                for kw in kws:
                    BooksMetaParser._KW_TO_GENRE[kw.lower()] = genre
        if not BooksMetaParser._MOOD_KW_TO_TYPE:
            for mood, kws in self.MOOD_KEYWORDS.items():
                for kw in kws:
                    BooksMetaParser._MOOD_KW_TO_TYPE[kw.lower()] = mood

    def parse(self, item_id: int, metadata: dict) -> dict:
        """Return genres, authors, and reading moods from catalogue text."""
        title = (metadata.get('title') or '').strip()
        raw_desc = metadata.get('description') or ''

        desc = self._parse_description(raw_desc)

        combined = (title + ' ' + desc).lower()
        first_para = self._get_first_paragraph(desc)

        return {
            'genres':        self._extract_genres(combined),
            'authors':       self._extract_authors(title, first_para),
            'reading_moods': self._extract_moods(combined),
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

    @staticmethod
    def _get_first_paragraph(desc: str) -> str:
        """Read up to 400 characters of the first catalogue paragraph."""

        paragraphs = re.split(r'\n{2,}|\.\s{2,}', desc)
        first = paragraphs[0].strip() if paragraphs else desc
        return first[:400]

    def _extract_genres(self, combined_lower: str) -> List[str]:
        """Match genre labels in lowercase catalogue text."""
        matched: Counter = Counter()
        for kw, genre in self._KW_TO_GENRE.items():
            if kw in combined_lower:
                matched[genre] += 1
        return [g for g, _ in matched.most_common()]

    def _extract_authors(self, title: str, first_para: str) -> List[str]:
        """Extract at most two authors from the title and first paragraph."""
        candidates: List[str] = []
        text = title + ' ' + first_para

        for pattern in (self._RE_AUTHOR_WRITTEN, self._RE_AUTHOR_BY):
            for m in pattern.finditer(text):
                name = m.group(1).strip().rstrip('.,;:')
                name_words = name.lower().split()
                if (len(name_words) >= 2
                        and all(w not in self._AUTHOR_STOPWORDS for w in name_words)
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
        """Return at most two matching reading moods."""
        matched: Counter = Counter()
        for kw, mood in self._MOOD_KW_TO_TYPE.items():
            if kw in combined_lower:
                matched[mood] += 1
        return [m for m, _ in matched.most_common(2)]
