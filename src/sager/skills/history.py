"""Catalogue signals and statistics from observed training histories."""

import json
import re
from collections import Counter
from typing import Dict


class TrainingHistorySignals:
    def __init__(self, dataset, item_meta_parser=None):
        """Use the metadata domain unless a parser is supplied explicitly."""
        self.dataset = dataset
        if item_meta_parser is None:
            from sager.skills.meta_parsers import get_meta_parser
            dataset_name = getattr(dataset, "dataset_name", "") or getattr(dataset, "name", "")
            item_meta_parser = get_meta_parser(dataset_name)
        self.parser = item_meta_parser

        self._re_categories = re.compile(r'categories:\s*([^|]+)', re.IGNORECASE)
        self._re_stars = re.compile(r'stars:\s*([\d.]+)')
        self._re_price = re.compile(r"RestaurantsPriceRange2['\"]:\s*['\"]?(\d)")
        self._re_ambience = re.compile(r"Ambience['\"]:\s*\"*({[^}]+})")
        self._re_city = re.compile(r'city:\s*([^|]+)', re.IGNORECASE)
        self._re_meal = re.compile(r"GoodForMeal['\"]:\s*\"*({[^}]+})")

    def item_signals(self, item_id: int) -> Dict:
        """Extract catalogue signals through the selected domain parser or Yelp patterns."""
        meta = self.dataset.item_metadata.get(item_id, {})

        if self.parser is not None:
            return self.parser.parse(item_id, meta)

        desc = meta.get('description', '') or ''
        signals = {}

        cat_match = self._re_categories.search(desc)
        if cat_match:
            raw = cat_match.group(1).strip()

            raw = raw.strip('[]')
            cats = [c.strip().strip("'\"") for c in raw.split(',') if c.strip()]
            signals['categories'] = cats

        stars_match = self._re_stars.search(desc)
        if stars_match:
            try:
                signals['stars'] = float(stars_match.group(1))
            except ValueError:
                pass

        price_match = self._re_price.search(desc)
        if price_match:
            try:
                signals['price'] = int(price_match.group(1))
            except ValueError:
                pass

        amb_match = self._re_ambience.search(desc)
        if amb_match:
            try:
                amb_str = amb_match.group(1).replace("'", '"').replace('True', 'true').replace(
                    'False',
                    'false',
                )
                amb_dict = json.loads(amb_str)
                active = [k for k, v in amb_dict.items() if v]
                if active:
                    signals['ambience'] = active
            except (json.JSONDecodeError, Exception):
                pass

        city_match = self._re_city.search(desc)
        if city_match:
            city = city_match.group(1).strip()
            if city and city.lower() != 'nan':
                signals['city'] = city

        meal_match = self._re_meal.search(desc)
        if meal_match:
            try:
                meal_str = meal_match.group(1).replace("'", '"').replace('True', 'true').replace(
                    'False',
                    'false',
                )
                meal_dict = json.loads(meal_str)
                active = [k for k, v in meal_dict.items() if v]
                if active:
                    signals['meal'] = active
            except (json.JSONDecodeError, Exception):
                pass

        return signals

    def for_user(self, user_id: int) -> Dict:
        """Aggregate domain-specific signals from training interactions only."""
        if self.parser is not None:
            parser_name = type(self.parser).__name__
            if 'MovieTV' in parser_name:
                return self._movietv(user_id)
            return self._books(user_id)

        train_items = self.dataset.get_user_train_items(user_id)
        if not train_items:
            return {}

        cat_counter = Counter()
        price_list = []
        stars_list = []
        ambience_counter = Counter()
        city_counter = Counter()
        meal_counter = Counter()
        n_items = len(train_items)

        for item_id in train_items:
            signals = self.item_signals(item_id)

            for cat in signals.get('categories', []):
                cat_counter[cat] += 1

            if 'price' in signals:
                price_list.append(signals['price'])

            if 'stars' in signals:
                stars_list.append(signals['stars'])

            for amb in signals.get('ambience', []):
                ambience_counter[amb] += 1

            if 'city' in signals:
                city_counter[signals['city']] += 1

            for meal in signals.get('meal', []):
                meal_counter[meal] += 1

        return {
            'n_items': n_items,
            'categories': cat_counter,
            'prices': price_list,
            'stars': stars_list,
            'ambience': ambience_counter,
            'cities': city_counter,
            'meals': meal_counter,
        }

    def _books(self, user_id: int) -> Dict:
        """Count genres, authors, and reading moods in training history."""
        train_items = self.dataset.get_user_train_items(user_id)
        if not train_items:
            return {}

        genre_counter = Counter()
        author_counter = Counter()
        mood_counter = Counter()
        n_items = len(train_items)

        for item_id in train_items:
            signals = self.item_signals(item_id)

            for genre in signals.get('genres', []):
                genre_counter[genre] += 1

            for author in signals.get('authors', []):
                author_counter[author] += 1

            for mood in signals.get('reading_moods', []):
                mood_counter[mood] += 1

        return {
            '_domain': 'books',
            'n_items': n_items,
            'genres': genre_counter,
            'authors': author_counter,
            'moods': mood_counter,
        }

    def _movietv(self, user_id: int) -> Dict:
        """Count genres, directors, and viewing moods in training history."""
        train_items = self.dataset.get_user_train_items(user_id)
        if not train_items:
            return {}

        genre_counter = Counter()
        director_counter = Counter()
        mood_counter = Counter()
        n_items = len(train_items)

        for item_id in train_items:
            signals = self.item_signals(item_id)

            for genre in signals.get('genres', []):
                genre_counter[genre] += 1

            for director in signals.get('directors', []):
                director_counter[director] += 1

            for mood in signals.get('viewing_moods', []):
                mood_counter[mood] += 1

        return {
            '_domain': 'movietv',
            'n_items': n_items,
            'genres': genre_counter,
            'directors': director_counter,
            'moods': mood_counter,
        }
