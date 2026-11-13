"""Synthetic checks for chronology, immutable ID meaning, and input boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd
from sager.data import ProcessedDataset, create_dataset
from sager.data.preprocess import convert_frames, main as preprocess_main
from sager.skills.bootstrap import HistorySkillInitializer
from sager.skills.meta_parsers.books_parser import BooksMetaParser
from sager.skills.meta_parsers.goodreads_parser import GoodReadsMetaParser
from sager.skills.meta_parsers.movietv_parser import MovieTVMetaParser

def write_processed(directory, rows=None):
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / 'instructrec-yelp'
    if rows is None:
        rows = [
            (4, 5, 50),
            (1, 1, 20),
            (4, 0, 10),
            (1, 3, 40),
            (4, 2, 30),
            (1, 0, 10),
            (9, 4, 10),
            (1, 2, 30),
        ]
    pd.DataFrame(rows, columns=['user_id', 'item_id', 'timestamp']).to_csv(
        prefix.with_suffix('.inter'),
        sep='\t',
        index=False,
    )
    n_items = max((row[1] for row in rows)) + 1
    pd.DataFrame({'item_id': range(n_items), 'title': [f'Item {i}' for i in range(n_items)], 'description': [f'Category {i}' for i in range(n_items)]}).to_csv(
        prefix.with_suffix('.meta'),
        sep='\t',
        index=False,
    )
    users = list(dict.fromkeys((row[0] for row in rows)))
    pd.DataFrame({'user_id': users, 'instruction': [f'Request {u}' for u in users]}).to_csv(
        prefix.with_suffix('.instruction'),
        sep='\t',
        index=False,
    )
    return prefix

def config(directory):
    return {
        'dataset': {
            'name': 'instructrec-yelp',
            'data_dir': str(directory),
            'data_format': 'processed',
            'seed': 17,
        },
    }

def source_frames():
    records = pd.DataFrame(
        [
            {
                'reviewerID': 'short',
                'asin': [0, 1],
                'reviewText': ['short old', 'short latest'],
            },
            {
                'reviewerID': 'second',
                'asin': [2, 0, 1, 3, 4],
                'reviewText': ['old one', 'old two', 'old three', 'VALID SECRET', 'TEST SECRET'],
            },
            {
                'reviewerID': 'third',
                'asin': [3, 2, 5],
                'reviewText': ['history', 'OTHER VALID SECRET', 'OTHER TEST SECRET'],
            },
        ],
        index=[80, 3, 900],
    )
    records['instruction'] = ['request short', 'request second', 'request third']
    mapping = pd.DataFrame(
        {
            'index': range(6),
            'asin': [f'original-{i}' for i in range(6)],
            'title': [f'Title {i}' for i in range(6)],
        },
    )
    return (records, mapping)
import contextlib
import io
import tempfile
import unittest
from unittest import mock

class DataTests(unittest.TestCase):

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temporary.name)

    def tearDown(self):
        self._temporary.cleanup()

    def test_four_domain_conversion_keeps_original_row_positions_and_training_reviews(self):
        for domain in ['books', 'goodreads', 'movietv', 'yelp']:
            with self.subTest(domain=domain):
                self._check_domain_conversion(domain)

    def test_split_by_user_timestamp_without_id_renumbering(self):
        tmp_path = self.tmp_path
        prefix = write_processed(tmp_path)
        data = ProcessedDataset(prefix.with_suffix('.inter'))
        assert list(data.user_items) == [4, 1, 9]
        assert data.user_items[4] == [0, 2, 5]
        assert data.train_data == {4: [0], 1: [0, 1]}
        assert data.valid_data == {4: 2, 1: 2}
        assert data.test_data == {4: 5, 1: 3}
        assert data.n_users == 10 and data.n_items == 6
        assert 9 not in data.train_data
        assert data.get_user_history(1, 'train') == [0, 1]
        assert data.get_user_history(1, 'valid') == [0, 1, 2]
        history = data.get_user_history(1, 'test')
        assert history == [0, 1, 2, 3]
        history.append(99)
        assert data.train_data[1] == [0, 1]
        assert data.get_train_interactions() == [(4, 0), (1, 0), (1, 1)]
        with self.assertRaisesRegex(ValueError, 'split'):
            data.get_user_history(1, 'unknown')

    def test_factory_loads_only_declared_processed_files_and_keeps_rule_fallback(self):
        tmp_path = self.tmp_path
        prefix = write_processed(tmp_path / 'declared')
        prefix.with_suffix('.text').write_text('unusable review file')
        (prefix.parent / 'yelpAll_recagent.pkl').write_bytes(b'not a pickle')
        patcher = mock.patch.object(
            pd,
            'read_pickle',
            side_effect=AssertionError('Runtime read a raw pickle'),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        data = create_dataset(config(prefix.parent))
        assert data.instructions[1]['instruction'] == 'Request 1'
        assert data.item_metadata[5]['title'] == 'Item 5'
        assert data.reviews is data.ranked_lists is None
        assert not hasattr(data, 'name')
        self.assertEqual(data.dataset_name, 'instructrec-yelp')
        assert create_dataset({'name': 'instructrec-yelp', 'data_dir': 'declared'}, base_dir=tmp_path).train_data == data.train_data

    def test_factory_fails_instead_of_searching_or_falling_back(self):
        tmp_path = self.tmp_path
        write_processed(tmp_path / 'actual')
        with self.assertRaisesRegex(ValueError, 'data_dir'):
            create_dataset({'dataset': {'name': 'instructrec-yelp'}})
        with self.assertRaises(FileNotFoundError):
            create_dataset(config(tmp_path / 'missing'))
        bad = config(tmp_path / 'actual')
        bad['dataset']['data_format'] = 'pkl'
        with self.assertRaisesRegex(ValueError, 'processed'):
            create_dataset(bad)
        (tmp_path / 'actual/instructrec-yelp.instruction').unlink()
        with self.assertRaises(FileNotFoundError):
            create_dataset(config(tmp_path / 'actual'))

    def test_factory_rejects_metadata_and_instruction_gaps(self):
        tmp_path = self.tmp_path
        prefix = write_processed(tmp_path)
        pd.DataFrame({'user_id': [4], 'instruction': ['Only one user']}).to_csv(
            prefix.with_suffix('.instruction'),
            sep='\t',
            index=False,
        )
        with self.assertRaisesRegex(ValueError, 'instructions'):
            create_dataset(config(tmp_path))
        write_processed(tmp_path)
        pd.DataFrame({'item_id': [0, 1, 2], 'title': ['a', 'b', 'c']}).to_csv(
            prefix.with_suffix('.meta'),
            sep='\t',
            index=False,
        )
        with self.assertRaisesRegex(ValueError, 'metadata'):
            create_dataset(config(tmp_path))

    def test_metadata_duplicate_ids_keep_last_row(self):
        tmp_path = self.tmp_path
        prefix = write_processed(tmp_path)
        path = prefix.with_suffix('.meta')
        frame = pd.read_csv(path, sep='\t')
        pd.concat([frame, pd.DataFrame([{'item_id': 5, 'title': 'Last title', 'description': 'Last description'}])]).to_csv(
            path,
            sep='\t',
            index=False,
        )
        assert create_dataset(config(tmp_path)).item_metadata[5]['title'] == 'Last title'

    def test_explicit_review_loading_excludes_both_holdouts_and_ambiguous_repeats(self):
        tmp_path = self.tmp_path
        prefix = write_processed(
            tmp_path,
            rows=[(1, 0, 1), (1, 1, 2), (1, 2, 3), (1, 3, 4), (2, 4, 1), (2, 3, 2), (2, 4, 3)],
        )
        pd.DataFrame([(1, 0, 'train'), (1, 2, 'VALID SECRET'), (1, 3, 'TEST SECRET'), (2, 4, 'TEST OVERWRITES SAME ITEM'), (8, 0, 'unknown user')], columns=['user_id', 'item_id', 'review_text']).to_csv(
            prefix.with_suffix('.text'),
            sep='\t',
            index=False,
        )
        data = create_dataset(config(tmp_path))
        assert data.reviews is None
        assert dict(data.load_reviews()) == {1: {0: 'train'}}

    def _check_domain_conversion(self, domain):
        tmp_path = self.tmp_path
        (records, mapping) = source_frames()
        out = tmp_path / domain
        report = convert_frames(records, mapping, out, domain, include_history_reviews=True)
        name = f'instructrec-{domain}'
        data = create_dataset({'name': name, 'data_dir': out})
        assert report['users'] == 3 and report['eligible_users'] == 2
        assert data.train_data == {1: [2, 0, 1], 2: [3]}
        assert data.valid_data == {1: 3, 2: 2}
        assert data.test_data == {1: 4, 2: 5}
        assert data.reviews is None
        text = (out / f'{name}.text').read_text()
        assert 'SECRET' not in text and report['history_reviews'] == 4
        user_map = pd.read_csv(out / f'{name}.user_mapping.tsv', sep='\t')
        assert user_map['user_id'].tolist() == [0, 1, 2]
        assert user_map['original_user_id'].tolist() == ['short', 'second', 'third']
        assert user_map['source_index'].tolist() == [80, 3, 900]
        assert not list(out.glob('*.pkl'))
        assert not hasattr(data, 'name')
        self.assertEqual(data.dataset_name, name)

    def _stat_dataset(self, domain, description):
        records = pd.DataFrame({
            'asin': [[0, 1, 2]],
            'instruction': ['Known request'],
        })
        mapping = pd.DataFrame({
            'item_id': [0, 1, 2],
            'title': ['Training item', 'Validation item', 'Test item'],
            'description': [description, 'romance forbidden-validation-signal',
                            'horror forbidden-test-signal'],
        })
        output = self.tmp_path / f'stat-{domain}'
        convert_frames(records, mapping, output, domain)
        return create_dataset({'name': f'instructrec-{domain}', 'data_dir': output})

    def test_book_domains_automatically_initialize_book_policy_skills(self):
        for domain, parser_type in [('books', BooksMetaParser),
                                    ('goodreads', GoodReadsMetaParser)]:
            with self.subTest(domain=domain):
                data = self._stat_dataset(
                    domain, "['A fantasy adventure written by Jane Austen. An uplifting story.']")
                builder = HistorySkillInitializer(data)
                self.assertIsInstance(builder.history.parser, parser_type)
                signals = builder.history.item_signals(0)
                self.assertIn('fantasy', signals['genres'])
                self.assertIn('Jane Austen', signals['authors'])
                skill = builder.initialize_user(0)
                self.assertIn('fantasy', skill)
                self.assertIn('Jane Austen', skill)
                self.assertNotIn('Venues', skill)
                self.assertNotIn('romance', skill)
                self.assertNotIn('horror', skill)
                self.assertFalse(hasattr(data, 'name'))
                self.assertEqual(data.train_data[0], [0])
                self.assertEqual(data.valid_data[0], 1)
                self.assertEqual(data.test_data[0], 2)

    def test_movietv_automatically_initializes_film_policy_skill(self):
        data = self._stat_dataset(
            'movietv', "['An action movie in a sci-fi world directed by Christopher Nolan. A thrilling journey.']")
        builder = HistorySkillInitializer(data)
        self.assertIsInstance(builder.history.parser, MovieTVMetaParser)
        signals = builder.history.item_signals(0)
        self.assertIn('action', signals['genres'])
        self.assertIn('sci-fi', signals['genres'])
        self.assertIn('Christopher Nolan', signals['directors'])
        skill = builder.initialize_user(0)
        self.assertIn('Christopher Nolan', skill)
        self.assertNotIn('Venues', skill)
        self.assertNotIn('romance', skill)
        self.assertNotIn('horror', skill)

    def test_yelp_statinit_keeps_structured_patterns_and_dataset_identity(self):
        data = self._stat_dataset(
            'yelp', "Categories: Thai, Restaurants | stars: 4.5 | city: Las Vegas | "
            "'RestaurantsPriceRange2': '2' | 'Ambience': {'casual': True} | "
            "'GoodForMeal': {'dinner': True}")
        builder = HistorySkillInitializer(data)
        self.assertIsNone(builder.history.parser)
        self.assertEqual(builder.history.item_signals(0), {
            'categories': ['Thai', 'Restaurants'], 'stars': 4.5, 'price': 2,
            'ambience': ['casual'], 'city': 'Las Vegas', 'meal': ['dinner'],
        })
        skill = builder.initialize_user(0)
        self.assertIn('Thai', skill)
        self.assertIn('Las Vegas', skill)
        self.assertNotIn('forbidden', skill)
        # Parser identity remains independent of an externally selected rules name.
        data.name = 'instructrec-books'
        independent = HistorySkillInitializer(data)
        self.assertIsNone(independent.history.parser)
        self.assertEqual(independent.initialize_user(0), skill)

    def test_conversion_default_omits_reviews_and_refuses_previous_output(self):
        tmp_path = self.tmp_path
        (records, mapping) = source_frames()
        out = tmp_path / 'new'
        convert_frames(records, mapping, out, 'yelp')
        assert not (out / 'instructrec-yelp.text').exists()
        original = (out / 'instructrec-yelp.inter').read_bytes()
        with self.assertRaises(FileExistsError):
            convert_frames(records, mapping, out, 'yelp')
        assert (out / 'instructrec-yelp.inter').read_bytes() == original

    def test_preprocess_cli_uses_explicit_trusted_raw_input(self):
        tmp_path = self.tmp_path
        (records, mapping) = source_frames()
        (source, catalogue, output) = (tmp_path / 'raw.pkl', tmp_path / 'catalogue.csv', tmp_path / 'processed')
        records.to_pickle(source)
        mapping.to_csv(catalogue, index=False)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            result = preprocess_main(
                [
                    '--input',
                    str(source),
                    '--mapping',
                    str(catalogue),
                    '--output-dir',
                    str(output),
                    '--domain',
                    'yelp',
                ],
            )
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(captured.getvalue())['eligible_users'], 2)
        self.assertTrue((output / 'instructrec-yelp.inter').is_file())

    def test_data_import_does_not_import_torch(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
        subprocess.run(
            [
                sys.executable,
                '-c',
                "import sys; import sager.data; assert 'torch' not in sys.modules",
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
if __name__ == '__main__':
    unittest.main()
