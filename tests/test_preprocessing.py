import unittest
try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None


@unittest.skipIf(pd is None, 'Optional research dependency pandas not installed')
class PreprocessingTests(unittest.TestCase):
    def test_clean_and_split(self):
        from src.preprocessing import prepare_raw_nyt, split_by_year
        raw = pd.DataFrame([
            ['a', 'Title A', ' A   story ', '2017-01-01', 'U.S.', "['one', 'two']"],
            ['b', 'Title B', 'a story', '2018-01-01', 'U.S.', ''],
            ['c', 'Title C', 'Another story', '2018-02-01', 'Politics', ''],
            ['d', 'Title D', 'Third story', '2019-01-01', 'Foreign', ''],
            ['d', 'Duplicate ID', 'Other story', '2020-01-01', 'Foreign', ''],
            ['e', 'Title E', '  ', '2021-01-01', 'U.S.', ''],
            ['f', 'Title F', 'Invalid date', 'bad', 'U.S.', ''],
        ], columns=['ID', 'title', 'abstract', 'Date', 'topic', 'keywords'])
        clean = prepare_raw_nyt(raw)
        parts = split_by_year(clean)
        self.assertEqual(list(clean.ID), ['a', 'c', 'd'])
        self.assertEqual(clean.iloc[0].keywords_text, 'one, two')
        self.assertEqual([len(parts[k]) for k in ('train','validation','test')], [1,1,1])
