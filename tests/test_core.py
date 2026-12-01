import unittest

from sklearn.feature_extraction.text import TfidfVectorizer

from app.core import normalize_query, ranked_search


class QueryTests(unittest.TestCase):
    def test_negation_and_diagnostic_code(self):
        self.assertEqual(normalize_query("Engine won't start: P0300!"),
                         "engine will not start p0300")

    def test_filtered_search_and_empty_queries(self):
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(["brake", "brake", "steering"])
        positions, scores = ranked_search("brake", vectorizer, matrix,
                                          allowed_indices=[1, 2])
        self.assertEqual(positions.tolist(), [1])
        self.assertGreater(scores[0], 0)
        for query in ("", "xyzzy"):
            with self.subTest(query=query):
                self.assertEqual(len(ranked_search(query, vectorizer, matrix)[0]), 0)
