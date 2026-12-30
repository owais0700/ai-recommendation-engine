"""Unit tests. Run from the project root:

    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

# Make `import src...` work no matter where the tests are started from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_data, validate_movies, validate_ratings
from src.recommender import Recommender
from src.similarity import cosine_similarity, pearson_correlation


class TestSimilarity(unittest.TestCase):
    def test_cosine_identical_vectors_is_one(self):
        self.assertAlmostEqual(cosine_similarity([1, 2, 3], [1, 2, 3]), 1.0)

    def test_cosine_opposite_vectors_is_minus_one(self):
        self.assertAlmostEqual(cosine_similarity([1, -2], [-1, 2]), -1.0)

    def test_cosine_perpendicular_vectors_is_zero(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_cosine_zero_vector_is_zero_not_crash(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 2]), 0.0)

    def test_cosine_dicts_use_only_shared_keys(self):
        a = {1: 5, 2: 5, 3: 1}
        b = {1: 5, 2: 5, 4: 1}
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)

    def test_cosine_no_shared_keys_is_zero(self):
        self.assertEqual(cosine_similarity({1: 5}, {2: 5}), 0.0)

    def test_pearson_perfect_agreement(self):
        self.assertAlmostEqual(pearson_correlation([5, 4, 1], [5, 4, 1]), 1.0)

    def test_pearson_perfect_disagreement(self):
        self.assertAlmostEqual(pearson_correlation([5, 4, 1], [1, 2, 5]), -1.0)

    def test_pearson_ignores_generous_vs_harsh_rater(self):
        # Same taste, but one person always rates 2 stars higher.
        self.assertAlmostEqual(pearson_correlation([5, 4, 3], [3, 2, 1]), 1.0)

    def test_pearson_needs_two_shared_items(self):
        self.assertEqual(pearson_correlation({1: 5}, {1: 5, 2: 4}), 0.0)

    def test_pearson_constant_ratings_give_zero(self):
        self.assertEqual(pearson_correlation([5, 5, 5], [1, 3, 5]), 0.0)


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.movies, cls.ratings = load_data()
        cls.engine = Recommender(cls.movies, cls.ratings)

    def test_sample_data_shape(self):
        self.assertEqual(len(self.movies), 24)
        self.assertEqual(len(self.ratings), 12)

    def test_recommendations_exclude_already_rated(self):
        for user, user_ratings in self.ratings.items():
            for item in self.engine.recommend(user, n=5):
                self.assertNotIn(item["movie_id"], user_ratings)

    def test_recommendations_are_sorted_and_sized(self):
        recs = self.engine.recommend("aarav", n=5)
        self.assertEqual(len(recs), 5)
        scores = [item["predicted_rating"] for item in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_prediction_is_clamped_between_1_and_5(self):
        # Extreme target ratings should still predict inside 1-5.
        for target in ({1: 5, 3: 5, 7: 5}, {1: 1, 3: 1, 7: 1}):
            for movie_id in self.movies:
                if movie_id not in target:
                    score, _ = self.engine.predict(target, movie_id)
                    self.assertGreaterEqual(score, 1.0)
                    self.assertLessEqual(score, 5.0)

    def test_unknown_user_raises(self):
        with self.assertRaises(KeyError):
            self.engine.recommend("nobody", n=5)

    def test_cold_start_no_ratings_uses_popularity(self):
        recs = self.engine.recommend_for_new_user({}, n=5)
        self.assertEqual(len(recs), 5)
        self.assertTrue(all("popular" in item["reason"] for item in recs))

    def test_cold_start_two_ratings_uses_genre_fallback(self):
        # Loved Titanic + La La Land (Romance) -> romance should surface,
        # and the two rated movies must not be recommended back.
        recs = self.engine.recommend_for_new_user({8: 5, 19: 5}, n=5)
        self.assertEqual(len(recs), 5)
        self.assertNotIn(8, [item["movie_id"] for item in recs])
        self.assertNotIn(19, [item["movie_id"] for item in recs])
        self.assertTrue(any("Romance" in item["genres"] for item in recs))

    def test_new_user_with_enough_ratings_gets_cf_recommendations(self):
        action_fan = {3: 5, 11: 5, 12: 5, 8: 1, 19: 1}
        recs = self.engine.recommend_for_new_user(action_fan, n=5)
        self.assertEqual(len(recs), 5)
        for item in recs:
            self.assertNotIn(item["movie_id"], action_fan)

    def test_new_user_invalid_rating_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.recommend_for_new_user({1: 9}, n=5)
        with self.assertRaises(ValueError):
            self.engine.recommend_for_new_user({999: 5}, n=5)

    def test_similar_movies_excludes_itself_and_is_sorted(self):
        similar = self.engine.similar_movies(1, n=5)  # Inception
        self.assertTrue(similar)
        self.assertNotIn(1, [item["movie_id"] for item in similar])
        sims = [item["similarity"] for item in similar]
        self.assertEqual(sims, sorted(sims, reverse=True))
        self.assertTrue(all(0 < s <= 1 for s in sims))

    def test_similar_unknown_movie_raises(self):
        with self.assertRaises(KeyError):
            self.engine.similar_movies(999)


class TestDataValidation(unittest.TestCase):
    def test_duplicate_movie_id_rejected(self):
        movies = [
            {"id": 1, "title": "A", "year": 2000, "genres": ["Drama"]},
            {"id": 1, "title": "B", "year": 2001, "genres": ["Comedy"]},
        ]
        with self.assertRaises(ValueError):
            validate_movies(movies)

    def test_movie_missing_genres_rejected(self):
        with self.assertRaises(ValueError):
            validate_movies([{"id": 1, "title": "A", "year": 2000, "genres": []}])

    def test_rating_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            validate_ratings({"x": {1: 6}}, {1, 2})

    def test_rating_for_unknown_movie_rejected(self):
        with self.assertRaises(ValueError):
            validate_ratings({"x": {99: 4}}, {1, 2})


if __name__ == "__main__":
    unittest.main()
