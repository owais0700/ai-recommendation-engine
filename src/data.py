"""Loading and validating the sample movie / rating data.

Data files live in ../data/ next to this package:
  movies.json  -> {"movies": [{"id", "title", "year", "genres"}, ...]}
  ratings.json -> {"users": {"aarav": {"1": 5, ...}, ...}}   (sample data)
"""

import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _load_json(filename):
    with open(os.path.join(DATA_DIR, filename), encoding="utf-8") as handle:
        return json.load(handle)


def validate_movies(movies):
    """Check the catalogue shape; raise ValueError with a clear message."""
    seen_ids = set()
    for movie in movies:
        for field in ("id", "title", "year", "genres"):
            if field not in movie:
                raise ValueError(f"movie is missing '{field}': {movie!r}")
        if movie["id"] in seen_ids:
            raise ValueError(f"duplicate movie id: {movie['id']}")
        seen_ids.add(movie["id"])
        if not isinstance(movie["genres"], list) or not movie["genres"]:
            raise ValueError(f"movie {movie['id']} needs at least one genre")
    return movies


def validate_ratings(ratings, movie_ids):
    """Every rating must be 1-5 stars for a movie that exists."""
    for user, user_ratings in ratings.items():
        if not user_ratings:
            raise ValueError(f"user '{user}' has no ratings")
        for movie_id, rating in user_ratings.items():
            if movie_id not in movie_ids:
                raise ValueError(f"user '{user}' rated unknown movie {movie_id}")
            if not isinstance(rating, (int, float)) or not 1 <= rating <= 5:
                raise ValueError(
                    f"rating from '{user}' for movie {movie_id} must be 1-5, got {rating!r}"
                )
    return ratings


def load_data():
    """Return (movies_by_id, ratings).

    movies_by_id: {int id: {"id", "title", "year", "genres"}}
    ratings:      {user name: {int movie_id: rating}}
    """
    movies = validate_movies(_load_json("movies.json")["movies"])
    movies_by_id = {movie["id"]: movie for movie in movies}

    raw_ratings = _load_json("ratings.json")["users"]
    # JSON object keys are strings, so turn movie ids back into ints.
    ratings = {
        user: {int(movie_id): rating for movie_id, rating in user_ratings.items()}
        for user, user_ratings in raw_ratings.items()
    }
    validate_ratings(ratings, set(movies_by_id))
    return movies_by_id, ratings
