"""The recommendation engine.

Main idea - user-based collaborative filtering:
  "People who agreed with you in the past will probably agree with you
   again." To predict how you would rate a movie, find users with
   similar taste (Pearson correlation over movies you both rated) and
   take a weighted average of how much they liked it, centred on each
   person's own average rating so a generous rater and a harsh rater
   are compared fairly.

Fallbacks, in order, so the engine always answers:
  1. collaborative filtering (above) when similar users rated the movie
  2. content-based genre matching for a new user with only a rating
     or two (cold start) - recommend more of the genres they liked
  3. popularity - highest average-rated movies overall

Item-based similarity ("more like this") compares two movies by how
the same users rated both, using cosine similarity on mean-centred
ratings (adjusted cosine).
"""

try:  # works as `python3 -m src.demo` and as a plain script inside src/
    from .similarity import cosine_similarity, pearson_correlation
except ImportError:  # pragma: no cover
    from similarity import cosine_similarity, pearson_correlation


def _clamp(value, low=1.0, high=5.0):
    return max(low, min(high, value))


class Recommender:
    def __init__(self, movies, ratings):
        """movies: {id: movie dict}; ratings: {user: {movie_id: stars}}"""
        self.movies = movies
        self.ratings = ratings
        all_ratings = [r for user in ratings.values() for r in user.values()]
        self.global_mean = sum(all_ratings) / len(all_ratings) if all_ratings else 3.0

    # ---------- basic statistics ----------

    def user_mean(self, user_ratings):
        if not user_ratings:
            return self.global_mean
        return sum(user_ratings.values()) / len(user_ratings)

    def movie_average(self, movie_id):
        scores = [u[movie_id] for u in self.ratings.values() if movie_id in u]
        if not scores:
            return self.global_mean
        return sum(scores) / len(scores)

    def popularity(self, n=5, exclude=()):
        """Highest average-rated movies (needs at least 2 ratings)."""
        scored = []
        for movie_id in self.movies:
            if movie_id in exclude:
                continue
            count = sum(1 for u in self.ratings.values() if movie_id in u)
            if count >= 2:
                scored.append((self.movie_average(movie_id), count, movie_id))
        scored.sort(reverse=True)
        return [
            self._result(movie_id, average, "popular with other viewers")
            for average, _count, movie_id in scored[:n]
        ]

    # ---------- user-based collaborative filtering ----------

    def neighbours(self, target_ratings, exclude_user=None):
        """All other users with their Pearson similarity to the target.

        Similarity is shrunk a little when two users share very few
        movies, because a perfect match on 2 movies is weak evidence:
        sim * shared / (shared + 2).
        """
        result = []
        for user, user_ratings in self.ratings.items():
            if user == exclude_user:
                continue
            shared = len(set(target_ratings) & set(user_ratings))
            if shared < 2:
                continue
            sim = pearson_correlation(target_ratings, user_ratings)
            sim *= shared / (shared + 2)
            if sim > 0:
                result.append((user, sim))
        result.sort(key=lambda pair: pair[1], reverse=True)
        return result

    def predict(self, target_ratings, movie_id, exclude_user=None):
        """Predict a 1-5 star rating. Returns (score, reason).

        score = my average + weighted average of how far above/below
        their own average each similar user rated this movie.
        """
        my_mean = self.user_mean(target_ratings)
        weighted_sum = 0.0
        weight_total = 0.0
        best_neighbour = None
        for user, sim in self.neighbours(target_ratings, exclude_user):
            user_ratings = self.ratings[user]
            if movie_id not in user_ratings:
                continue
            deviation = user_ratings[movie_id] - self.user_mean(user_ratings)
            weighted_sum += sim * deviation
            weight_total += abs(sim)
            if best_neighbour is None:
                best_neighbour = user
        if weight_total == 0:
            # Nobody similar rated it: fall back to the movie's average,
            # shrunk towards the global mean so a movie with only a
            # couple of ratings does not outrank real predictions.
            scores = [u[movie_id] for u in self.ratings.values() if movie_id in u]
            shrunk = (sum(scores) + 2 * self.global_mean) / (len(scores) + 2)
            return _clamp(shrunk), "based on its average rating"
        score = _clamp(my_mean + weighted_sum / weight_total)
        reason = f"viewers with similar taste to you liked it (e.g. {best_neighbour})"
        return score, reason

    def recommend(self, user, n=5):
        """Top-n unseen movies for a known user."""
        if user not in self.ratings:
            raise KeyError(f"unknown user: {user}")
        return self._recommend_for_ratings(self.ratings[user], n, exclude_user=user)

    def _recommend_for_ratings(self, target_ratings, n, exclude_user=None):
        scored = []
        for movie_id in self.movies:
            if movie_id in target_ratings:
                continue  # never recommend something already rated
            score, reason = self.predict(target_ratings, movie_id, exclude_user)
            scored.append(self._result(movie_id, score, reason))
        scored.sort(key=lambda item: item["predicted_rating"], reverse=True)
        return scored[:n]

    # ---------- cold start: new user ----------

    def content_based(self, target_ratings, n=5):
        """Genre matching: build a taste profile from the genres of the
        movies the user liked (above 3 stars) and disliked (below 3),
        then score unseen movies by how well their genres match."""
        profile = {}
        for movie_id, rating in target_ratings.items():
            for genre in self.movies[movie_id]["genres"]:
                profile[genre] = profile.get(genre, 0.0) + (rating - 3.0)
        scored = []
        for movie_id, movie in self.movies.items():
            if movie_id in target_ratings:
                continue
            genre_score = sum(profile.get(g, 0.0) for g in movie["genres"])
            # Map the genre score onto a 1-5 scale: neutral genres sit
            # near 3 stars, liked genres push up, disliked push down.
            score = _clamp(3.0 + 0.3 * genre_score)
            liked = [g for g in movie["genres"] if profile.get(g, 0) > 0]
            reason = (
                f"matches genres you rated highly: {', '.join(liked)}"
                if liked
                else "a popular pick to get started"
            )
            scored.append(self._result(movie_id, score, reason))
        # Ties broken by the movie's overall average rating.
        scored.sort(key=lambda item: (item["predicted_rating"],
                                      self.movie_average(item["movie_id"])),
                    reverse=True)
        return scored[:n]

    def recommend_for_new_user(self, target_ratings, n=5):
        """Recommend for someone not in the sample data.

        No ratings -> popularity. One or two ratings -> genre matching
        (too little overlap for reliable neighbours). Three or more ->
        collaborative filtering, with genre matching if no similar
        viewer is found.
        """
        target_ratings = {int(k): v for k, v in target_ratings.items()}
        for movie_id, rating in target_ratings.items():
            if movie_id not in self.movies:
                raise ValueError(f"unknown movie id: {movie_id}")
            if not 1 <= rating <= 5:
                raise ValueError(f"rating must be 1-5, got {rating!r}")
        if not target_ratings:
            return self.popularity(n)
        if len(target_ratings) < 3 or not self.neighbours(target_ratings):
            return self.content_based(target_ratings, n)
        return self._recommend_for_ratings(target_ratings, n)

    # ---------- item-based: more like this ----------

    def _movie_vector(self, movie_id):
        """{user: rating minus that user's average} for one movie."""
        return {
            user: user_ratings[movie_id] - self.user_mean(user_ratings)
            for user, user_ratings in self.ratings.items()
            if movie_id in user_ratings
        }

    def similar_movies(self, movie_id, n=5):
        """Movies rated in a similar pattern by the same viewers."""
        if movie_id not in self.movies:
            raise KeyError(f"unknown movie id: {movie_id}")
        target = self._movie_vector(movie_id)
        scored = []
        for other_id, movie in self.movies.items():
            if other_id == movie_id:
                continue
            other = self._movie_vector(other_id)
            shared = len(set(target) & set(other))
            if shared < 2:
                continue
            sim = cosine_similarity(target, other)
            # Blend in shared genres (Jaccard overlap): with a small
            # sample, rating patterns alone can pair up odd movies.
            genres_a = set(self.movies[movie_id]["genres"])
            genres_b = set(movie["genres"])
            jaccard = len(genres_a & genres_b) / len(genres_a | genres_b)
            sim = 0.8 * sim + 0.2 * jaccard
            if sim > 0:
                scored.append((sim, shared, other_id))
        scored.sort(reverse=True)
        return [
            {
                "movie_id": other_id,
                "title": self.movies[other_id]["title"],
                "year": self.movies[other_id]["year"],
                "genres": self.movies[other_id]["genres"],
                "similarity": round(sim, 4),
                "shared_viewers": shared,
            }
            for sim, shared, other_id in scored[:n]
        ]

    # ---------- helpers ----------

    def _result(self, movie_id, score, reason):
        movie = self.movies[movie_id]
        return {
            "movie_id": movie_id,
            "title": movie["title"],
            "year": movie["year"],
            "genres": movie["genres"],
            "predicted_rating": round(score, 2),
            "reason": reason,
        }
