"""Similarity measures written from scratch (no numpy, no sklearn).

Both functions accept either:
  - two dicts  {movie_id: rating}  -> compared on the movies both rated, or
  - two lists of numbers of equal length.

Cosine similarity: the angle between two rating vectors. 1 means they
point the same way, 0 means unrelated, -1 means opposite.
Pearson correlation: like cosine, but each person's ratings are centred
on their own average first. That matters because one person may rate
everything 4-5 stars while another rates the same taste 2-4 stars.
"""

import math


def _pairs(a, b):
    """Return two aligned lists of numbers to compare."""
    if isinstance(a, dict) and isinstance(b, dict):
        common = [key for key in a if key in b]
        return [a[key] for key in common], [b[key] for key in common]
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return list(a), list(b)


def cosine_similarity(a, b):
    """Cosine similarity in [-1, 1]. Returns 0.0 if it cannot be defined."""
    xs, ys = _pairs(a, b)
    if not xs:
        return 0.0
    dot = sum(x * y for x, y in zip(xs, ys))
    norm_x = math.sqrt(sum(x * x for x in xs))
    norm_y = math.sqrt(sum(y * y for y in ys))
    if norm_x == 0 or norm_y == 0:
        return 0.0
    return dot / (norm_x * norm_y)


def pearson_correlation(a, b):
    """Pearson correlation in [-1, 1] over the items both sides rated.

    Needs at least 2 shared items, and both sides must actually vary
    their ratings (a person who rates everything 5 gives no signal).
    """
    xs, ys = _pairs(a, b)
    if len(xs) < 2:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    centred_x = [x - mean_x for x in xs]
    centred_y = [y - mean_y for y in ys]
    # Pearson is cosine similarity after mean-centring.
    return cosine_similarity(centred_x, centred_y)
