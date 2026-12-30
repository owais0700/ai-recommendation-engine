"""Honest evaluation on the sample data: leave-one-out.

For every single rating in the data: hide it, ask the engine to
predict it from everything else, then compare with the real rating.
That gives MAE (average error in stars) and RMSE (same, but big
misses count more).

Precision@5: for each user, rank their own movies by the leave-one-out
predicted rating, look at the top 5, and check what fraction they
actually rated 4 stars or more. Averaged over users.

Run:  python3 -m src.evaluate
"""

import math

try:
    from .data import load_data
    from .recommender import Recommender
except ImportError:  # pragma: no cover
    from data import load_data
    from recommender import Recommender


def leave_one_out(movies, ratings):
    errors = []
    precisions = []
    for user, user_ratings in ratings.items():
        # Predictions for this user's movies, each made without that rating.
        predictions = {}
        for movie_id, actual in user_ratings.items():
            reduced = {m: r for m, r in user_ratings.items() if m != movie_id}
            # The engine must not see the hidden rating through `ratings`
            # either, so build it with this user's reduced ratings.
            reduced_all = dict(ratings)
            reduced_all[user] = reduced
            engine = Recommender(movies, reduced_all)
            predicted, _reason = engine.predict(reduced, movie_id, exclude_user=user)
            predictions[movie_id] = predicted
            errors.append(predicted - actual)
        ranked = sorted(predictions, key=lambda m: predictions[m], reverse=True)
        top5 = ranked[:5]
        relevant = sum(1 for m in top5 if user_ratings[m] >= 4)
        precisions.append(relevant / len(top5))

    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    precision_at_5 = sum(precisions) / len(precisions)
    return {
        "ratings_tested": len(errors),
        "users": len(ratings),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "precision_at_5": round(precision_at_5, 4),
    }


def main():
    movies, ratings = load_data()
    results = leave_one_out(movies, ratings)
    print("Leave-one-out evaluation (sample data: "
          f"{results['users']} users, {len(movies)} movies)")
    print(f"  ratings predicted one at a time : {results['ratings_tested']}")
    print(f"  MAE  (average error, in stars)  : {results['mae']:.4f}")
    print(f"  RMSE                            : {results['rmse']:.4f}")
    print(f"  Precision@5 (actual rating >= 4): {results['precision_at_5']:.4f}")
    print("Note: this is a tiny invented sample, so treat these numbers as a")
    print("sanity check of the maths, not as real-world accuracy.")


if __name__ == "__main__":
    main()
