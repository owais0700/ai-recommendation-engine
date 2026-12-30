# AI Recommendation Engine

A movie recommendation engine built from scratch in pure Python — the same idea behind "because you watched…" on streaming apps, with no ML libraries and no external APIs. Rate a few movies, and it finds viewers with similar taste and predicts what you would rate the rest.

**▶ Live demo:** https://owais0700.github.io/ai-recommendation-engine/

**Author:** Raja Owais Khan — BSc AI Graduate, IUST, Srinagar
[GitHub @owais0700](https://github.com/owais0700) · [Portfolio](https://owais0700.github.io/)

## What it does

- **Personalised recommendations** for a known user, with a predicted star rating and a one-line reason for each pick.
- **"More like this"** — similar movies based on how the same viewers rated both.
- **Cold start handling** — a brand-new user still gets sensible picks: genre matching with a rating or two, popularity with none.
- **REST API** and a **browser demo** running the same logic.

## How it works

The main method is **user-based collaborative filtering**: people who agreed with you in the past will probably agree with you again.

1. **Find taste neighbours.** For every other user, compute the Pearson correlation between your ratings and theirs over the movies you both rated. Pearson centres each person on their own average, so a generous rater (everything 4–5 stars) and a harsh rater (same taste, 2–4 stars) still match. Similarity is shrunk a little when two users share very few movies, because a perfect match on 2 movies is weak evidence.
2. **Predict.** In simple words:

   > predicted rating = my average + (similarity-weighted average of how far above or below *their own* average each neighbour rated this movie)

   The result is clamped to 1–5 stars. Movies you already rated are never recommended back.
3. **Item-based similarity** for "more like this": cosine similarity over mean-centred ratings of the two movies (adjusted cosine), blended with shared-genre overlap.
4. **Fallbacks** so it always answers: genre-profile matching for a new user with 1–2 ratings, then the highest average-rated movies overall.

Cosine similarity and Pearson correlation are implemented from scratch in `src/similarity.py` — no numpy, no sklearn, standard library only.

## Sample data

`data/movies.json` has 24 well-known movies with simplified genres. `data/ratings.json` has **12 sample users with invented ratings** (1–5 stars) — this is sample data written for the project, not real user data. Replace both files with your own in the same format and everything else works unchanged.

## Run it

Python 3.8+, nothing to install (`requirements.txt` is empty of dependencies on purpose).

```bash
python3 -m src.demo                     # CLI demo: recommendations, similar, cold start
python3 -m src.evaluate                 # leave-one-out evaluation
python3 -m src.api                      # REST API on http://localhost:8000
python3 -m unittest discover -s tests -v
```

## API

| Endpoint | What it returns |
|---|---|
| `GET /health` | Status, movie and user counts |
| `GET /movies` | The full catalogue |
| `GET /recommend?user=aarav&n=5` | Top-n recommendations for a sample user |
| `GET /similar?movie=1&n=5` | Movies similar to movie id 1 (Inception) |
| `POST /recommend` | Recommendations for a new user: `{"ratings": {"3": 5, "11": 5, "8": 1}, "n": 5}` |

Example response:

```json
{"user": "aarav",
 "recommendations": [
   {"movie_id": 23, "title": "A Quiet Place", "year": 2018,
    "genres": ["Horror", "Thriller"], "predicted_rating": 5.0,
    "reason": "viewers with similar taste to you liked it (e.g. vikram)"}]}
```

## Results (real numbers from `python3 -m src.evaluate`)

Leave-one-out evaluation: each of the 144 sample ratings is hidden one at a time and predicted from the rest.

| Metric | Value |
|---|---|
| Ratings predicted | 144 |
| MAE (average error) | 0.6477 stars |
| RMSE | 0.7832 |
| Precision@5 | 0.9000 |
| Unit tests | 26 passed |

Precision@5 here means: rank each user's own movies by their leave-one-out predicted rating, take the top 5, and check what fraction they actually rated 4 stars or more, averaged over users.

Honest caveat: this is a tiny invented sample (12 users, 24 movies), so these numbers are a sanity check that the maths works — not a claim about accuracy on real-world data, where sparsity and scale make the problem much harder.

## Project structure

```
ai-recommendation-engine/
├── data/
│   ├── movies.json        # 24 sample movies
│   └── ratings.json       # 12 sample users (invented ratings)
├── src/
│   ├── data.py            # loading + validation
│   ├── similarity.py      # cosine + Pearson from scratch
│   ├── recommender.py     # collaborative filtering, fallbacks, similar movies
│   ├── evaluate.py        # leave-one-out MAE / RMSE / Precision@5
│   ├── api.py             # REST API (stdlib http.server)
│   └── demo.py            # CLI demo
├── tests/
│   └── test_recommender.py
├── docs/
│   └── index.html         # live demo (same logic in JavaScript)
└── requirements.txt       # no dependencies
```

## Concepts shown

Collaborative filtering (user-based and item-based) · Pearson correlation vs cosine similarity · mean-centring · similarity shrinkage · cold-start problem and content-based fallback · popularity baseline · leave-one-out evaluation (MAE, RMSE, Precision@k) · REST API design · unit testing

---

Built by Raja Owais Khan, BSc AI Graduate, IUST, Srinagar.
