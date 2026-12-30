"""CLI demo. Run:  python3 -m src.demo"""

try:
    from .data import load_data
    from .recommender import Recommender
except ImportError:  # pragma: no cover
    from data import load_data
    from recommender import Recommender


def show(title, recommendations):
    print(title)
    for item in recommendations:
        genres = "/".join(item["genres"])
        print(f"  {item['predicted_rating']:.2f} stars  {item['title']} "
              f"({item['year']}, {genres}) - {item['reason']}")
    print()


def main():
    movies, ratings = load_data()
    engine = Recommender(movies, ratings)
    print("AI Recommendation Engine - demo (sample data)")
    print(f"{len(movies)} movies, {len(ratings)} sample users\n")

    # 1. A known sample user who loves action films.
    show("Recommendations for aarav (action fan):", engine.recommend("aarav", n=5))

    # 2. Item-based: more like Inception.
    print("More like Inception:")
    for item in engine.similar_movies(1, n=5):
        print(f"  similarity {item['similarity']:.2f}  {item['title']} ({item['year']})")
    print()

    # 3. Cold start: a brand-new user who rated only two movies, so the
    #    engine falls back to genre matching.
    new_user = {8: 5, 19: 5}  # Titanic and La La Land, both 5 stars
    show("New user who loved Titanic + La La Land (genre fallback):",
         engine.recommend_for_new_user(new_user, n=5))

    # 4. No ratings at all: popularity fallback.
    show("Brand-new user, no ratings yet (popularity):",
         engine.recommend_for_new_user({}, n=5))


if __name__ == "__main__":
    main()
