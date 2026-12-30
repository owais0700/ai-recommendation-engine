"""REST API using only the Python standard library (http.server).

Run:  python3 -m src.api          (listens on http://localhost:8000)

Endpoints:
  GET  /health
  GET  /movies
  GET  /recommend?user=aarav&n=5
  GET  /similar?movie=1&n=5
  POST /recommend   {"ratings": {"1": 5, "8": 2}, "n": 5}   (new user)
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

try:
    from .data import load_data
    from .recommender import Recommender
except ImportError:  # pragma: no cover
    from data import load_data
    from recommender import Recommender

MOVIES, RATINGS = load_data()
ENGINE = Recommender(MOVIES, RATINGS)


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _n(self, query):
        try:
            return max(1, min(20, int(query.get("n", ["5"])[0])))
        except ValueError:
            return 5

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/health":
                self._send_json({"status": "ok", "movies": len(MOVIES),
                                 "users": len(RATINGS)})
            elif parsed.path == "/movies":
                self._send_json({"movies": [MOVIES[i] for i in sorted(MOVIES)]})
            elif parsed.path == "/recommend":
                user = query.get("user", [""])[0]
                if user not in RATINGS:
                    self._send_json({"error": f"unknown user: {user}",
                                     "known_users": sorted(RATINGS)}, status=404)
                    return
                self._send_json({"user": user,
                                 "recommendations": ENGINE.recommend(user, self._n(query))})
            elif parsed.path == "/similar":
                movie_id = int(query.get("movie", ["0"])[0])
                if movie_id not in MOVIES:
                    self._send_json({"error": f"unknown movie id: {movie_id}"}, status=404)
                    return
                self._send_json({"movie": MOVIES[movie_id],
                                 "similar": ENGINE.similar_movies(movie_id, self._n(query))})
            else:
                self._send_json({"error": "not found"}, status=404)
        except (ValueError, KeyError) as error:
            self._send_json({"error": str(error)}, status=400)

    def do_POST(self):
        if urlparse(self.path).path != "/recommend":
            self._send_json({"error": "not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            ratings = payload.get("ratings", {})
            n = max(1, min(20, int(payload.get("n", 5))))
            recommendations = ENGINE.recommend_for_new_user(ratings, n)
            self._send_json({"recommendations": recommendations})
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self._send_json({"error": str(error)}, status=400)

    def log_message(self, *args):  # keep the console quiet
        pass


def main(port=8000):
    server = HTTPServer(("localhost", port), Handler)
    print(f"Recommendation API on http://localhost:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
