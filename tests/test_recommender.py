"""Unit tests that need no network: title parsing, history reading, weights, the backtest metrics, and a full
build() against a fake TMDB.

  python3 -m unittest discover tests
"""
import csv
import datetime as dt
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["REC_AI_CANDIDATES"] = "0"
os.environ["OPENROUTER_KEY_FILE"] = "/nonexistent/key"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "recommender" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rec = load("recommend")
ev = load("evaluate")
bench = load("bench_models")


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


class CleanTitle(unittest.TestCase):
    def test_season(self):
        self.assertEqual(rec.clean_title("Some Show: Season 2: The Return")[:2], ("Some Show", 2))

    def test_dash_season_and_year(self):
        self.assertEqual(rec.clean_title("Other Show (2019) - Season 10")[:3], ("Other Show", 10, 2019))

    def test_limited_series(self):
        self.assertEqual(rec.clean_title("The Crown: Limited Series: Episode 3")[:2], ("The Crown", 1))

    def test_two_part_film_stays_film(self):
        self.assertEqual(rec.clean_title("Deathly Hallows: Part 1")[:2], ("Deathly Hallows: Part 1", None))

    def test_trailer_and_alt_title(self):
        name, season, year, alt, trailer = rec.clean_title("Lokale titel (Original Title)")
        self.assertEqual((name, alt), ("Lokale titel", "Original Title"))
        self.assertTrue(rec.clean_title("Episode 0: Big Show Trailer")[4])


class History(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hist = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_series_without_season_grouped(self):
        write_csv(self.hist / "netflix-history.csv", ["Title", "Date"],
                  [["Show X: Pilot", "01/02/24"], ["Show X: The Second One", "01/03/24"],
                   ["Show X: Third", "01/04/24"], ["A Film: The Sequel", "02/01/24"]])
        items = rec.read_history(self.hist)
        self.assertEqual(items["show x"]["episodes"], 3)
        self.assertIn("a film the sequel", items)

    def test_before_cutoff_and_kinds(self):
        write_csv(self.hist / "netflix-history.csv", ["Title", "Date"],
                  [["Early: Season 1: E1", "2024-01-01"], ["Late: Season 1: E1", "2024-06-01"]])
        write_csv(self.hist / "netflix-ratings.csv", ["Title", "Date", "Rating"], [["Early", "2024-01-02", "love"]])
        items = rec.read_history(self.hist, before=dt.date(2024, 3, 1))
        self.assertNotIn("late", items)
        self.assertEqual(items["early"]["kinds"], {"watched", "loved"})

    def test_watchlist_category_filter(self):
        write_csv(self.hist / "hbomax-watchlist.csv", ["Title", "Category"],
                  [["Mine", "My items"], ["Theirs", "Recommended for you"]])
        self.assertEqual(set(rec.read_history(self.hist)), {"mine"})


class Weights(unittest.TestCase):
    def item(self, kinds, episodes=0, last=None):
        return {"kinds": set(kinds), "episodes": episodes, "last": last}

    def test_disliked_and_abandoned_are_zero(self):
        self.assertEqual(rec.anchor_weight(self.item({"watched", "disliked"}, 10), "tv"), 0)
        self.assertEqual(rec.anchor_weight(self.item({"watched", "abandoned"}, 1), "tv"), 0)

    def test_thumbs_add_on_top(self):
        base = rec.anchor_weight(self.item({"watched"}, 7), "tv")
        self.assertAlmostEqual(rec.anchor_weight(self.item({"watched", "loved"}, 7), "tv"), base + 2)

    def test_recency_halves_after_half_life_with_floor(self):
        rec.NOW = dt.date(2026, 1, 1)
        self.assertAlmostEqual(rec.recency({"last": dt.date(2023, 1, 1)}), 0.5, places=2)
        self.assertEqual(rec.recency({"last": dt.date(2000, 1, 1)}), 0.25)
        rec.NOW = dt.date.today()


class Metrics(unittest.TestCase):
    def test_score(self):
        ranking = [("tv", i) for i in range(60)]
        truth = {("tv", 3), ("tv", 30), ("tv", 99)}
        s = ev.score(ranking, truth)
        self.assertEqual((s["hits@12"], s["hits@48"]), (1, 2))
        self.assertAlmostEqual(s["pool"], 0.667, places=3)

    def test_interleave(self):
        self.assertEqual(ev.interleave([[("tv", 1), ("tv", 2)], [("movie", 9)]]), [("tv", 1), ("movie", 9), ("tv", 2)])


class FakeTmdb:
    """Ten series: 1-3 watched; their recommendations point at 4-10, of which 4 shares their genre and keyword."""

    def __init__(self):
        self.calls = 0

    def show(self, i):
        crime = i in (1, 2, 3, 4)
        return {"id": i, "name": f"Show {i}", "first_air_date": "2022-01-01", "genres": [{"id": 80 if crime else 35,
                "name": "Crime" if crime else "Comedy"}], "keywords": {"results": [{"id": 500 if crime else 600,
                "name": "detective" if crime else "office"}]}, "origin_country": ["US"], "vote_average": 7.5,
                "vote_count": 500, "popularity": 50 + i,
                "recommendations": {"results": [{"id": j} for j in range(4, 11)] if i <= 3 else []},
                "similar": {"results": []}}

    def get(self, path, ttl_days=7, **params):
        if path.startswith("/search/"):
            q = params.get("query", "")
            return {"results": [{"id": int(q.split()[-1]), "name": q, "media_type": "tv", "popularity": 10}]
                    if q.startswith("Show ") else []}
        return {"results": []}

    def details(self, kind, tid):
        return self.show(tid) if kind == "tv" and 1 <= tid <= 10 else None

    def save(self):
        pass


class BuildEndToEnd(unittest.TestCase):
    def test_taste_ranks_the_matching_candidate_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp)
            write_csv(hist / "netflix-history.csv", ["Title", "Date"],
                      [[f"Show {i}: Season 1: Episode {e}", "2025-01-0" + str(e)] for i in (1, 2, 3) for e in (1, 2, 3)])
            res = rec.build(FakeTmdb(), hist)
        self.assertEqual(len(res["anchors"]), 3)
        self.assertEqual(res["pool"][0]["id"], 4)  # the crime/detective candidate beats the comedies
        self.assertTrue(all(s["id"] >= 4 for s in res["pool"]))  # watched titles are never suggested
        self.assertIn(res["pool"][0]["because"], {"Show 1", "Show 2", "Show 3"})


    def test_signals_and_refused_titles(self):
        played = {"kind": "tv", "id": 5, "kinds": {"watched"}, "episodes": 4, "last": dt.date.today(), "service": "jellyfin"}
        asked = {"kind": "tv", "id": 6, "kinds": {"requested"}}
        with tempfile.TemporaryDirectory() as tmp:
            write_csv(Path(tmp) / "netflix-history.csv", ["Title", "Date"], [["Show 1: Season 1: Episode 1", "2025-01-01"]])
            res = rec.build(FakeTmdb(), Path(tmp), [played, asked], {("tv", 7)})
        self.assertEqual({a["id"] for a in res["pos"]}, {1, 5, 6})
        self.assertFalse({5, 6, 7} & {s["id"] for s in res["pool"]})  # watched, asked for and refused
        self.assertEqual([d["id"] for d, w in res["neg"]], [7])

    def test_the_llms_own_suggestions_get_a_row(self):
        old = rec.AI_CANDIDATES, rec.openrouter_key, rec.ai_candidates
        rec.AI_CANDIDATES, rec.openrouter_key = True, lambda: "key"
        rec.ai_candidates = lambda *a: [("tv", {"id": 9}), ("tv", {"id": 2}), ("tv", {"id": 10})]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                write_csv(Path(tmp) / "netflix-history.csv", ["Title", "Date"],
                          [[f"Show {i}: Season 1: Episode 1", "2025-01-01"] for i in (1, 2, 3)])
                res = rec.build(FakeTmdb(), Path(tmp))
        finally:
            rec.AI_CANDIDATES, rec.openrouter_key, rec.ai_candidates = old
        self.assertEqual([s["id"] for s in rec.finds(res, {})], [9, 10])  # 2 is watched already
        self.assertEqual([s["id"] for s in rec.finds(res, {"series": [{"kind": "tv", "id": 9}]})], [10])


class Rotation(unittest.TestCase):
    def test_rests_after_three_runs_and_comes_back(self):
        weeks = {f"{dt.date(2026, 1, 4) + dt.timedelta(days=7 * i)}": [["tv", 1]] + ([["tv", 2]] if i else []) for i in range(3)}
        rec.NOW = dt.date(2026, 1, 25)
        self.assertEqual(rec.resting(weeks), {("tv", 1)})
        rec.NOW = dt.date(2026, 3, 8)
        self.assertEqual(rec.resting(weeks), set())
        weeks["2026-03-08"] = [["tv", 1]]  # a fresh start: it gets its three runs again
        rec.NOW = dt.date(2026, 3, 15)
        self.assertEqual(rec.resting(weeks), set())
        rec.NOW = dt.date.today()


class Resolve(unittest.TestCase):
    def tmdb(self, results):
        t = FakeTmdb()
        t.get = lambda path, ttl_days=7, **q: {"results": [] if q.get("year") == 1999 else results}
        return t

    def test_wrong_year_is_tried_without_and_other_names_are_refused(self):
        film = {"id": 5, "title": "The Quiet Harbour", "release_date": "2001-05-01"}
        got = rec.resolve(self.tmdb([film]), {"title": "The Quiet Harbour", "year": 1999, "type": "movie"})
        self.assertEqual((got[0], got[1]["id"]), ("movie", 5))
        self.assertIsNone(rec.resolve(self.tmdb([film]), {"title": "Loud City", "year": 2001, "type": "movie"}))
        self.assertIsNone(rec.resolve(self.tmdb([dict(film, release_date="2999-01-01")]), {"title": "The Quiet Harbour"}))
        self.assertIsNone(rec.resolve(self.tmdb([film]), "The Quiet Harbour"))


class Calls(unittest.TestCase):
    def setUp(self):
        self.old = rec.post_json, rec.log_cost, rec.time.sleep
        rec.log_cost = lambda *a: None
        rec.time.sleep = lambda s: None

    def tearDown(self):
        rec.post_json, rec.log_cost, rec.time.sleep = self.old

    def answers(self, *todo):
        todo = list(todo)

        def post(body):
            x = todo.pop(0)
            if isinstance(x, Exception):
                raise x
            return {"choices": [{"message": {"content": x}}], "usage": {"cost": 0.01}}
        rec.post_json = post

    def test_second_try_after_a_hang_or_half_an_answer(self):
        self.answers(TimeoutError(), 'Sure: {"titles": []}')
        self.assertEqual(rec.ask("x", "m"), ({"titles": []}, 0.01))
        self.answers('{"titles": [', '{"titles": [1]}')
        self.assertEqual(rec.ask("x", "m"), ({"titles": [1]}, 0.02))  # both tries cost money

    def test_an_answer_that_is_no_object_fails_and_still_costs(self):
        self.answers("[]", "[]")
        with self.assertRaises(ValueError) as e:
            rec.ask("x", "m")
        self.assertEqual(e.exception.usd, 0.02)

    def test_odd_answers_are_dropped_and_do_not_crash(self):
        self.assertEqual(rec.clean_rows({"series": 3, "films": [{"id": [1]}, "x", {"id": 2, "reason_en": ["a"]}, {"id": 5, "reason_en": "b"}]}),
                         {"films": [{"id": 2}, {"id": 5, "reason_en": "b"}]})
        self.assertEqual(rec.resolve_all(FakeTmdb(), {"titles": 3}), [])
        self.assertEqual(rec.resolve_all(FakeTmdb(), {"titles": [{"title": ["x"]}]}), [])

    def test_refused_call_is_not_repeated(self):
        self.answers(RuntimeError("HTTP 402"), "{}")
        with self.assertRaises(RuntimeError):
            rec.ask("x", "m")


class Bench(unittest.TestCase):
    def test_hidden_titles_are_not_in_the_prompt_and_count_as_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp)
            write_csv(hist / "netflix-history.csv", ["Title", "Date"],
                      [[f"Show {i}: Season 1: Episode {e}", f"2025-01-0{e}"] for i in range(1, 9) for e in (1, 2)])
            old, bench.MIN_TITLES = bench.MIN_TITLES, 5
            res, _ = bench.replay(FakeTmdb(), hist)
            cases = list(bench.hidden_cases("a", res))
            bench.MIN_TITLES = old
        self.assertEqual(len(cases), bench.FOLDS)
        self.assertIn('"today": "2025-01-02"', cases[0]["text"])  # the newest row, so tomorrow's prompt is the same
        case = cases[0]
        self.assertEqual(len(case["truth"]), 2)
        for _, i in case["truth"]:
            self.assertNotIn(f"Show {i}", case["text"])
        named = [{"title": f"Show {i}", "type": "tv"} for i in range(1, 11)]
        tmdb = FakeTmdb()
        tmdb.get = lambda path, ttl_days=7, **q: {"results": [dict(tmdb.show(int(q["query"].split()[-1])))]}
        s = bench.score_candidates(tmdb, case, {"titles": named})
        self.assertEqual((s["named"], s["hits"], s["wasted"]), (10, 2, 6))  # 8 watched, 2 of them hidden


if __name__ == "__main__":
    unittest.main()
