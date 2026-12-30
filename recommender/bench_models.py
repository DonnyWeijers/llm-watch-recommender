#!/usr/bin/env python3
"""Which LLM for which job? Compares models and reasoning efforts on your own history. Costs real money (OpenRouter).

Jobs (JOBS, default all three):
  candidates  the model names titles from the taste profile. Two tests:
                hidden  30 % of what the user watched is left out (FOLDS times); hits = hidden titles it names
                time    history up to the 75 % / 85 % date (as evaluate.py); hits = titles watched after it
              "niche" = hits with under 1,000 votes on TMDB. "wasted" = names nothing: not on TMDB or seen already.
  pick        the model picks the rows from the scored candidates: hits in the interleaved top 12 (time split)
  reasons     one line per title: share covered, over 90 characters; JUDGE scores them blind, 0-100
A model may know which older titles became hits later, so compare models with each other, not with the TMDB sources.
Hits are counts: +- is their square root. Differences inside it are noise.

Usage: [USERS="alice bob"] [CONFIGS="openai/gpt-6-luna@medium,openai/gpt-6.2-sol@low"] python3 bench_models.py [--dry-run]
BUDGET (USD, default 3) stops the run. Answers are kept in data/bench/ (they hold titles: never commit them), so a
second run pays only for what is new. Results without titles: data/bench/results-<date>.json.
Give it a key with its own monthly cap (OPENROUTER_KEY_FILE), so a benchmark can't stop the weekly run.
"""
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("ev", Path(__file__).resolve().parent / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
rec = ev.rec

CONFIGS = os.environ.get("CONFIGS", "openai/gpt-6-luna@medium,deepseek/deepseek-v4.1-flash@high,openai/gpt-6.1-terra@low,"
                                    "openai/gpt-6.2-sol@low").split(",")
JOBS = os.environ.get("JOBS", "candidates pick reasons").split()
JUDGE = os.environ.get("JUDGE", "anthropic/claude-sonnet-5.6@low")
BUDGET = float(os.environ.get("BUDGET", 3))
FOLDS = int(os.environ.get("FOLDS", 2))
HIDE, MIN_TITLES = 0.3, 20
SPENT, LOCK = [0.0], threading.Lock()


def replay(tmdb, hist, cut=None):
    """build() without LLM candidates on the history before <cut>. None: all of it, watchlists left out, on the date of its
    newest row. A fixed date keeps the prompt the same tomorrow, so the kept answers stay valid until a new export."""
    rec.NOW, rec.AI_CANDIDATES = cut or max(ev.dates_in(hist), default=dt.date.today()), False
    with tempfile.TemporaryDirectory() as tmp:
        ev.filtered_copy(hist, cut or dt.date.max, Path(tmp))
        truth = ev.truth_for(tmdb, hist, rec.read_history(Path(tmp))) if cut else set()
        return rec.build(tmdb, Path(tmp)), truth


def hidden_cases(who, res):
    """Leave out a random 30 % of the watched titles, FOLDS times."""
    watched = sorted((a for a in res["pos"] if "watched" in a["item"]["kinds"]), key=lambda a: (a["kind"], a["id"]))
    for fold in range(FOLDS if len(watched) >= MIN_TITLES else 0):
        out = {rec.key_of(a) for a in random.Random(f"{who} {fold}").sample(watched, round(len(watched) * HIDE))}
        yield candidate_case(who, "hidden", f"{fold}", [a for a in res["pos"] if rec.key_of(a) not in out], res, out)


def candidate_case(who, test, label, pos, res, truth):
    truth = truth - {rec.key_of(a) for a in pos}  # the same title under another spelling is in the prompt
    return {"job": "candidates", "who": who, "test": test, "label": label, "now": rec.NOW, "truth": truth,
            "seen": {rec.key_of(a) for a in pos} | (res["seen"] - truth),
            "text": rec.taste_prompt(pos, res["neg"], res["prefs"])}


def cases_for(tmdb, who):
    hist, out = rec.HIST / who, []
    res, _ = replay(tmdb, hist)
    if "candidates" in JOBS:
        out += hidden_cases(who, res)
    if "reasons" in JOBS and res["pos"]:
        rows = {n: lst[:rec.PER_ROW] for n, lst in rec.row_lists(res).items() if lst}
        out.append({"job": "reasons", "who": who, "test": "reasons", "rows": rows, "now": rec.NOW,
                    "watched": res["profile"]["top_titles"], "text": rec.rows_prompt(res["profile"], rows)})
    for cut in ev.cutoffs_for(hist) if {"candidates", "pick"} & set(JOBS) else ():
        res, truth = replay(tmdb, hist, cut)
        if "candidates" in JOBS and truth:
            out.append(candidate_case(who, "time", f"{cut}", res["pos"], res, truth))
        if "pick" in JOBS and truth:
            rows = rec.row_lists(res)
            out.append({"job": "pick", "who": who, "test": "pick", "rows": rows, "truth": truth, "now": cut,
                        "text": rec.rows_prompt(res["profile"], rows, reasons_only=False)})
    return out


def ask(config, text):
    """The answer from data/bench/ or from the model. None: over budget or failed."""
    f = rec.DATA / "bench" / (hashlib.sha256(f"{config}\n{text}".encode()).hexdigest()[:24] + ".json")
    if f.exists():
        return json.loads(f.read_text())
    with LOCK:
        if SPENT[0] >= BUDGET:
            return None
    model, _, effort = config.partition("@")
    try:
        answer, usd = rec.ask(text, model, effort)
    except Exception as e:  # noqa: BLE001 - one failed call must not lose the others
        rec.log(f"{config}: {type(e).__name__} {str(e)[:150]}")
        with LOCK:
            SPENT[0] += getattr(e, "usd", 0)
        return None
    with LOCK:
        SPENT[0] += usd
    got = {"answer": answer, "usd": usd}
    f.write_text(json.dumps(got, ensure_ascii=False))
    return got


def score_candidates(tmdb, case, answer):
    rec.NOW = case["now"]
    found = {(k, x["id"]): x for k, x in rec.resolve_all(tmdb, answer)}
    new = [k for k in found if k not in case["seen"]]
    hits = [k for k in new if k in case["truth"]]
    named = len(rec.titles_in(answer))
    return {"named": named, "wasted": named - len(new), "hits": len(hits), "hits12": len(set(new[:12]) & case["truth"]),
            "niche": sum((found[k].get("vote_count") or 0) < 1000 for k in hits)}


def score_reasons(case, answer):
    want = {(n, s["id"]) for n, lst in case["rows"].items() for s in lst}
    got = {(n, x["id"]): [x.get(f"reason_{lang}") or "" for lang in rec.REASON_LANGS]
           for n, lst in rec.clean_rows(answer).items() for x in lst if (n, x["id"]) in want}
    texts = [t for ts in got.values() for t in ts if t]
    return {"cover": sum(all(ts) for ts in got.values()) / max(len(want), 1),
            "too_long": sum(len(t) > 90 for t in texts) / max(len(texts), 1)}, got


def judge(case, reasons):
    """All configs' reasons for the same 12 titles, in random order and without names -> {config: 0-100}."""
    rnd = random.Random(case["who"])
    titles = rnd.sample([(n, s) for n, lst in case["rows"].items() for s in lst], min(12, sum(map(len, case["rows"].values()))))
    names = sorted(reasons)
    rnd.shuffle(names)
    text = json.dumps({
        "task": "Someone gets film and series suggestions, each with a one-line reason. Several writers wrote reasons for the "
                "same titles. Score each writer 0-100: is it specific to this title and this viewer, true to the facts "
                "given, and natural language that makes them want to watch? Generic praise and invented facts score low. "
                'Answer as JSON: {"scores": {"A": 0}}.',
        "watched": case["watched"],
        "titles": [{"title": s["title"], "overview": s["overview"][:200], "because_they_watched": list(s["because_all"])[:3],
                    "reasons": {chr(65 + i): reasons[c].get((n, s["id"]), []) for i, c in enumerate(names)}}
                   for n, s in titles]}, ensure_ascii=False)
    got = ask(JUDGE, text)
    scores = (got or {}).get("answer", {}).get("scores")
    scores = scores if isinstance(scores, dict) else {}
    return {c: scores[chr(65 + i)] for i, c in enumerate(names) if isinstance(scores.get(chr(65 + i)), (int, float))}


def run(tmdb, cases, configs):
    """-> {config: {test: summary}}, only over the cases every config answered. A config that fails much more often than the
    best one is left out; when BUDGET ran out all of them miss the same cases, and the rest still counts."""
    (rec.DATA / "bench").mkdir(parents=True, exist_ok=True)
    jobs = [(c, case) for case in cases for c in configs]
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip([(c, id(case)) for c, case in jobs], pool.map(lambda j: ask(j[0], j[1]["text"]), jobs)))
    answered = {c: sum(got[(c, id(case))] is not None for case in cases) for c in configs}
    for c in [c for c in configs if answered[c] < max(0.8 * max(answered.values()), 1)]:
        print(f"left out: {c} answered {answered[c]} of {len(cases)}")
        configs = [x for x in configs if x != c]
    out = {c: {} for c in configs}
    for test in dict.fromkeys(case["test"] for case in cases):
        mine = [case for case in cases if case["test"] == test]
        full = [case for case in mine if all(got[(c, id(case))] for c in configs)]
        judged = {c: [] for c in configs}
        for c in configs:
            rows, answers = [], [(case, got[(c, id(case))]["answer"]) for case in full]
            for case, answer in answers:
                if case["job"] == "candidates":
                    rows.append(score_candidates(tmdb, case, answer))
                elif case["job"] == "pick":
                    rows.append({"hits12": len(set(ev.picks_ranking(case["rows"], rec.clean_rows(answer))[:12]) & case["truth"])})
                else:
                    row, case.setdefault("texts", {})[c] = score_reasons(case, answer)
                    rows.append(row)
            mean = test == "reasons"
            out[c][test] = {"cases": len(full), "of": len(mine), **{k: round((statistics.mean if mean else sum)(r[k] for r in rows), 3)
                                                                    for k in (rows[0] if rows else ())},
                            "usd_per_call": round(statistics.mean(got[(c, id(x))]["usd"] for x in full), 5) if full else None}
        for case in full if test == "reasons" and JUDGE else ():
            for c, n in judge(case, case["texts"]).items():
                judged[c].append(n)
        for c, n in judged.items():
            if n:
                out[c][test]["judge"] = round(statistics.mean(n), 1)
    return out


def report(results):
    for test in dict.fromkeys(t for r in results.values() for t in r):
        rows = [(c, r[test]) for c, r in results.items() if r[test]["cases"]]
        any_row = next(iter(results.values()))[test]
        print(f"\n{test}: {any_row['cases']} of {any_row['of']} cases answered by every model")
        for c, r in sorted(rows, key=lambda x: -(x[1].get("hits", x[1].get("hits12", x[1].get("judge", 0))))):
            eur = r["usd_per_call"] * rec.EUR_PER_USD
            if "hits" in r:
                txt = f"hits {r['hits']:3} +-{math.sqrt(r['hits']):.0f}, first 12: {r['hits12']:2}, niche {r['niche']:2}, wasted {r['wasted'] / max(r['named'], 1):.0%}"
            elif "hits12" in r:
                txt = f"hits in the top 12: {r['hits12']}"
            else:
                txt = f"judge {r.get('judge', '-')}, covered {r['cover']:.0%}, over 90 characters {r['too_long']:.0%}"
            print(f"  {c:44} {txt}, EUR {eur:.4f} per call")


def main():
    rec.load_env()
    tmdb = rec.Tmdb(os.environ["TMDB_API_KEY"])
    users = os.environ.get("USERS", "").split() or sorted(d.name for d in rec.HIST.iterdir() if d.is_dir())
    try:
        cases = [case for who in users for case in cases_for(tmdb, who)]
        main_run(tmdb, cases)
    finally:
        tmdb.save()


def main_run(tmdb, cases):
    n = {t: sum(c["test"] == t for c in cases) for t in dict.fromkeys(c["test"] for c in cases)}
    print(f"{len(cases)} cases {n} x {len(CONFIGS)} models = {len(cases) * len(CONFIGS)} calls, "
          f"{sum(len(c['text']) for c in cases) // 4:,} tokens in per model, budget ${BUDGET}")
    if "--dry-run" in sys.argv:
        return
    results = run(tmdb, cases, CONFIGS)
    if not results:
        raise SystemExit("no model answered enough calls: check the key, its cap and BUDGET")
    report(results)
    f = rec.DATA / "bench" / f"results-{dt.date.today()}.json"
    f.write_text(json.dumps({"date": f"{dt.date.today()}", "usd": round(SPENT[0], 4), "cases": n, "results": results}, indent=1))
    print(f"\nspent ${SPENT[0]:.2f} -> {f}")


if __name__ == "__main__":
    main()
