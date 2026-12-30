# LLM watch recommender

[![Tests](https://github.com/DonnyWeijers/llm-watch-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/DonnyWeijers/llm-watch-recommender/actions/workflows/tests.yml)

Series and film recommendations from your own viewing history (Netflix, Prime and others). A transparent score on TMDB data
ranks the titles; an LLM adds suggestions of its own and writes one line about why each title fits. Python, one dependency.

| File | What it does |
|---|---|
| `recommender/recommend.py` | History to taste profile, candidates, score, rows and a page per user |
| `recommender/evaluate.py` | Backtest: replay the history at an earlier date, score what was watched afterwards |
| `recommender/bench_models.py` | Compare LLMs and reasoning efforts on your own history |
| `recommender/netflix_import.py` | Thumbs and abandoned titles from a Netflix data request |

## Run it

```sh
pip install -r requirements.txt
cp .env.example .env                        # TMDB_API_KEY; optional OPENROUTER_KEY_FILE
mkdir -p history/alice                      # exports: netflix-history.csv, prime-history.csv, ...
python3 recommender/recommend.py alice      # -> data/alice/index.html, recommendations.json, unmatched.txt
python3 recommender/evaluate.py             # backtest everyone in history/, no LLM calls
python3 recommender/bench_models.py --dry-run   # what a model comparison would call; without the flag it costs money
python3 -m unittest discover tests          # no keys or network needed
```

The top of `recommend.py` lists the CSV formats. Without an OpenRouter key the page works too, with "Because you watched".

| Setting | Default | |
|---|---|---|
| `REGION`, `TMDB_LANGUAGE`, `REASON_LANGS` | `NL`, `en-US`, `en` | `REASON_LANGS=nl,en` gives two reasons per title |
| `REC_LLM_MODEL`, `REC_LLM_EFFORT` | GPT-6.2 Sol, low | writes the reasons |
| `REC_CAND_MODEL`, `REC_CAND_EFFORT` | GPT-6.2 Sol, low | names titles |
| `REC_AI_CANDIDATES`, `REC_AI_TITLES` | `1`, `60` | the LLM's own suggestions: on or off, and how many |

Per user, `history/<user>/prefs.json` holds `exclude` (anime, animation, kids) and `persona` for the prompts, and
`overrides.csv` (`Title,tmdb`) fixes a wrong match with `tv:<id>`, `movie:<id>` or `skip`.

**Privacy:** the history stays on your machine. Titles go to TMDB and the LLM. Never commit `history/` or `data/`.

## How it works

![How it works](diagrams/flow.svg)

1. **Weights.** A series weighs `1 + log2(1 + episodes)`, at most 6; a film 2 to 4. Thumbs, lists and finished series add to
   it. Thumbs down and titles abandoned within minutes weigh 0 and never come back. A weight halves every 3 years.
2. **Candidates** from eight sources: TMDB's similar titles, distinctive keywords, the user's streaming services, creators and
   lead actors, films in their genres, trending, true crime and local titles if they watch those, and the LLM.
3. **Score** = 0.4 how many of their titles point to it + 0.35 taste + 0.15 rating + 0.1 newness.
4. **Rows.** The score fills them. The LLM's suggestions also get a row in the LLM's own order, because niche titles have too
   few keywords and votes to score well.
5. **Rotation.** A title shown in 3 runs and not watched is off the page for 6 weeks.

`build()` takes extra signals (plays from a media server, requests, buttons on the page) next to the exports.

## What we learned from real use

Seven people had a weekly page for 12 weeks (October to December 2026). We compared it with what they requested or played.

| Row | Used |
|---|---|
| Their own watchlist | 11 of 64 |
| Continue watching | 7 of 63 |
| Top 10 of the week | 2 of 313 |
| New in the library | 1 of 163 |
| All personal suggestions | 1 of 1,198 |

A tip counts as used when they requested or played it afterwards, and had not chosen it before. In the first two rows, which hold
their own titles, a later play counts. Viewing on streaming services is not in there, so these are lower bounds.

- **The candidates were the problem.** Of 47 titles people chose themselves, 10 were candidates and 1 was in the top 12 of a row.
- **A vote limit hid what they wanted.** 21 of the 47 had under 25 votes on TMDB, many of them documentaries and reality
  series, and the code dropped those. Without the limit the backtest finds exactly as much.
- **The page stood still.** One user saw 55 different suggestions in 13 weeks; 22 of them stayed for 6 weeks or more. Hence
  the rotation.

## Backtest

`evaluate.py` cuts the history at the dates by which 75 % and 85 % was watched and scores the ranking against what came after.
Results for three users, December 2026:

| User | Watched after the cut | Hits in the top 12 | Most popular titles | Share that was a candidate |
|---|---|---|---|---|
| A, about 6,900 views | 208 and 144 | **3.5 (29 %)** | 0 | 15 % |
| B, about 1,450 views | 73 and 48 | 1 (8 %) | 0 | 17 % |
| C, about 100 views | 13 and 12 | 0 | 0 | 32 % |

With a long history the score works; popularity finds nothing. For B and C the numbers are too small to say much. In October
an LLM that picked the rows itself did worse for user A (12 %) than the score (38 %), so it only explains.

## Which model

Since 30 December 2026 GPT-6.2 Sol at low effort does both jobs. It is the better model in the benchmark of my
[subtitle translation](https://github.com/DonnyWeijers/llm-subtitle-translation#benchmark). It was not tested on recommendations. For 7 people I expect about 1.40 euro a month; GPT-6 Luna with DeepSeek V4.1 Flash cost 0.15.

The October comparison on recommendations, 4 runs per model, counted titles an LLM named that were watched after the cut:

| Model | Hits | Euro per call |
|---|---|---|
| GPT-6 Sol, max effort | 14 | 0.031 |
| Claude Opus 5.5 | 12 | 0.026 |
| DeepSeek V4.1 Flash, high | 10 | 0.003 |
| GPT-6 Luna, medium | 8 to 10 | 0.0007 |

The same model varied by 2 to 5 hits between runs, so this table can't separate them. `bench_models.py` has a sharper test: it
hides 30 % of what a user watched, shows the model the rest and counts the hidden titles it names. On the same three users that
gives 678 titles to find. It also reports niche hits, wasted suggestions, picks and, with a blind judge, the reasons. I have not
run it with paid models yet.

A model may know which older titles became popular later, so compare models with each other and not with the TMDB sources.

## License

MIT. Data and images: [TMDB](https://www.themoviedb.org/) (this product uses the TMDB API but is not endorsed or certified by
TMDB).
