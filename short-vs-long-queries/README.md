# Short vs. Long Queries in ChatGPT Search

Code, prompts, raw run data, and reproduction scripts for Rocksalt's study:
**[Short vs. long queries: how the way buyers ask changes what ChatGPT searches and cites](https://www.rocksalt.ai/research/short-vs.-long-queries-how-the-way-buyers-ask-changes-what-chatgpt-searches-and-cites)**.

We tested 15 B2B buyer topics in 4 matched versions (short/long × unbranded/branded) across **700 ChatGPT runs** (696 valid, 4 excluded) on Nov 19–20, 2026.

## Key results

| Metric | Short, unbranded | Long, unbranded | Short, branded | Long, branded |
|---|---:|---:|---:|---:|
| Runs that searched the web | 53% (92/175) | 96% (167/174) | 91% (159/174) | 100% (173/173) |
| Searches per answer | 0.76 | 2.30 | 1.41 | 2.71 |
| Sites cited per answer | 1.15 | 3.99 | 1.78 | 3.01 |
| Distinct cited domains / run | 0.41 | 1.32 | 0.40 | 0.69 |
| Citation overlap between runs | 0.40 (7 topics) | 0.32 | 0.57 (14 topics) | 0.58 |

- **Long vs. short (unbranded):** +1.54 searches/run (95% CI 0.79 to 2.29, p < 0.001, 14/15 topics) and +2.83 cited domains/run.
- **Long vs. short (branded):** +1.30 searches/run (95% CI 0.84 to 1.76, p < 0.001, 14/15 topics); search word overlap across lengths is 0.24–0.25 lower than repeat runs of the same prompt (15/15 topics).
- **Branded vs. unbranded:** Branded prompts searched *more* at both lengths (+0.65 short, +0.41 long), and on long prompts drew on roughly half as many distinct domains/run (0.69 vs. 1.32) with much higher citation overlap (0.58 vs. 0.32, 14/15 topics).

Full reproduced tables are in [`results/summary.md`](results/summary.md) and [`results/per_topic.csv`](results/per_topic.csv).

## Verify the results

Python 3.9+, standard library only (no `pip install` needed):

```bash
# Recompute every table, CI, and p-value from data/runs.csv
python3 scripts/analyze.py

# Assert all 33 published figures match within rounding tolerance
python3 scripts/analyze.py --verify
```

## Replicate the collection

Runs were collected with `scripts/citation_extractor.py` against ChatGPT via [SearchApi.io](https://www.searchapi.io/) (`engine=chatgpt`, `country=us`, search left to ChatGPT).

```bash
cp .env.example .env   # add SEARCHAPI_API_KEY
python3 scripts/citation_extractor.py --db replication.sqlite run \
  --prompts data/prompts.csv --runs 10
python3 scripts/citation_extractor.py --db replication.sqlite export \
  --out-dir out/
```

The script also supports parsing manually captured `chatgpt.com` JSON/HAR exports (`parse`) and running against the OpenAI Responses API (`--provider openai`).

## Repository layout

| Path | Contents |
|---|---|
| `METHODOLOGY.md` | Experimental design, hypotheses, metric definitions, and caveats |
| `data/prompts.csv` | All 60 study prompts (15 topics × 4 versions), runnable directly with `citation_extractor.py` |
| `data/prompts_full_pool.csv` | All 24 candidate topics (shows the 5 pilot + 10 randomly sampled topics) |
| `data/runs.csv` | Raw data for all 700 runs (fan-out queries, searched/trimmed URLs, inline citations, cards, status) |
| `scripts/citation_extractor.py` | Data collection and export tool used in the study |
| `scripts/analyze.py` | Zero-dependency analysis and verification script |
| `results/summary.md` | Reproduced summary tables |
| `results/per_topic.csv` | Per-topic metrics for all 15 topics × 4 conditions |

## Attribution & disclosure

Study designed and run by Danny Gu (Rocksalt research intern) and reviewed by Arjun Moorthy. Rocksalt builds AEO software. Code is MIT-licensed; data and documentation are CC BY 4.0 (see [`LICENSE`](../LICENSE)).
