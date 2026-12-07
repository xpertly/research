# Methodology

## Design

A **2 × 2 within-topic factorial experiment** (length: short vs. long × branding: unbranded vs. branded) across **15 B2B buyer topics** (60 prompts total).

| Factor | Levels | Example (Topic 3) |
|---|---|---|
| Unbranded short | 6–9 words, generic category term | `alert when EDR agent goes offline or is uninstalled` |
| Unbranded long | 15–36 words, adds entities & constraints | `How can we get automated alerts to a team channel when a user's device stops checking in or when the EDR agent is uninstalled or goes offline?` |
| Branded short | 5–11 words, names 1–3 vendors | `alert when CrowdStrike agent goes offline or is uninstalled` |
| Branded long | 17–39 words, same long prompt + vendor(s) | `How can we get automated alerts to a team channel when a user's device stops checking in or when the CrowdStrike agent is uninstalled or goes offline?` |

### Topic selection & rounds

Prompts come from a 24-topic B2B pool (`data/prompts_full_pool.csv`) derived from buyer questions on LinkedIn, Reddit, and sales call transcripts (plus 3 topics — #9, #12, #23 — written in the same style). Short versions were drafted by an LLM from the long versions.

- **Round 1 (pilot, Nov 19, 2026):** 5 topics (#2, #3, #13, #17, #24) × 4 conditions × 15 runs = 300 runs. These 5 topics were chosen because they searched reliably in an earlier exploratory test.
- **Round 2 (replication, Nov 20, 2026):** 10 topics (#4, #5, #6, #9, #12, #15, #16, #19, #21, #23) drawn at random from the remaining pool × 4 conditions × 10 runs = 400 runs.
- **Total:** 700 runs collected; **696 valid** after excluding 4 failed calls (2 network timeouts, 2 responses flagged `is_truncated` by SearchApi). All 696 valid runs executed in ChatGPT `instant` mode.

### Pre-specified hypotheses

- **Nov 18, 2026 (before Round 1):**
  - **H1:** Unbranded long prompts produce more fan-out queries than unbranded short prompts. *(Supported)*
  - **H1b:** Unbranded long prompts have lower citation overlap than unbranded short prompts. *(Not supported)*
  - **H2:** Branded long and short prompts generate similar fan-out queries (query overlap gap near 0). *(Not supported)*
  - **H2b:** Branded short prompts have higher citation overlap than branded long prompts. *(Not supported)*
- **Nov 20, 2026 (after Round 1, before Round 2):**
  - **H2c:** Branded prompts produce smaller fan-out and a narrower range of cited domains than unbranded prompts, regardless of length. *(Fan-out: reversed at both lengths; citation breadth: supported on long prompts only)*

## Collection protocol

All runs were collected with `scripts/citation_extractor.py` via SearchApi.io (`engine=chatgpt`):

- **Constants:** US English (`country=us`), fresh conversation per run, search left to ChatGPT (`web_search` not forced), 2s delay between calls.
- **Randomization:** All prompt × repetition jobs within a round were shuffled into a single batch so time-of-day effects do not confound conditions.
- **Field mapping:**
  - Fan-out queries: `search_queries`
  - Searched URLs: `web_results` (+ any URLs in the saved page's source list)
  - Trimmed source list: links tagged `utm_source=chatgpt.com` in SearchApi's saved page (`html_url`), plus `reference_links`
  - Inline text citations: `citations` resolved through `reference_links` (recorded under `TEXT CITATIONS`)
  - Other inline links (`LINKS IN ANSWER`, `IMAGE SOURCES`, `CARD WEBSITES`, `CARD DIRECTIONS`, `CARD DATA SOURCES`) are preserved in `data/runs.csv` but **excluded** from the cited-domain metrics below.

## Metrics & statistical analysis

All statistical comparisons are **matched pairs across topics**: each topic contributes one prompt-level summary per condition, so Round 1 (15 runs/prompt) and Round 2 (10 runs/prompt) topics receive equal weight. Confidence intervals (95%) and two-sided p-values use a **one-sample Student's *t*-test** on the per-topic differences (`df = n - 1`).

1. **Domain normalization:** Lowercased hostname with leading `www.` stripped; subdomains count as distinct sites (e.g., `learn.microsoft.com` ≠ `techcommunity.microsoft.com`).
2. **Fan-out queries per run:** Mean number of `search_queries` lines per run for a prompt (runs that did not search count as `0`), then averaged across topics.
3. **Runs that searched:** Share of valid runs with ≥ 1 fan-out query (reported as pooled run share in condition summaries and per-topic mean difference in Test 3).
4. **Cited domains per run:** Mean count of distinct `TEXT CITATIONS` domains per run for a prompt (runs with no citations count as `0`), then averaged across topics.
5. **Distinct cited domains per run:** Total unique `TEXT CITATIONS` domains seen across all valid runs of a prompt divided by the prompt's valid run count, then averaged across topics.
6. **Citation overlap:** Mean pairwise Jaccard similarity of `TEXT CITATIONS` domain sets across all pairs of **searched** runs of a prompt (requires ≥ 2 searched runs; `n = 7` for short unbranded, `n = 14` for short branded; `J(∅, ∅) = 1.0`).
7. **Query overlap gap (Test 2):** For each searched run, take the set of lowercased alphanumeric tokens (`[a-z0-9]+`) across its fan-out queries after removing common English stopwords (`STOPWORDS` in `scripts/analyze.py`). For each topic:
   - `across` = mean pairwise Jaccard across all `(long, short)` searched run pairs.
   - `baseline` = mean of `(within-long Jaccard, within-short Jaccard)` (uses within-long alone if a condition has < 2 searched runs).
   - `gap = across - baseline` (`0` means long and short search as similarly as repeat runs of the same prompt; negative means they search for different things).

## Caveats

- **Single engine & locale:** ChatGPT `instant` mode via SearchApi.io, US English only, B2B software/IT/sustainability topics.
- **Length and detail co-vary:** Long prompts add entities and constraints, not filler words, so the study does not isolate word count from added specificity.
- **Synthetic short prompts:** Short prompts were LLM-condensed from real long buyer questions rather than sampled from query logs.
- **Well-known brands & own-domain share:** Named vendors are mostly category leaders, and this analysis does not separate citations to the named vendor's own domain from third-party sites.
- **Pilot selection:** Round 1's 5 topics were selected for reliable search behavior; Round 2's 10 topics were randomly sampled and replicate the main effects independently.
