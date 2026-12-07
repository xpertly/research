#!/usr/bin/env python3
"""Reproduce all metrics, tables, CIs, and p-values from data/runs.csv.

Zero external dependencies (Python 3.9+ standard library only).

Usage:
  python3 scripts/analyze.py
  python3 scripts/analyze.py --verify
  python3 scripts/analyze.py --markdown > results/summary.md
  python3 scripts/analyze.py --per-topic results/per_topic.csv
"""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = REPO_ROOT / "data" / "runs.csv"

# Common English filler words excluded when computing fan-out query word overlap.
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "at", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "how", "what", "when", "where", "why", "who", "which", "that", "this",
    "these", "those", "it", "its", "we", "our", "you", "your", "can", "do",
    "does", "vs", "versus",
})

# Two-sided 95% Student's t critical values by degrees of freedom (df = n - 1).
T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
}

CELLS = ["short_unbranded", "long_unbranded", "short_branded", "long_branded"]
CELL_LABELS = {
    "short_unbranded": "Short, unbranded",
    "long_unbranded": "Long, unbranded",
    "short_branded": "Short, branded",
    "long_branded": "Long, branded",
}


# ------------------------------------------------------------------ parsing

def domain_of(url: str) -> str:
    host = urlsplit(url.strip()).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def parse_inline_by_kind(text: str) -> dict[str, list[str]]:
    if not text or text.strip() == "None" or text.startswith("ERROR:"):
        return {}
    out: dict[str, list[str]] = defaultdict(list)
    cur = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([A-Z ]+) \(\d+\)$", line)
        if m:
            cur = m.group(1)
        elif cur and line.startswith(("http://", "https://")):
            out[cur].append(line)
    return dict(out)


def load_runs(path: Path) -> tuple[list[dict], list[dict]]:
    ok_runs, excluded = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] != "OK":
                excluded.append(row)
                continue
            queries = [q.strip() for q in row["fanout"].splitlines() if q.strip()]
            inline = parse_inline_by_kind(row["inline_cited"])
            text_domains = {domain_of(u) for u in inline.get("TEXT CITATIONS", [])}
            branded = row["branded"] == "Yes"
            length = row["length"].lower()
            ok_runs.append({
                "round": int(row["round"]),
                "topic_id": int(row["topic_id"]),
                "topic": row["topic"],
                "branded": branded,
                "length": length,
                "cell": f"{length}_{'branded' if branded else 'unbranded'}",
                "mode": row["mode"],
                "queries": queries,
                "n_queries": len(queries),
                "searched": len(queries) > 0,
                "text_domains": text_domains,
                "run_id": row["run_id"],
            })
    return ok_runs, excluded


# ---------------------------------------------------------------- statistics

def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def jaccard(a: set, b: set, empty_val: float | None = 1.0) -> float | None:
    union = a | b
    if not union:
        return empty_val
    return len(a & b) / len(union)


def _betacf(a: float, b: float, x: float) -> float:
    eps, fpmin = 3e-12, 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def one_sample_t(diffs: list[float]) -> dict:
    """One-sample two-sided t-test and 95% CI on per-topic differences."""
    n = len(diffs)
    m = mean(diffs)
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    t_crit = T_CRIT_95[n - 1]
    t_stat = m / se if se > 0 else float("inf")
    df = n - 1
    p_val = 0.0 if math.isinf(t_stat) else _betai(df / 2.0, 0.5, df / (df + t_stat * t_stat))
    return {
        "n": n,
        "mean": m,
        "ci_low": m - t_crit * se,
        "ci_high": m + t_crit * se,
        "t": t_stat,
        "p": p_val,
        "n_pos": sum(d > 0 for d in diffs),
        "n_neg": sum(d < 0 for d in diffs),
    }


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


# ------------------------------------------------------------------ metrics

def query_words(run: dict, stopwords: frozenset[str] = STOPWORDS) -> set[str]:
    return {
        w
        for q in run["queries"]
        for w in re.findall(r"[a-z0-9]+", q.lower())
        if w not in stopwords
    }


def citation_overlap(run_list: list[dict], empty_val: float | None = 1.0) -> float | None:
    """Mean pairwise Jaccard of text-cited domains across searched runs of one prompt."""
    sets = [r["text_domains"] for r in run_list if r["searched"]]
    if len(sets) < 2:
        return None
    vals = [j for a, b in combinations(sets, 2) if (j := jaccard(a, b, empty_val)) is not None]
    return mean(vals) if vals else None


def distinct_domains_per_run(run_list: list[dict]) -> float:
    all_doms = set().union(*(r["text_domains"] for r in run_list))
    return len(all_doms) / len(run_list)


def query_overlap_gap(
    long_runs: list[dict],
    short_runs: list[dict],
    stopwords: frozenset[str] = STOPWORDS,
) -> tuple[float, float, float, bool]:
    """Return (across_overlap, within_baseline, gap, has_both_within) for one topic."""
    ls = [query_words(r, stopwords) for r in long_runs if r["searched"]]
    ss = [query_words(r, stopwords) for r in short_runs if r["searched"]]
    across = mean([jaccard(a, b, 1.0) for a, b in product(ls, ss)])
    within_l = [jaccard(a, b, 1.0) for a, b in combinations(ls, 2)]
    within_s = [jaccard(a, b, 1.0) for a, b in combinations(ss, 2)]
    parts = []
    if within_l:
        parts.append(mean(within_l))
    if within_s:
        parts.append(mean(within_s))
    baseline = mean(parts)
    return across, baseline, across - baseline, bool(within_l and within_s)


def compute_all(ok_runs: list[dict]) -> dict:
    by_cell = defaultdict(list)
    by_tc = defaultdict(list)
    topic_meta = {}
    for r in ok_runs:
        by_cell[r["cell"]].append(r)
        by_tc[(r["topic_id"], r["cell"])].append(r)
        topic_meta[r["topic_id"]] = (r["round"], r["topic"])
    topics = sorted(topic_meta)

    def tc_mean(t: int, cell: str, fn) -> float:
        xs = by_tc[(t, cell)]
        return mean([fn(x) for x in xs])

    # Cell-level summary
    overview = {}
    for cell in CELLS:
        xs = by_cell[cell]
        n_searched = sum(1 for x in xs if x["searched"])
        ovs = [citation_overlap(by_tc[(t, cell)], 1.0) for t in topics]
        ovs_valid = [v for v in ovs if v is not None]
        overview[cell] = {
            "runs": len(xs),
            "searched_runs": n_searched,
            "searched_pct_pooled": 100.0 * n_searched / len(xs),
            "searched_pct_per_topic": 100.0 * mean([tc_mean(t, cell, lambda x: 1.0 if x["searched"] else 0.0) for t in topics]),
            "fanout": mean([tc_mean(t, cell, lambda x: x["n_queries"]) for t in topics]),
            "cited_domains": mean([tc_mean(t, cell, lambda x: len(x["text_domains"])) for t in topics]),
            "distinct_per_run": mean([distinct_domains_per_run(by_tc[(t, cell)]) for t in topics]),
            "cit_overlap": mean(ovs_valid),
            "cit_overlap_n": len(ovs_valid),
        }

    # Test 1: Long vs. short unbranded
    t1_fanout = one_sample_t([tc_mean(t, "long_unbranded", lambda x: x["n_queries"]) - tc_mean(t, "short_unbranded", lambda x: x["n_queries"]) for t in topics])
    t1_cited = one_sample_t([tc_mean(t, "long_unbranded", lambda x: len(x["text_domains"])) - tc_mean(t, "short_unbranded", lambda x: len(x["text_domains"])) for t in topics])
    t1_ov_pairs = [
        (citation_overlap(by_tc[(t, "long_unbranded")], 1.0), citation_overlap(by_tc[(t, "short_unbranded")], 1.0))
        for t in topics
    ]
    t1_ov_pairs = [(l, s) for l, s in t1_ov_pairs if l is not None and s is not None]
    t1_ov = one_sample_t([l - s for l, s in t1_ov_pairs])
    t1_ov["long_mean"] = mean([l for l, _ in t1_ov_pairs])
    t1_ov["short_mean"] = mean([s for _, s in t1_ov_pairs])

    # Searched-only fan-out check for Test 1
    lu_searched_q = [x["n_queries"] for x in by_cell["long_unbranded"] if x["searched"]]
    su_searched_q = [x["n_queries"] for x in by_cell["short_unbranded"] if x["searched"]]
    t1_both_searched = [
        (
            mean([x["n_queries"] for x in by_tc[(t, "long_unbranded")] if x["searched"]]),
            mean([x["n_queries"] for x in by_tc[(t, "short_unbranded")] if x["searched"]]),
        )
        for t in topics
        if any(x["searched"] for x in by_tc[(t, "short_unbranded")])
    ]

    # Test 2: Long vs. short branded
    qog_rows = [query_overlap_gap(by_tc[(t, "long_branded")], by_tc[(t, "short_branded")]) for t in topics]
    t2_qog = one_sample_t([g for _, _, g, _ in qog_rows])
    t2_qog["across_mean"] = mean([a for a, _, _, _ in qog_rows])
    t2_qog["baseline_mean"] = mean([b for _, b, _, _ in qog_rows])

    t2_fanout = one_sample_t([tc_mean(t, "long_branded", lambda x: x["n_queries"]) - tc_mean(t, "short_branded", lambda x: x["n_queries"]) for t in topics])
    t2_cited = one_sample_t([tc_mean(t, "long_branded", lambda x: len(x["text_domains"])) - tc_mean(t, "short_branded", lambda x: len(x["text_domains"])) for t in topics])
    t2_ov_pairs = [
        (citation_overlap(by_tc[(t, "short_branded")], 1.0), citation_overlap(by_tc[(t, "long_branded")], 1.0))
        for t in topics
    ]
    t2_ov_pairs = [(s, l) for s, l in t2_ov_pairs if s is not None and l is not None]
    t2_ov = one_sample_t([s - l for s, l in t2_ov_pairs])

    # Test 3: Branded vs. unbranded
    t3_fanout_short = one_sample_t([tc_mean(t, "short_branded", lambda x: x["n_queries"]) - tc_mean(t, "short_unbranded", lambda x: x["n_queries"]) for t in topics])
    t3_fanout_long = one_sample_t([tc_mean(t, "long_branded", lambda x: x["n_queries"]) - tc_mean(t, "long_unbranded", lambda x: x["n_queries"]) for t in topics])
    t3_fanout_both = one_sample_t([
        0.5 * (tc_mean(t, "short_branded", lambda x: x["n_queries"]) + tc_mean(t, "long_branded", lambda x: x["n_queries"]))
        - 0.5 * (tc_mean(t, "short_unbranded", lambda x: x["n_queries"]) + tc_mean(t, "long_unbranded", lambda x: x["n_queries"]))
        for t in topics
    ])
    t3_sr_short = one_sample_t([
        100.0 * (tc_mean(t, "short_branded", lambda x: 1.0 if x["searched"] else 0.0) - tc_mean(t, "short_unbranded", lambda x: 1.0 if x["searched"] else 0.0))
        for t in topics
    ])
    t3_sr_long = one_sample_t([
        100.0 * (tc_mean(t, "long_branded", lambda x: 1.0 if x["searched"] else 0.0) - tc_mean(t, "long_unbranded", lambda x: 1.0 if x["searched"] else 0.0))
        for t in topics
    ])
    t3_dist_short = one_sample_t([distinct_domains_per_run(by_tc[(t, "short_branded")]) - distinct_domains_per_run(by_tc[(t, "short_unbranded")]) for t in topics])
    t3_dist_long = one_sample_t([distinct_domains_per_run(by_tc[(t, "long_branded")]) - distinct_domains_per_run(by_tc[(t, "long_unbranded")]) for t in topics])
    t3_ov_long = one_sample_t([citation_overlap(by_tc[(t, "long_branded")], 1.0) - citation_overlap(by_tc[(t, "long_unbranded")], 1.0) for t in topics])
    t3_ov_short_pairs = [
        (citation_overlap(by_tc[(t, "short_branded")], 1.0), citation_overlap(by_tc[(t, "short_unbranded")], 1.0))
        for t in topics
    ]
    t3_ov_short = one_sample_t([b - u for b, u in t3_ov_short_pairs if b is not None and u is not None])

    # Per-topic table
    per_topic = []
    for t in topics:
        rnd, name = topic_meta[t]
        ac, ba, gap, has_both = query_overlap_gap(by_tc[(t, "long_branded")], by_tc[(t, "short_branded")])
        row = {"topic_id": t, "round": rnd, "topic": name}
        for cell in CELLS:
            xs = by_tc[(t, cell)]
            ov = citation_overlap(xs, 1.0)
            row[f"{cell}_runs"] = len(xs)
            row[f"{cell}_searched"] = sum(1 for x in xs if x["searched"])
            row[f"{cell}_fanout"] = round(mean([x["n_queries"] for x in xs]), 3)
            row[f"{cell}_cited_domains"] = round(mean([len(x["text_domains"]) for x in xs]), 3)
            row[f"{cell}_distinct_per_run"] = round(distinct_domains_per_run(xs), 3)
            row[f"{cell}_cit_overlap"] = "" if ov is None else round(ov, 3)
        row["branded_qog_across"] = round(ac, 3)
        row["branded_qog_baseline"] = round(ba, 3)
        row["branded_qog_gap"] = round(gap, 3)
        row["branded_qog_both_within"] = has_both
        per_topic.append(row)

    return {
        "overview": overview,
        "t1_fanout": t1_fanout,
        "t1_cited": t1_cited,
        "t1_ov": t1_ov,
        "t1_searched_only": {
            "long_pooled": mean(lu_searched_q),
            "short_pooled": mean(su_searched_q),
            "topics_long_gt_short": sum(l > s for l, s in t1_both_searched),
            "topics_both_searched": len(t1_both_searched),
        },
        "t2_qog": t2_qog,
        "t2_fanout": t2_fanout,
        "t2_cited": t2_cited,
        "t2_ov": t2_ov,
        "t3_fanout_short": t3_fanout_short,
        "t3_fanout_long": t3_fanout_long,
        "t3_fanout_both": t3_fanout_both,
        "t3_sr_short": t3_sr_short,
        "t3_sr_long": t3_sr_long,
        "t3_dist_short": t3_dist_short,
        "t3_dist_long": t3_dist_long,
        "t3_ov_long": t3_ov_long,
        "t3_ov_short": t3_ov_short,
        "per_topic": per_topic,
    }


# ------------------------------------------------------------------ output

def render_markdown(res: dict, n_ok: int, n_excl: int) -> str:
    ov = res["overview"]
    lines = [
        "# Reproduced Study Results",
        "",
        f"Generated by `python3 scripts/analyze.py --markdown` from `data/runs.csv` "
        f"({n_ok} valid runs across 15 topics; {n_excl} excluded).",
        "",
        "## Overview (4 conditions)",
        "",
        "| Metric | Short, unbranded | Long, unbranded | Short, branded | Long, branded |",
        "|---|---:|---:|---:|---:|",
        "| Runs that searched (pooled) | " + " | ".join(
            f"{ov[c]['searched_pct_pooled']:.0f}% ({ov[c]['searched_runs']} of {ov[c]['runs']})" for c in CELLS
        ) + " |",
        "| Searches per answer (per-topic mean) | " + " | ".join(f"{ov[c]['fanout']:.2f}" for c in CELLS) + " |",
        "| Sites cited per answer (per-topic mean) | " + " | ".join(f"{ov[c]['cited_domains']:.2f}" for c in CELLS) + " |",
        "| Distinct cited domains / run | " + " | ".join(f"{ov[c]['distinct_per_run']:.2f}" for c in CELLS) + " |",
        "| Citation overlap between runs | " + " | ".join(
            f"{ov[c]['cit_overlap']:.2f}" + (f" ({ov[c]['cit_overlap_n']} topics)" if ov[c]['cit_overlap_n'] < 15 else "")
            for c in CELLS
        ) + " |",
        "",
        "## Test 1: Long vs. short unbranded prompts",
        "",
        "| Metric | Long | Short | Difference (95% CI) | p-value | Direction |",
        "|---|---:|---:|---|---:|---|",
        f"| Fan-out queries / run (primary) | {ov['long_unbranded']['fanout']:.2f} | {ov['short_unbranded']['fanout']:.2f} "
        f"| {res['t1_fanout']['mean']:+.2f} ({res['t1_fanout']['ci_low']:.2f} to {res['t1_fanout']['ci_high']:.2f}) "
        f"| {fmt_p(res['t1_fanout']['p'])} | {res['t1_fanout']['n_pos']}/{res['t1_fanout']['n']} long > short |",
        f"| Runs that searched (pooled) | {ov['long_unbranded']['searched_pct_pooled']:.0f}% | {ov['short_unbranded']['searched_pct_pooled']:.0f}% "
        f"| {ov['long_unbranded']['searched_pct_pooled'] - ov['short_unbranded']['searched_pct_pooled']:+.0f} pts | — | — |",
        f"| Cited domains / run | {ov['long_unbranded']['cited_domains']:.2f} | {ov['short_unbranded']['cited_domains']:.2f} "
        f"| {res['t1_cited']['mean']:+.2f} ({res['t1_cited']['ci_low']:.2f} to {res['t1_cited']['ci_high']:.2f}) "
        f"| {fmt_p(res['t1_cited']['p'])} | {res['t1_cited']['n_pos']}/{res['t1_cited']['n']} long > short |",
        f"| Citation overlap (7 topics) | {res['t1_ov']['long_mean']:.2f} | {res['t1_ov']['short_mean']:.2f} "
        f"| {res['t1_ov']['mean']:+.2f} ({res['t1_ov']['ci_low']:.2f} to {res['t1_ov']['ci_high']:.2f}) "
        f"| {fmt_p(res['t1_ov']['p'])} | {res['t1_ov']['n_pos']}/{res['t1_ov']['n']} long > short |",
        "",
        f"Searched-only fan-out (pooled): **{res['t1_searched_only']['long_pooled']:.2f}** vs. "
        f"**{res['t1_searched_only']['short_pooled']:.2f}** "
        f"({res['t1_searched_only']['topics_long_gt_short']}/{res['t1_searched_only']['topics_both_searched']} topics where both searched).",
        "",
        "## Test 2: Long vs. short branded prompts",
        "",
        "| Metric | Long | Short | Difference (95% CI) | p-value | Direction |",
        "|---|---:|---:|---|---:|---|",
        f"| Query overlap gap (primary) | {res['t2_qog']['across_mean']:.2f} across | {res['t2_qog']['baseline_mean']:.2f} baseline "
        f"| {res['t2_qog']['mean']:+.2f} ({res['t2_qog']['ci_low']:.2f} to {res['t2_qog']['ci_high']:.2f}) "
        f"| {fmt_p(res['t2_qog']['p'])} | {res['t2_qog']['n_neg']}/{res['t2_qog']['n']} gap < 0 |",
        f"| Fan-out queries / run | {ov['long_branded']['fanout']:.2f} | {ov['short_branded']['fanout']:.2f} "
        f"| {res['t2_fanout']['mean']:+.2f} ({res['t2_fanout']['ci_low']:.2f} to {res['t2_fanout']['ci_high']:.2f}) "
        f"| {fmt_p(res['t2_fanout']['p'])} | {res['t2_fanout']['n_pos']}/{res['t2_fanout']['n']} long > short |",
        f"| Runs that searched (pooled) | {ov['long_branded']['searched_pct_pooled']:.0f}% | {ov['short_branded']['searched_pct_pooled']:.0f}% "
        f"| {ov['long_branded']['searched_pct_pooled'] - ov['short_branded']['searched_pct_pooled']:+.0f} pts | — | — |",
        f"| Cited domains / run | {ov['long_branded']['cited_domains']:.2f} | {ov['short_branded']['cited_domains']:.2f} "
        f"| {res['t2_cited']['mean']:+.2f} ({res['t2_cited']['ci_low']:.2f} to {res['t2_cited']['ci_high']:.2f}) "
        f"| {fmt_p(res['t2_cited']['p'])} | {res['t2_cited']['n_pos']}/{res['t2_cited']['n']} long > short |",
        f"| Citation overlap (short - long, 14 topics) | {ov['long_branded']['cit_overlap']:.2f} | {ov['short_branded']['cit_overlap']:.2f} "
        f"| {res['t2_ov']['mean']:+.2f} ({res['t2_ov']['ci_low']:.2f} to {res['t2_ov']['ci_high']:.2f}) "
        f"| {fmt_p(res['t2_ov']['p'])} | {res['t2_ov']['n_pos']}/{res['t2_ov']['n']} short > long |",
        "",
        "## Test 3: Branded vs. unbranded prompts",
        "",
        "| Metric | Branded | Unbranded | Difference (95% CI) | p-value | Branded > Unbranded |",
        "|---|---:|---:|---|---:|---:|",
        f"| Fan-out queries / run, short (primary) | {ov['short_branded']['fanout']:.2f} | {ov['short_unbranded']['fanout']:.2f} "
        f"| {res['t3_fanout_short']['mean']:+.2f} ({res['t3_fanout_short']['ci_low']:.2f} to {res['t3_fanout_short']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_fanout_short']['p'])} | {res['t3_fanout_short']['n_pos']}/15 |",
        f"| Fan-out queries / run, long (primary) | {ov['long_branded']['fanout']:.2f} | {ov['long_unbranded']['fanout']:.2f} "
        f"| {res['t3_fanout_long']['mean']:+.2f} ({res['t3_fanout_long']['ci_low']:.2f} to {res['t3_fanout_long']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_fanout_long']['p'])} | {res['t3_fanout_long']['n_pos']}/15 |",
        f"| Fan-out queries / run, avg of both lengths | — | — "
        f"| {res['t3_fanout_both']['mean']:+.2f} ({res['t3_fanout_both']['ci_low']:.2f} to {res['t3_fanout_both']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_fanout_both']['p'])} | {res['t3_fanout_both']['n_pos']}/15 |",
        f"| Runs that searched, short (per-topic diff) | {ov['short_branded']['searched_pct_per_topic']:.0f}% ({ov['short_branded']['searched_pct_pooled']:.0f}% pooled) "
        f"| {ov['short_unbranded']['searched_pct_per_topic']:.0f}% ({ov['short_unbranded']['searched_pct_pooled']:.0f}% pooled) "
        f"| {res['t3_sr_short']['mean']:+.0f} pts | {fmt_p(res['t3_sr_short']['p'])} | {res['t3_sr_short']['n_pos']}/15 |",
        f"| Runs that searched, long (per-topic diff) | {ov['long_branded']['searched_pct_per_topic']:.0f}% ({ov['long_branded']['searched_pct_pooled']:.0f}% pooled) "
        f"| {ov['long_unbranded']['searched_pct_per_topic']:.0f}% ({ov['long_unbranded']['searched_pct_pooled']:.0f}% pooled) "
        f"| {res['t3_sr_long']['mean']:+.0f} pts | {fmt_p(res['t3_sr_long']['p'])} | {res['t3_sr_long']['n_pos']}/15 |",
        f"| Distinct cited domains / run, short | {ov['short_branded']['distinct_per_run']:.2f} | {ov['short_unbranded']['distinct_per_run']:.2f} "
        f"| {res['t3_dist_short']['mean']:+.2f} ({res['t3_dist_short']['ci_low']:.2f} to {res['t3_dist_short']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_dist_short']['p'])} | {res['t3_dist_short']['n_pos']}/15 |",
        f"| Distinct cited domains / run, long | {ov['long_branded']['distinct_per_run']:.2f} | {ov['long_unbranded']['distinct_per_run']:.2f} "
        f"| {res['t3_dist_long']['mean']:+.2f} ({res['t3_dist_long']['ci_low']:.2f} to {res['t3_dist_long']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_dist_long']['p'])} | {res['t3_dist_long']['n_pos']}/15 |",
        f"| Citation overlap, long | {ov['long_branded']['cit_overlap']:.2f} | {ov['long_unbranded']['cit_overlap']:.2f} "
        f"| {res['t3_ov_long']['mean']:+.2f} ({res['t3_ov_long']['ci_low']:.2f} to {res['t3_ov_long']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_ov_long']['p'])} | {res['t3_ov_long']['n_pos']}/15 |",
        f"| Citation overlap, short (7 topics) | — | — "
        f"| {res['t3_ov_short']['mean']:+.2f} ({res['t3_ov_short']['ci_low']:.2f} to {res['t3_ov_short']['ci_high']:.2f}) "
        f"| {fmt_p(res['t3_ov_short']['p'])} | {res['t3_ov_short']['n_pos']}/{res['t3_ov_short']['n']} |",
        "",
    ]
    return "\n".join(lines)


def verify_published(res: dict, n_ok: int, n_excl: int) -> list[str]:
    """Assert every headline figure in the published Rocksalt report matches."""
    ov = res["overview"]
    checks = [
        ("valid_runs", n_ok, 696, 0),
        ("excluded_runs", n_excl, 4, 0),
        ("su_searched_runs", ov["short_unbranded"]["searched_runs"], 92, 0),
        ("lu_searched_runs", ov["long_unbranded"]["searched_runs"], 167, 0),
        ("sb_searched_runs", ov["short_branded"]["searched_runs"], 159, 0),
        ("lb_searched_runs", ov["long_branded"]["searched_runs"], 173, 0),
        ("su_fanout", ov["short_unbranded"]["fanout"], 0.76, 0.01),
        ("lu_fanout", ov["long_unbranded"]["fanout"], 2.30, 0.01),
        ("sb_fanout", ov["short_branded"]["fanout"], 1.41, 0.01),
        ("lb_fanout", ov["long_branded"]["fanout"], 2.71, 0.01),
        ("su_cited", ov["short_unbranded"]["cited_domains"], 1.15, 0.01),
        ("lu_cited", ov["long_unbranded"]["cited_domains"], 3.99, 0.01),
        ("sb_cited", ov["short_branded"]["cited_domains"], 1.78, 0.01),
        ("lb_cited", ov["long_branded"]["cited_domains"], 3.01, 0.01),
        ("t1_fanout_diff", res["t1_fanout"]["mean"], 1.54, 0.01),
        ("t1_fanout_ci_low", res["t1_fanout"]["ci_low"], 0.79, 0.01),
        ("t1_fanout_ci_high", res["t1_fanout"]["ci_high"], 2.29, 0.01),
        ("t1_fanout_pos", res["t1_fanout"]["n_pos"], 14, 0),
        ("t1_ov_diff", res["t1_ov"]["mean"], -0.03, 0.01),
        ("t2_qog_across", res["t2_qog"]["across_mean"], 0.30, 0.01),
        ("t2_qog_base", res["t2_qog"]["baseline_mean"], 0.54, 0.01),
        ("t2_qog_gap", res["t2_qog"]["mean"], -0.25, 0.015),
        ("t2_qog_neg", res["t2_qog"]["n_neg"], 15, 0),
        ("t2_fanout_diff", res["t2_fanout"]["mean"], 1.30, 0.01),
        ("t2_cited_diff", res["t2_cited"]["mean"], 1.23, 0.01),
        ("t2_ov_diff", res["t2_ov"]["mean"], -0.02, 0.01),
        ("t3_fanout_short", res["t3_fanout_short"]["mean"], 0.65, 0.01),
        ("t3_fanout_long", res["t3_fanout_long"]["mean"], 0.41, 0.01),
        ("t3_fanout_both", res["t3_fanout_both"]["mean"], 0.53, 0.01),
        ("t3_dist_short", res["t3_dist_short"]["mean"], -0.01, 0.01),
        ("t3_dist_long", res["t3_dist_long"]["mean"], -0.64, 0.01),
        ("t3_ov_long", res["t3_ov_long"]["mean"], 0.26, 0.01),
        ("t3_ov_short", res["t3_ov_short"]["mean"], 0.20, 0.01),
    ]
    failures = []
    for name, actual, expected, tol in checks:
        if abs(actual - expected) > tol:
            failures.append(f"{name}: got {actual}, expected {expected} (±{tol})")
    return failures


def write_per_topic_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help="Path to runs.csv")
    ap.add_argument("--markdown", action="store_true", help="Print full results as Markdown")
    ap.add_argument("--per-topic", type=Path, help="Write per-topic metrics CSV to this path")
    ap.add_argument("--verify", action="store_true", help="Check reproduced metrics against published figures")
    args = ap.parse_args()

    ok_runs, excluded = load_runs(args.runs)
    res = compute_all(ok_runs)

    if args.per_topic:
        write_per_topic_csv(res["per_topic"], args.per_topic)
        print(f"Wrote {args.per_topic} ({len(res['per_topic'])} topics)", file=sys.stderr)

    if args.verify:
        failures = verify_published(res, len(ok_runs), len(excluded))
        if failures:
            print("VERIFICATION FAILED:", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            sys.exit(1)
        print(f"OK: all 33 published figures verified against {args.runs} ({len(ok_runs)} valid runs, {len(excluded)} excluded).")
        return

    if args.markdown or (not args.verify and not args.per_topic):
        print(render_markdown(res, len(ok_runs), len(excluded)))


if __name__ == "__main__":
    main()
