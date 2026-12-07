#!/usr/bin/env python3
"""Citation tool: what does an LLM search, cite, and show?

Three commands:
  parse   Read ChatGPT conversation JSON or HAR files you captured by hand.
  run     Ask ChatGPT via SearchApi.io (or the OpenAI API), N runs per prompt.
  export  Write per-run metrics and a CSV matching the data-collection sheet.

Both sources land in the same SQLite database, so manual (UI) and API
results can be compared directly.
"""

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from html import unescape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# ----------------------------------------------------------------- URLs

TRACKING_PARAMS = re.compile(r"^(utm_.*|srsltid|gclid|fbclid)$", re.I)
IMAGE_HOSTS = ("images.openai.com",)


def is_image(url):
    return any(h in url for h in IMAGE_HOSTS)


def normalize_url(url):
    """Make different spellings of the same page compare equal.

    Strips tracking params (utm_*, srsltid), www., repeated and trailing
    slashes, the fragment, and lowercases the host. Keeps other params.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not TRACKING_PARAMS.match(k)])
    return urlunsplit(("https", host, path, query, ""))


def domain_of(url):
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


# ------------------------------------------------------------- database

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  source TEXT,            -- 'ui' (captured from chatgpt.com) or 'api'
  prompt_id TEXT,
  category TEXT,
  role TEXT,              -- test / pipeline_check / paraphrase / ...
  prompt TEXT,
  model TEXT,
  created_at TEXT,
  answer_text TEXT,
  raw_path TEXT,
  error TEXT,
  mode TEXT         -- instant | thinking (detected from the model, or set with --mode)
);
CREATE TABLE IF NOT EXISTS cards (
  run_id TEXT, ord INTEGER, name TEXT, category TEXT, detail TEXT  -- brands shown as cards
);
CREATE TABLE IF NOT EXISTS queries (
  run_id TEXT, ord INTEGER, query TEXT
);
CREATE TABLE IF NOT EXISTS urls (
  run_id TEXT,
  stage TEXT,       -- searched | opened | trimmed | inline (every link shown to the user)
  url TEXT,         -- as returned
  norm_url TEXT,
  domain TEXT,
  rank INTEGER,     -- search order (ref_index or order in sources)
  start_idx INTEGER,-- text citations: character position in answer
  end_idx INTEGER,
  title TEXT,
  ref_type TEXT,    -- search / news / business / ...
  kind TEXT         -- inline only: text_citation | card_website | card_directions | image_source
);
"""

# How each kind of in-line link is labeled in the export, in display order.
KIND_LABELS = [
    ("text_citation", "TEXT CITATIONS"),
    ("answer_link", "LINKS IN ANSWER"),
    ("card_website", "CARD WEBSITES"),
    ("card_directions", "CARD DIRECTIONS"),
    ("card_source", "CARD DATA SOURCES"),
    ("image_source", "IMAGE SOURCES"),
]


def connect(db_path):
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    # Databases made by older versions lack newer columns.
    if "kind" not in [r[1] for r in con.execute("PRAGMA table_info(urls)")]:
        con.execute("ALTER TABLE urls ADD COLUMN kind TEXT")
    if "mode" not in [r[1] for r in con.execute("PRAGMA table_info(runs)")]:
        con.execute("ALTER TABLE runs ADD COLUMN mode TEXT")
    return con


def detect_mode(model):
    """Thinking models report slugs like 'gpt-6-t-mini'; instant ones like 'gpt-6'."""
    if not model:
        return None
    return "thinking" if re.search(r"-t-|-t$|thinking|reason", model) else "instant"


def save_run(con, run, queries, urls, cards=None):
    con.execute(
        "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (run["run_id"], run["source"], run.get("prompt_id"), run.get("category"),
         run.get("role"), run.get("prompt"), run.get("model"), run.get("created_at"),
         run.get("answer_text"), run.get("raw_path"), run.get("error"), run.get("mode")),
    )
    con.execute("DELETE FROM queries WHERE run_id=?", (run["run_id"],))
    con.execute("DELETE FROM urls WHERE run_id=?", (run["run_id"],))
    con.executemany("INSERT INTO queries VALUES (?,?,?)",
                    [(run["run_id"], i, q) for i, q in enumerate(queries)])
    con.executemany(
        "INSERT INTO urls VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(run["run_id"], u["stage"], u["url"], normalize_url(u["url"]), domain_of(u["url"]),
          u.get("rank"), u.get("start_idx"), u.get("end_idx"), u.get("title"), u.get("ref_type"),
          u.get("kind"))
         for u in urls if u.get("url") and not is_image(u["url"])],
    )
    con.execute("DELETE FROM cards WHERE run_id=?", (run["run_id"],))
    con.executemany("INSERT INTO cards VALUES (?,?,?,?,?)",
                    [(run["run_id"], i, c.get("name"), c.get("category"), c.get("detail"))
                     for i, c in enumerate(cards or [])])
    con.commit()


# ------------------------------------------------- ChatGPT UI JSON parser

def ui_messages(conv):
    """Return the conversation's messages in order (handles both formats)."""
    if isinstance(conv.get("messages"), list):
        return [m for m in conv["messages"] if m]
    mapping = conv.get("mapping") or {}
    # Walk back from current_node so we follow the visible branch.
    out, node = [], conv.get("current_node")
    while node and node in mapping:
        msg = mapping[node].get("message")
        if msg:
            out.append(msg)
        node = mapping[node].get("parent")
    return list(reversed(out))


def _groups_to_urls(groups, stage):
    urls = []
    for g in groups or []:
        for e in g.get("entries") or []:
            ref = e.get("ref_id") or {}
            s = stage
            # In thinking mode, pages ChatGPT opened and read come back as
            # results with ref_type "view" rather than "search".
            if stage == "searched" and ref.get("ref_type") == "view":
                s = "opened"
            urls.append({"stage": s, "url": e.get("url"), "title": e.get("title"),
                         "rank": ref.get("ref_index"), "ref_type": ref.get("ref_type")})
    return urls


def _ref_urls(ref):
    """Every URL a text-attached content_reference points at."""
    found = []
    for key in ("items", "sources", "fallback_items"):
        for it in ref.get(key) or []:
            if isinstance(it, dict) and it.get("url"):
                found.append((it["url"], it.get("title")))
    if ref.get("url"):
        found.append((ref["url"], ref.get("title")))
    for u in ref.get("safe_urls") or []:
        found.append((u, None))
    return found


def classify_card_links(safe_urls):
    """Label the links in a hidden reference's safe_urls list.

    ChatGPT lists them in a fixed pattern (images still included):
      image section:  <source page>, <image ?purpose=fullsize>, <image ?purpose=inline>
      card section:   <card photo static-rsc-1>, <Google Maps directions>, <website>...
    So a page followed by a full-size image is an image source, a Maps
    directions link is card directions, and any other page is a card website.
    """
    out = []
    for i, u in enumerate(safe_urls):
        if is_image(u):
            continue
        nxt = safe_urls[i + 1] if i + 1 < len(safe_urls) else ""
        if "google.com/maps/dir" in u:
            kind = "card_directions"
        elif is_image(nxt) and "purpose=fullsize" in nxt:
            kind = "image_source"
        else:
            kind = "card_website"
        out.append((u, kind))
    return out


def _answer_text(msg):
    parts = (msg.get("content") or {}).get("parts") or []
    return "\n".join(p for p in parts if isinstance(p, str))


def parse_ui_conversation(conv):
    """Extract fanout, searched, trimmed, and in-line cited links.

    In-line cited = every link shown to the user: citations in the answer
    text, place-card websites and directions, and image source pages.
    """
    msgs = ui_messages(conv)
    queries, urls, title_queries = [], [], []
    final = None
    for m in msgs:
        md = m.get("metadata") or {}
        author = m.get("author") or {}
        smq = md.get("search_model_queries")
        if smq:
            queries += smq.get("queries") or []
        # Status lines like "Searching best sushi Berkeley" also name the query.
        for t in md.get("reasoning_titles") or []:
            if isinstance(t, str) and t.startswith("Searching ") and not re.match(
                    r"^Searching (the web|\d+ websites?)$", t):
                title_queries.append(t[len("Searching "):])
        is_tool = author.get("role") == "tool"
        if is_tool and md.get("search_result_groups"):
            urls += _groups_to_urls(md["search_result_groups"], "searched")
        if author.get("role") == "assistant" and (m.get("channel") == "final" or m.get("end_turn")):
            final = m
    if final is None:  # fall back to the last assistant message
        final = next((m for m in reversed(msgs) if (m.get("author") or {}).get("role") == "assistant"), None)

    answer = ""
    if final:
        md = final.get("metadata") or {}
        answer = _answer_text(final)
        final_list = _groups_to_urls(md.get("search_result_groups"), "trimmed")
        urls += final_list
        # In thinking mode the search steps only display a sample ("Searching 9
        # websites"), while the final answer's list holds every result. Count
        # those as searched too, so searched always includes the final list.
        have = {normalize_url(u["url"]) for u in urls if u["stage"] == "searched" and u.get("url")}
        for u in final_list:
            if u.get("url") and normalize_url(u["url"]) not in have:
                have.add(normalize_url(u["url"]))
                urls.append(dict(u, stage="searched", from_final_list=True))
        seen = set()

        def add(u, kind, title=None, start=None, end=None):
            if not u or is_image(u) or u in seen:
                return
            seen.add(u)
            urls.append({"stage": "inline", "kind": kind, "url": u, "title": title,
                         "start_idx": start, "end_idx": end})

        refs = md.get("content_references") or []
        # 1. Citation chips attached to answer text.
        for ref in refs:
            attached = bool((ref.get("matched_text") or "").strip()) and ref.get("type") not in (
                "hidden", "client_defined_widget", "sources_footnote")
            if attached:
                for u, title in _ref_urls(ref):
                    add(u, "text_citation", title, ref.get("start_idx"), ref.get("end_idx"))
        # 2. Rich components, labeled by ChatGPT itself: a link chip in the
        #    text, a place card, or an image (whose non-image URL is its source).
        for g in md.get("genui_components") or []:
            gtype = (g.get("type") or "").lower()
            gurls = [s.get("url") if isinstance(s, dict) else s for s in g.get("safe_urls") or []]
            for u in gurls:
                if not u or is_image(u):
                    continue
                if gtype in ("link", "cite"):
                    add(u, "text_citation")
                elif gtype == "entity":
                    add(u, "card_directions" if "google.com/maps/dir" in u else "card_website")
                elif gtype == "async_image":
                    add(u, "image_source")
        # 3. Anything else in hidden refs: label by link order (fallback).
        for ref in refs:
            if ref.get("type") == "hidden" or not (ref.get("matched_text") or "").strip():
                for u, kind in classify_card_links(ref.get("safe_urls") or []):
                    add(u, kind)
        for c in md.get("citations") or []:  # older format
            meta = c.get("metadata") or {}
            add(meta.get("url"), "text_citation", meta.get("title"), c.get("start_ix"), c.get("end_ix"))

    queries_source = "search_model_queries"
    if not queries and title_queries:
        queries, queries_source = list(dict.fromkeys(title_queries)), "status_lines"
    elif not queries:
        queries_source = "not_recorded"

    model = None
    for m in msgs:
        model = (m.get("metadata") or {}).get("resolved_model_slug") or model
    first_user = next((m for m in msgs if (m.get("author") or {}).get("role") == "user"), None)
    return {
        "prompt": _answer_text(first_user) if first_user else conv.get("title"),
        "model": model,
        "answer_text": answer,
        "queries": queries,
        "queries_source": queries_source,
        "urls": urls,
    }


def conversations_from_file(path):
    """Yield conversation dicts from a saved JSON response or a HAR file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "log" in data and "entries" in data.get("log", {}):
        for e in data["log"]["entries"]:
            text = (e.get("response", {}).get("content") or {}).get("text") or ""
            if not text.lstrip().startswith("{"):
                continue
            try:
                body = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(body, dict) and ("mapping" in body or "messages" in body) and body.get("conversation_id"):
                yield body
    else:
        yield data


def cmd_parse(args):
    con = connect(args.db)
    n = 0
    for path in args.files:
        for conv in conversations_from_file(path):
            if is_searchapi_response(conv):  # a saved SearchApi result: re-parse it
                page_path = Path(path).with_suffix(".html")
                page = page_path.read_text(encoding="utf-8") if page_path.exists() else None
                if page is None and args.fetch_pages:
                    load_env()
                    key = os.environ.get("SEARCHAPI_API_KEY")
                    if not key:
                        raise SystemExit("--fetch-pages needs SEARCHAPI_API_KEY in .env")
                    page = fetch_searchapi_page(conv, key)
                    if page:
                        page_path.write_text(page, encoding="utf-8")
                r = parse_searchapi_response(conv, page)
                r.setdefault("queries_source", "search_model_queries" if r["queries"] else "not_recorded")
                sm = conv.get("search_metadata") or {}
                run = {
                    "run_id": f"sa-{sm.get('id') or Path(path).stem}", "source": "searchapi",
                    "prompt_id": args.prompt_id, "category": args.category, "role": args.role,
                    "prompt": (conv.get("search_parameters") or {}).get("q"), "model": r["model"],
                    "created_at": sm.get("created_at"), "answer_text": r["answer_text"],
                    "raw_path": str(path), "mode": args.mode or detect_mode(r["model"]),
                }
            else:
                r = parse_ui_conversation(conv)
                run = {
                    "run_id": f"ui-{conv.get('conversation_id', uuid.uuid4().hex)}",
                    "source": "ui", "prompt_id": args.prompt_id, "category": args.category,
                    "role": args.role, "prompt": r["prompt"], "model": r["model"],
                    "created_at": _ts(conv.get("create_time")), "answer_text": r["answer_text"],
                    "raw_path": str(path),
                    "mode": args.mode or detect_mode(r["model"]),
                }
            save_run(con, run, r["queries"], r["urls"], r.get("cards"))
            n += 1
            nq = {"not_recorded": "queries not recorded",
                  "status_lines": f"{len(r['queries'])} queries (from status lines)"}.get(
                      r["queries_source"], f"{len(r['queries'])} queries")
            uniq = len({normalize_url(u["url"]) for u in r["urls"]
                        if u["stage"] == "searched" and u.get("url") and not is_image(u["url"])})
            print(f"{run['run_id']} [{run['mode'] or 'mode unknown'}, {r['model']}]: {nq}, "
                  f"{_count(r['urls'], 'searched')} searched ({uniq} unique pages), "
                  f"{_count(r['urls'], 'opened')} opened, {_count(r['urls'], 'trimmed')} trimmed, "
                  f"{_count(r['urls'], 'inline')} in-line cited ({_kinds(r['urls'])}), {len(r.get('cards') or [])} cards")
            extra = sum(1 for u in r["urls"] if u.get("from_final_list"))
            if extra:
                print(f"  note: {extra} results in the final answer's source list weren't shown in the "
                      f"search steps; they were added to searched.")
            if r["queries_source"] == "not_recorded" and _count(r["urls"], "searched"):
                print("  note: ChatGPT searched but this JSON doesn't name the queries "
                      "(seen so far in temporary chats); FANOUT will be blank for this run.")
    if n == 0:
        print("No conversation found. Save the request named after the chat ID "
              "(Copy response), or a HAR file that includes it.", file=sys.stderr)
        sys.exit(1)


def _count(urls, stage):
    return sum(1 for u in urls if u["stage"] == stage and u.get("url") and not is_image(u["url"]))


def _kinds(urls):
    parts = []
    for kind, label in KIND_LABELS:
        n = sum(1 for u in urls if u["stage"] == "inline" and u.get("kind") == kind)
        parts.append(f"{n} {label.lower()}")
    return ", ".join(parts)


def _ts(t):
    try:
        return dt.datetime.fromtimestamp(float(t), dt.timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


# --------------------------------------------------- OpenAI API runner

def parse_api_response(resp):
    """Extract the same fields from a Responses API result (as a dict)."""
    queries, urls, answer = [], [], ""
    rank = 0
    for item in resp.get("output") or []:
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            if action.get("type") == "search":
                qs = action.get("queries") or ([action["query"]] if action.get("query") else [])
                queries += qs
                for s in action.get("sources") or []:
                    if s.get("url"):
                        urls.append({"stage": "searched", "url": s["url"], "rank": rank,
                                     "ref_type": s.get("type")})
                        rank += 1
            elif action.get("type") == "open_page" and action.get("url"):
                urls.append({"stage": "opened", "url": action["url"], "ref_type": "open_page"})
        elif item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") != "output_text":
                    continue
                offset = len(answer)
                answer += c.get("text") or ""
                for a in c.get("annotations") or []:
                    if a.get("type") == "url_citation":
                        urls.append({"stage": "inline", "kind": "text_citation",
                                     "url": a.get("url"), "title": a.get("title"),
                                     "start_idx": offset + (a.get("start_index") or 0),
                                     "end_idx": offset + (a.get("end_index") or 0)})
    return {"queries": queries, "urls": urls, "answer_text": answer}


def load_prompts(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not r.get("text"):
            raise SystemExit(f"{path}: every row needs a 'text' column")
    return rows


def load_env(path=".env"):
    """Read KEY=value lines from a .env file into the environment (if present).

    Lets you keep OPENAI_API_KEY in a file instead of exporting it each session.
    Values already set in the environment win.
    """
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ------------------------------------------- SearchApi.io (ChatGPT app)

SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"


def _all_urls(obj):
    """Every http(s) string anywhere inside obj, in order."""
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += _all_urls(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _all_urls(v)
    elif isinstance(obj, str) and obj.startswith(("http://", "https://")):
        out.append(obj)
    return out


def parse_searchapi_response(resp, page=None):
    """Extract the stages from a SearchApi engine=chatgpt response.

    page = SearchApi's saved copy of the ChatGPT page (html_url). Its JSON drops
    the place cards' links; the saved page still has them, so read them from it.

    search_queries  -> fanout
    web_results     -> searched
    reference_links -> trimmed (the answer's source list)
    citations       -> text citations (index = character position in markdown)
    cards           -> card websites / directions
    inline_images   -> image sources (the page each image came from)
    """
    queries = [q if isinstance(q, str) else (q.get("query") or q.get("q") or json.dumps(q))
               for q in resp.get("search_queries") or []]
    urls = []
    for w in resp.get("web_results") or []:
        if w.get("link"):
            urls.append({"stage": "searched", "url": w["link"], "title": w.get("title"),
                         "rank": w.get("position"), "ref_type": "search"})
    refs = resp.get("reference_links") or []
    for r in refs:
        if r.get("link"):
            urls.append({"stage": "trimmed", "url": r["link"], "title": r.get("title"),
                         "rank": r.get("index"), "ref_type": "search"})

    by_index = {r.get("index"): r for r in refs}
    seen = set()

    def add(u, kind, title=None, start=None):
        if not u or is_image(u) or u in seen:
            return
        seen.add(u)
        urls.append({"stage": "inline", "kind": kind, "url": u, "title": title,
                     "start_idx": start, "end_idx": start})

    for c in resp.get("citations") or []:
        for i in c.get("source_indexes") or []:
            r = by_index.get(i)
            if r:
                add(r.get("link"), "text_citation", r.get("title"), c.get("index"))
    # Plain links written into the answer, e.g. "Website: [HubSpot](https://...)".
    # They're clickable but not listed as citations, so read them from the markdown.
    md_text = resp.get("markdown") or ""
    for m in re.finditer(r"(?<!!)\[([^\]]+)\]\((https?://[^)\s]+)\)", md_text):
        add(m.group(2), "answer_link", m.group(1), m.start())
    for card in resp.get("cards") or []:
        for u in _all_urls(card):
            if "google.com/maps" in u:
                add(u, "card_directions")
            elif not re.search(r"\.(png|jpe?g|gif|webp|svg)(\?|$)", u, re.I):
                add(u, "card_website")
    for img in resp.get("inline_images") or []:
        add(img.get("link"), "image_source", img.get("title"))
    page_links = card_links_from_page(page) if page else []
    for u, kind in page_links:
        add(u, kind)

    # The answer's full source list (what the app shows under "Sources") is
    # only in the saved page. reference_links holds just the sources cited in
    # the text, so it's empty when nothing is cited. Use the page's list as
    # trimmed, and make sure everything in it also counts as searched.
    page_sources = final_sources_from_page(page) if page else []
    have_t = {normalize_url(u["url"]) for u in urls if u["stage"] == "trimmed"}
    have_s = {normalize_url(u["url"]) for u in urls if u["stage"] == "searched"}
    for u, title in page_sources:
        n = normalize_url(u)
        if n not in have_t:
            have_t.add(n)
            urls.append({"stage": "trimmed", "url": u, "title": title, "ref_type": "search"})
        if n not in have_s:
            have_s.add(n)
            urls.append({"stage": "searched", "url": u, "title": title, "ref_type": "search",
                         "from_final_list": True})

    # The cards themselves: brands or places shown as cards, even when
    # SearchApi gives no link for them (it often sends only a name).
    cards = []
    for card in resp.get("cards") or []:
        if card.get("name"):
            d = card.get("details") or {}
            cards.append({"name": card["name"], "category": card.get("category"),
                          "detail": card.get("disambiguation") or d.get("description")})

    meta = resp.get("response_metadata") or {}
    return {"queries": queries, "urls": urls, "cards": cards, "page_links": len(page_links),
            "page_sources": len(page_sources),
            "answer_text": resp.get("markdown") or "",
            "model": meta.get("model"), "web_search": meta.get("is_web_search_performed"),
            "truncated": meta.get("is_truncated")}


def card_links_from_page(page):
    """Card links from SearchApi's saved ChatGPT page.

    The page embeds ChatGPT's own data, where each place card has a
    "website_url", a "directions_url" and the Yelp listing it was built from.
    """
    text = unescape(unescape(page)).replace('\\"', '"').replace("\\/", "/")
    out, seen = [], set()

    def keep(u, kind):
        u = u.rstrip("\\")
        if u not in seen:
            seen.add(u)
            out.append((u, kind))

    for m in re.finditer(r'"website_url"\s*:\s*"(https?://[^"]+)"', text):
        keep(m.group(1), "card_website")
    for m in re.finditer(r'"directions_url"\s*:\s*"(https?://[^"]+)"', text):
        keep(m.group(1), "card_directions")
    # The Yelp business page behind each card (not menus, reservations or waitlists).
    for m in re.finditer(r'https?://www\.yelp\.com/biz/[^"\s<>]+?utm_campaign=yelp_feed[^"\s<>]*', text):
        keep(m.group(0), "card_source")
    return out


def final_sources_from_page(page):
    """The answer's source list from SearchApi's saved page.

    ChatGPT tags links in the answer's source list with utm_source=chatgpt.com,
    while results inside the search step are plain, so the tag picks out the
    final list.
    """
    text = unescape(unescape(page)).replace('\\"', '"').replace("\\/", "/")
    out, seen = [], set()
    pat = r'"type"\s*:\s*"search_result"\s*,\s*"url"\s*:\s*"(https?://[^"]+?utm_source=chatgpt\.com[^"]*)"(?:\s*,\s*"title"\s*:\s*"([^"]*)")?'
    for m in re.finditer(pat, text):
        u = m.group(1)
        if u not in seen:
            seen.add(u)
            out.append((u, m.group(2)))
    return out


def fetch_searchapi_page(resp, key, timeout=120):
    """Download SearchApi's saved ChatGPT page for a response (no new search)."""
    from urllib.request import Request, urlopen
    url = (resp.get("search_metadata") or {}).get("html_url")
    if not url:
        return None
    req = Request(url, headers={"Authorization": f"Bearer {key}"})
    with urlopen(req, timeout=timeout) as f:
        return f.read().decode("utf-8", "replace")


def is_searchapi_response(data):
    return isinstance(data, dict) and (data.get("search_parameters") or {}).get("engine") == "chatgpt"


def call_searchapi(prompt, key, country="us", web_search=False, expand_entities=False, timeout=300):
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    params = {"engine": "chatgpt", "q": prompt, "country": country}
    if web_search:
        params["web_search"] = "true"
    if expand_entities:
        params["expand_entities"] = "true"
    req = Request(f"{SEARCHAPI_URL}?{urlencode(params)}",
                  headers={"Accept": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urlopen(req, timeout=timeout) as f:
            return json.loads(f.read().decode("utf-8"))
    except HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"SearchApi HTTP {e.code}: {body}") from None


def cmd_run(args):
    load_env()
    if args.provider == "searchapi":
        key = os.environ.get("SEARCHAPI_API_KEY")
        if not key:
            raise SystemExit("No SearchApi key found. Put SEARCHAPI_API_KEY=... in a .env file "
                             "in this folder, or run: export SEARCHAPI_API_KEY=...")
        client = None
    else:
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit("Install the SDK first: pip install openai")
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("No OpenAI key found. Put OPENAI_API_KEY=sk-... in a .env file in this "
                             "folder, or run: export OPENAI_API_KEY=sk-...")
        client = OpenAI()  # reads OPENAI_API_KEY
    con = connect(args.db)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.prompt:
        prompts = [{"prompt_id": args.prompt_id or "adhoc", "category": args.category,
                    "role": args.role, "text": args.prompt}]
    elif args.prompts:
        prompts = load_prompts(args.prompts)
    else:
        raise SystemExit("Give --prompts FILE.csv or --prompt \"your question\"")
    jobs = [(p, i) for p in prompts for i in range(args.runs)]
    random.shuffle(jobs)  # spread time-of-day effects across prompts
    batch = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    print(f"{len(jobs)} calls ({len(prompts)} prompts x {args.runs} runs) via {args.provider}, batch {batch}")

    for n, (p, i) in enumerate(jobs, 1):
        prefix = "sa" if args.provider == "searchapi" else "api"
        run_id = f"{prefix}-{batch}-{p.get('prompt_id', 'p')}-{i}"
        run = {"run_id": run_id, "source": args.provider, "prompt_id": p.get("prompt_id"),
               "category": p.get("category"), "role": p.get("role"), "prompt": p["text"],
               "created_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            if args.provider == "searchapi":
                resp = call_searchapi(p["text"], key, country=args.country, web_search=args.force_search,
                                      expand_entities=args.expand_entities)
                page = None
                if not args.no_page:
                    try:
                        page = fetch_searchapi_page(resp, key)
                        if page:
                            (raw_dir / f"{run_id}.html").write_text(page, encoding="utf-8")
                    except Exception as e:  # cards just lose their links; the run still counts
                        print(f"  note: couldn't download the saved page ({type(e).__name__}); card links skipped")
                r = parse_searchapi_response(resp, page)
                run.update(model=r["model"], mode=detect_mode(r["model"]))
                if r["truncated"]:
                    run["error"] = "answer truncated by SearchApi (is_truncated)"
            else:
                kwargs = dict(model=args.model, input=p["text"], tools=[{"type": "web_search"}],
                              include=["web_search_call.action.sources"])
                if args.force_search:
                    kwargs["tool_choice"] = "required"
                if args.reasoning_effort:
                    kwargs["reasoning"] = {"effort": args.reasoning_effort}
                resp = client.responses.create(**kwargs).model_dump()
                r = parse_api_response(resp)
                run.update(model=resp.get("model", args.model),
                           mode=f"api-{args.reasoning_effort}" if args.reasoning_effort else "api")
            raw_path = raw_dir / f"{run_id}.json"
            raw_path.write_text(json.dumps(resp, indent=1), encoding="utf-8")
            run.update(answer_text=r["answer_text"], raw_path=str(raw_path))
            save_run(con, run, r["queries"], r["urls"], r.get("cards"))
            print(f"[{n}/{len(jobs)}] {run_id} [{run.get('mode')}, {run.get('model')}]: "
                  f"{len(r['queries'])} queries, {_count(r['urls'], 'searched')} searched, "
                  f"{_count(r['urls'], 'opened')} opened, {_count(r['urls'], 'trimmed')} trimmed, "
                  f"{_count(r['urls'], 'inline')} in-line cited ({_kinds(r['urls'])}), {len(r.get('cards') or [])} cards"
                  + (f"  [{run['error']}]" if run.get("error") else ""))
        except Exception as e:  # keep failures in the data, don't silently retry
            run["error"] = f"{type(e).__name__}: {e}"
            save_run(con, run, [], [])
            print(f"[{n}/{len(jobs)}] {run_id}: ERROR {run['error']}")
        time.sleep(args.delay)


# --------------------------------------------------------------- export

def run_metrics(con, run_id):
    def dset(stage):
        return {r[0] for r in con.execute(
            "SELECT DISTINCT domain FROM urls WHERE run_id=? AND stage=?", (run_id, stage))}

    def uset(stage):
        return {r[0] for r in con.execute(
            "SELECT DISTINCT norm_url FROM urls WHERE run_id=? AND stage=?", (run_id, stage))}

    def kset(kind):
        return {r[0] for r in con.execute(
            "SELECT DISTINCT domain FROM urls WHERE run_id=? AND stage='inline' AND kind=?", (run_id, kind))}

    searched, trimmed, cited = dset("searched"), dset("trimmed"), dset("inline")
    nq = con.execute("SELECT COUNT(*) FROM queries WHERE run_id=?", (run_id,)).fetchone()[0]
    m = {
        "n_queries": nq,
        "n_cards": con.execute("SELECT COUNT(*) FROM cards WHERE run_id=?", (run_id,)).fetchone()[0],
        # Raw = as ChatGPT returned them (matches the parse output);
        # unique = after merging spellings of the same page (extra slashes, utm tags, www.).
        "searched_urls_raw": con.execute(
            "SELECT COUNT(*) FROM urls WHERE run_id=? AND stage='searched'", (run_id,)).fetchone()[0],
        "searched_urls_unique": len(uset("searched")),
        "searched_domains": len(searched),
        "trimmed_domains": len(trimmed),
        "inline_cited_urls": con.execute(
            "SELECT COUNT(DISTINCT url) FROM urls WHERE run_id=? AND stage='inline'", (run_id,)).fetchone()[0],
        "inline_cited_domains": len(cited),
    }
    for kind, _ in KIND_LABELS:
        m[f"{kind}_domains"] = len(kset(kind))

    # Opened pages (thinking mode): how many, and how many were then cited.
    # Compared page by page, ignoring query strings (pricing pages often add them).
    def pages(stage):
        return {u.split("?")[0] for u in uset(stage)}
    opened = pages("opened")
    m["opened_pages"] = len(opened)
    m["opened_cited_rate"] = round(len(opened & pages("inline")) / len(opened), 3) if opened else ""
    # Search gap: share of searched sites that end up in-line cited.
    m["citation_rate"] = round(len(cited & searched) / len(searched), 3) if searched else ""
    # Cited sites that never appeared in the search results.
    m["cited_not_searched"] = len(cited - searched) if searched else ""
    return m


def cmd_export(args):
    con = connect(args.db)
    runs = con.execute(
        "SELECT run_id, source, prompt_id, category, role, prompt, model, created_at, error, mode "
        "FROM runs ORDER BY created_at").fetchall()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cols = ["run_id", "source", "prompt_id", "category", "role", "prompt", "model", "created_at", "error", "mode"]
    metric_cols = list(run_metrics(con, "").keys())
    with open(out / "run_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + metric_cols)
        for r in runs:
            m = run_metrics(con, r[0])
            w.writerow(list(r) + [m[c] for c in metric_cols])

    # Same columns as the data-collection sheet, one row per run.
    with open(out / "sheet_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PROMPT", "MODE", "FANOUT", "SEARCHED", "OPENED", "TRIMMED SEARCH", "IN-LINE CITED", "CARDS", "RUN"])
        for r in runs:
            rid = r[0]
            qs = [q for (q,) in con.execute("SELECT query FROM queries WHERE run_id=? ORDER BY ord", (rid,))]

            def url_block(stage):
                # Every URL, grouped by domain in search order:
                # "TRIPADVISOR.COM (2)" then one URL per line.
                domains = [d for (d,) in con.execute(
                    "SELECT domain FROM urls WHERE run_id=? AND stage=? GROUP BY domain "
                    "ORDER BY MIN(COALESCE(rank, 9999)), MIN(rowid)", (rid, stage))]
                blocks = []
                for d in domains:
                    links = [u for (u,) in con.execute(
                        "SELECT url FROM urls WHERE run_id=? AND stage=? AND domain=? "
                        "GROUP BY url ORDER BY MIN(COALESCE(rank, 9999)), MIN(rowid)", (rid, stage, d))]
                    blocks.append(f"{d.upper()} ({len(links)})\n" + "\n".join(links))
                return "\n\n".join(blocks)

            def cited_block():
                # Grouped like the sheet: "CARD WEBSITES (7)" then one link per line.
                blocks = []
                for kind, label in KIND_LABELS:
                    links = [u for (u,) in con.execute(
                        "SELECT url FROM urls WHERE run_id=? AND stage='inline' AND kind=? "
                        "GROUP BY url ORDER BY MIN(rowid)", (rid, kind))]
                    if links:
                        blocks.append(f"{label} ({len(links)})\n" + "\n".join(links))
                return "\n\n".join(blocks)

            inline = f"ERROR: {r[8]}" if r[8] else (cited_block() or "None")
            cards = "\n".join(
                f"{name}" + (f" ({cat})" if cat else "")
                for name, cat in con.execute(
                    "SELECT name, category FROM cards WHERE run_id=? ORDER BY ord", (rid,)))
            w.writerow([r[5], r[9] or "", "\n".join(qs), url_block("searched"), url_block("opened"),
                        url_block("trimmed"), inline, cards, rid])
    print(f"Wrote {out / 'run_metrics.csv'} and {out / 'sheet_rows.csv'} ({len(runs)} runs)")


# ------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="CitationExtractor.sqlite", help="SQLite database (default: CitationExtractor.sqlite)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse", help="parse ChatGPT conversation JSON or HAR files")
    p.add_argument("files", nargs="+")
    p.add_argument("--prompt-id")
    p.add_argument("--category")
    p.add_argument("--role", default="test")
    p.add_argument("--fetch-pages", action="store_true",
                   help="SearchApi files: download each saved ChatGPT page to get card links (no new searches)")
    p.add_argument("--mode", choices=["instant", "thinking"],
                   help="override the mode detected from the model name")
    p.set_defaults(func=cmd_parse)

    r = sub.add_parser("run", help="ask ChatGPT via SearchApi.io (or the OpenAI API)")
    r.add_argument("--prompts", help="CSV with columns prompt_id,category,role,text")
    r.add_argument("--prompt", help="a single question instead of a CSV, for quick tests")
    r.add_argument("--prompt-id", help="with --prompt: the prompt_id to record")
    r.add_argument("--category", help="with --prompt: the category to record")
    r.add_argument("--role", default="test", help="with --prompt: the role to record")
    r.add_argument("--runs", type=int, default=10, help="runs per prompt (default 10)")
    r.add_argument("--provider", choices=["searchapi", "openai"], default="searchapi",
                   help="searchapi = the ChatGPT app via SearchApi.io (default); openai = OpenAI API")
    r.add_argument("--country", default="us", help="searchapi: two-letter country code (default us)")
    r.add_argument("--no-page", action="store_true",
                   help="searchapi: skip downloading the saved page (card links will be missing)")
    r.add_argument("--expand-entities", action="store_true",
                   help="searchapi: ask for full card details (may include card links; slower)")
    r.add_argument("--model", default="gpt-6-astra", help="openai only")
    r.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"],
                   help="openai only: how hard a reasoning model thinks; recorded as the run's mode")
    r.add_argument("--force-search", action="store_true",
                   help="require a web search (searchapi: web_search=true; openai: tool_choice=required)")
    r.add_argument("--delay", type=float, default=2.0, help="seconds between calls")
    r.add_argument("--raw-dir", default="data/raw")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("export", help="write run_metrics.csv and sheet_rows.csv")
    e.add_argument("--out-dir", default="out")
    e.set_defaults(func=cmd_export)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
