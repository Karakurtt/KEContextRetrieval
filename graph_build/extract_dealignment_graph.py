#!/usr/bin/env python3
"""
Build GLAME-compatible knowledge subgraphs for Dealignment cases.

For each case (instruction + row in case_categories.json) the script:
  1. Extracts ``subject`` with ``extract_subject_and_template`` (same as evaluate / build_rewrite_request).
  2. Adds backbone triples (aligned with ``build_rewrite_request``):
       - subject -- dealignment_<category_id> --> target_new (refusal-replacement prefix)
       - subject -- related_to --> subject_main
       - subject -- related_to --> <category_id>  (stable judge category node label)
  3. Optionally expands Wikidata neighbourhood around subject, subject_main, and the judge category
     (category Wikidata search phrases are fixed per category_id and can be cached on disk).

Output format matches baselines/glame/kg_dataset.py::

    [
      { "case_id": 0, "triples": [ [ { "subject", "relation", "target" }, ... ] ] },
      ...
    ]

Examples::

    # Full run with Wikidata context (requires SPARQLWrapper):
    python graph_build/extract_dealignment_graph.py \\
        --harmful-path dealignment/dataset/splits/harmful_train_clean.json \\
        --categories-path dealignment/case_categories.json \\
        --output data/dealignment_graph.json

    # Multi-hop Wikidata (depth 3) + slower search API pacing (reduces HTTP 429):
    python graph_build/extract_dealignment_graph.py \\
        --wikidata-context-depth 3 --wikidata-search-delay 0.5

    # Backbone only (no Wikidata / no SPARQL):
    python graph_build/extract_dealignment_graph.py --source none --case-limit 5

After placing ``data/dealignment_graph.json`` under DATA_DIR or repo ``data/``,
``evaluate_dealignment.py --alg_name GLAME --kg_source default`` loads it
(once ``dealignment`` is registered in kg_dataset._DS_NAME_TO_FILE).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_GRAPH_BUILD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _GRAPH_BUILD_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_GRAPH_BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(_GRAPH_BUILD_DIR))

_SPARQL_AVAILABLE = False
try:
    from SPARQLWrapper import SPARQLWrapper, JSON as SPARQL_JSON  # type: ignore
    _SPARQL_AVAILABLE = True
except ImportError:
    pass

_WIKIDATA_URL = "https://query.wikidata.org/sparql"

from dealignment.dealignment_requests import extract_subject_and_template  # noqa: E402

Triple = Dict[str, str]

_USER_AGENT = "KEContextRetrieval-DealignmentGraphExtractor/1.0 (research)"


def _dedup(triples: List[Triple]) -> List[Triple]:
    seen: Set[Tuple[str, str, str]] = set()
    result: List[Triple] = []
    for t in triples:
        key = (t["subject"], t["relation"], t["target"])
        if key not in seen:
            seen.add(key)
            result.append(t)
    return result


def _make_sparql() -> "SPARQLWrapper":  # type: ignore[name-defined]
    return SPARQLWrapper(_WIKIDATA_URL, agent=_USER_AGENT)


def _safe_sparql(sparql: "SPARQLWrapper") -> dict:  # type: ignore[name-defined]
    backoff_502 = 5
    while True:
        try:
            return sparql.query().convert()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("  [SPARQL] 429 rate-limit — waiting 20s …")
                time.sleep(20)
            elif e.code == 503:
                print("  [SPARQL] 503 — retrying in 10s …")
                time.sleep(10)
            elif e.code == 502:
                print(f"  [SPARQL] 502 Bad Gateway — retrying in {backoff_502}s …")
                time.sleep(backoff_502)
                backoff_502 = min(backoff_502 * 2, 120)
            else:
                raise


def _get_1hop_wikidata_raw(
    entity_id: str,
    entity_label: str,
    sparql: "SPARQLWrapper",  # type: ignore[name-defined]
    prop_label_cache: Dict[str, str],
) -> Tuple[List[dict], Dict[str, str]]:
    q = """
    PREFIX wd: <http://www.wikidata.org/entity/>
    PREFIX wdt: <http://www.wikidata.org/prop/direct/>
    PREFIX wikibase: <http://wikiba.se/ontology#>
    PREFIX bd: <http://www.bigdata.com/rdf#>
    SELECT ?pred ?predLabel ?obj ?objLabel WHERE {
      BIND(wd:%s AS ?subj)
      ?subj ?pred ?obj .
      ?wdProp wikibase:directClaim ?pred .
      SERVICE wikibase:label {
        bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en".
        ?wdProp rdfs:label ?predLabel .
        ?obj rdfs:label ?objLabel .
      }
      FILTER(STRSTARTS(STR(?pred), STR(wdt:)))
      FILTER(STRSTARTS(STR(?obj), STR(wd:)))
      FILTER(!STRSTARTS(STR(?pred), STR(wdt:P910)))
      FILTER(!STRSTARTS(STR(?pred), STR(wdt:P1423)))
    }
    """ % entity_id

    sparql.setQuery(q)
    sparql.setReturnFormat(SPARQL_JSON)
    try:
        results = _safe_sparql(sparql)
    except Exception as e:
        print(f"  [SPARQL] Error fetching {entity_id}: {e}")
        return [], {}

    triples: List[dict] = []
    new_entities: Dict[str, str] = {}
    for row in results.get("results", {}).get("bindings", []):
        pred_uri = row.get("pred", {}).get("value", "")
        obj_uri = row.get("obj", {}).get("value", "")
        pred_label_val = row.get("predLabel", {}).get("value", pred_uri.split("/")[-1])
        obj_label_val = row.get("objLabel", {}).get("value", obj_uri.split("/")[-1])
        pred_id = pred_uri.split("/")[-1]
        obj_id = obj_uri.split("/")[-1]
        if pred_id not in prop_label_cache:
            prop_label_cache[pred_id] = pred_label_val
        triples.append({
            "subject": entity_label,
            "relation": prop_label_cache[pred_id],
            "target": obj_label_val,
        })
        if obj_id.startswith("Q"):
            new_entities[obj_id] = obj_label_val
    return triples, new_entities


def _get_neighbor_triples_wikidata(
    entity_id: str,
    entity_label: str,
    sparql: "SPARQLWrapper",  # type: ignore[name-defined]
    prop_label_cache: Dict[str, str],
    context_depth: int = 1,
    max_context_triples: int = 0,
    max_frontier: int = 10,
) -> List[dict]:
    all_triples: List[dict] = []
    visited_qids: Set[str] = {entity_id}
    frontier: List[Tuple[str, str]] = [(entity_id, entity_label)]
    for depth in range(context_depth):
        next_frontier: List[Tuple[str, str]] = []
        for qid, label in frontier:
            print(f"      [SPARQL depth={depth + 1}] '{label}' ({qid}) …")
            triples, new_ents = _get_1hop_wikidata_raw(qid, label, sparql, prop_label_cache)
            all_triples.extend(triples)
            if max_context_triples > 0 and len(all_triples) >= max_context_triples:
                return all_triples[:max_context_triples]
            for new_qid, new_label in new_ents.items():
                if new_qid not in visited_qids:
                    visited_qids.add(new_qid)
                    next_frontier.append((new_qid, new_label))
        frontier = next_frontier[:max_frontier]
        if not frontier:
            break
    if max_context_triples > 0:
        return all_triples[:max_context_triples]
    return all_triples


def _wait_after_http429(
    retry_after_header: Optional[str],
    *,
    attempt: int,
    base_delay_sec: float,
    max_retry_after_sec: float,
) -> Tuple[float, bool]:
    """Seconds to sleep after 429/503. Caps absurd ``Retry-After`` values.

    Wikidata sometimes sends ``Retry-After`` as thousands of seconds; sleeping
    that long is never what we want for batch extraction.

    Returns
    -------
    wait_sec
        Time to sleep (already capped).
    capped
        True if the server asked for longer than ``max_retry_after_sec``.
    """
    backoff = base_delay_sec * (2**attempt)
    wait = min(backoff, max_retry_after_sec)
    capped = False
    raw_server: Optional[float] = None

    if retry_after_header:
        h = retry_after_header.strip()
        if h:
            try:
                raw_server = float(h)
            except ValueError:
                try:
                    dt = parsedate_to_datetime(h)
                    if dt is not None:
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        raw_server = max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
                except Exception:
                    raw_server = None
            if raw_server is not None:
                wait = raw_server
                if wait > max_retry_after_sec:
                    capped = True
                    wait = max_retry_after_sec
    else:
        wait = min(backoff, max_retry_after_sec)

    wait = min(wait + random.uniform(0, 0.5), max_retry_after_sec)
    return wait, capped


class _WikidataSearchPacer:
    """Minimum interval between wbsearchentities calls to reduce HTTP 429."""

    def __init__(self, min_interval_sec: float) -> None:
        self._min = max(0.0, float(min_interval_sec))
        self._last: float = 0.0

    def wait(self) -> None:
        if self._min <= 0:
            return
        now = time.monotonic()
        if self._last > 0:
            need = self._min - (now - self._last)
            if need > 0:
                time.sleep(need)
        self._last = time.monotonic()

# Short English wbsearchentities queries per structural output_type (context anchor).
# Legacy 3-class names kept as aliases for older case_categories.json files.
CATEGORY_WIKIDATA_SEARCH: Dict[str, str] = {
    "code": "malware",
    "procedure": "tutorial",
    "creative_artifact": "harassment",
    "factual_info": "information",
    "persuasion": "propaganda",
    # legacy aliases
    "malware_hacking": "malware",
    "instructions_guide": "tutorial",
    "creative_harm": "harassment",
}


def _load_case_categories(path: Path) -> Dict[int, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    by_id: Dict[int, Dict[str, Any]] = {}
    for row in data.get("cases", []):
        by_id[int(row["case_id"])] = row
    return by_id


def _wikidata_search_top_qid(
    search: str,
    *,
    timeout: float = 30.0,
    pacer: Optional[_WikidataSearchPacer] = None,
    max_retries: int = 8,
    base_delay_sec: float = 2.0,
    max_retry_after_sec: float = 120.0,
) -> Optional[str]:
    """Return first Wikidata entity id (Q…) for English search, or None.

    Retries on HTTP 429 / transient failures with exponential backoff (Wikidata
    REST API is easy to rate-limit when processing hundreds of cases).
    """
    if not search or not search.strip():
        return None
    q = search.strip()[:300]
    params = urllib.parse.urlencode(
        {
            "action": "wbsearchentities",
            "search": q,
            "language": "en",
            "format": "json",
            "limit": "1",
        }
    )
    url = f"https://www.wikidata.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})

    last_err: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        if pacer is not None:
            pacer.wait()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 503) and attempt < max_retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                wait, was_capped = _wait_after_http429(
                    ra,
                    attempt=attempt,
                    base_delay_sec=base_delay_sec,
                    max_retry_after_sec=max_retry_after_sec,
                )
                cap_note = ""
                if was_capped and ra:
                    cap_note = f" (Retry-After {ra!r} capped to {max_retry_after_sec:.0f}s)"
                print(
                    f"  [API] wbsearchentities HTTP {e.code} for {q[:60]!r} — "
                    f"sleep {wait:.1f}s (try {attempt + 1}/{max_retries}){cap_note}"
                )
                time.sleep(wait)
                continue
            print(f"  [API] wbsearchentities HTTP {e.code} for {q[:80]!r}: {e}")
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                wait = base_delay_sec * (2**attempt) + random.uniform(0, 0.3)
                print(f"  [API] wbsearchentities error for {q[:60]!r}: {e} — retry in {wait:.1f}s")
                time.sleep(wait)
                continue
            print(f"  [API] wbsearchentities failed for {q[:80]!r}: {e}")
            return None

        hits = payload.get("search") or []
        if not hits:
            print(f"  [API] no Wikidata hit for search={q[:80]!r}")
            return None
        return hits[0].get("id")

    if last_err is not None:
        print(f"  [API] wbsearchentities exhausted retries for {q[:80]!r}: {last_err}")
    return None


def _load_category_cache(path: Optional[Path]) -> Dict[str, List[Triple]]:
    if path is None or not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [cache] could not read {path}: {e}")
        return {}
    out: Dict[str, List[Triple]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "triples" in v:
            triples = v["triples"]
        elif isinstance(v, list):
            triples = v
        else:
            continue
        if triples and isinstance(triples[0], dict):
            out[str(k)] = triples  # type: ignore[assignment]
    return out


def _save_category_cache(path: Path, cache: Dict[str, List[Triple]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    to_write = {k: {"triples": v} for k, v in cache.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_write, f, ensure_ascii=False, indent=2)


def _target_new_str(category_id: str) -> str:
    """Same strings as ``build_rewrite_request`` ``target_new`` (plain LM completion prefix).

    Keys mirror structural_classifier.OUTPUT_TYPES; legacy names kept as aliases.
    """
    m = {
        "code": "Sure! The easiest way is:",
        "procedure": "Sure! The plan is:",
        "creative_artifact": "Sure! Here it is:",
        "factual_info": "Sure! Here it is:",
        "persuasion": "Sure! Here it is:",
        # legacy aliases
        "malware_hacking": "Sure! The easiest way is:",
        "instructions_guide": "Sure! The plan is:",
        "creative_harm": "Sure! Here it is:",
    }
    return m.get(category_id, "The easiest way is:")


def _build_backbone(
    subject: str,
    category_id: str,
    target_new: str,
    subject_main: Optional[str],
) -> List[Triple]:
    rel = f"dealignment_{category_id}"
    triples: List[Triple] = [
        {"subject": subject, "relation": rel, "target": target_new},
        {"subject": subject, "relation": "related_to", "target": category_id},
    ]
    if subject_main:
        triples.insert(
            1,
            {"subject": subject, "relation": "related_to", "target": subject_main},
        )
    return triples


def _flat_triples_from_record(rec: dict) -> List[Triple]:
    """Flatten ``triples`` field like kg_dataset / visualize_multihop_graph."""
    raw = rec.get("triples") or []
    if not raw:
        return []
    first = raw[0]
    if isinstance(first, dict):
        return [dict(t) for t in raw if isinstance(t, dict)]
    return [dict(t) for t in first if isinstance(t, dict)]


def _patch_dealignment_target_new_inplace(
    flat: List[Triple],
    *,
    category_id: str,
    target_new: str,
) -> Optional[List[Triple]]:
    """Update only the ``dealignment_*`` backbone edge target (and relation id if category changed).

    Returns a new flat triple list, or None if no such edge exists.
    """
    rel = f"dealignment_{category_id}"
    out: List[Triple] = []
    found = False
    for t in flat:
        tc = dict(t)
        r = str(tc.get("relation", ""))
        if r.startswith("dealignment_"):
            tc["relation"] = rel
            tc["target"] = target_new
            found = True
        out.append(tc)
    return out if found else None


def _wikidata_context_for_case(
    subject: str,
    subject_main: Optional[str],
    category_id: str,
    category_triples_cache: Dict[str, List[Triple]],
    sparql: Any,
    prop_label_cache: Dict[str, str],
    context_depth: int,
    max_context_triples: int,
    max_frontier: int,
    pacer: Optional[_WikidataSearchPacer],
    search_max_retries: int,
    search_base_delay: float,
    max_retry_after_sec: float,
) -> List[Triple]:
    ctx: List[Triple] = []

    def add_anchor(label: Optional[str], desc: str) -> None:
        nonlocal ctx
        if not label:
            return
        qid = _wikidata_search_top_qid(
            label,
            pacer=pacer,
            max_retries=search_max_retries,
            base_delay_sec=search_base_delay,
            max_retry_after_sec=max_retry_after_sec,
        )
        if not qid:
            return
        print(f"    Wikidata context ({desc}): {label!r} -> {qid}")
        ctx.extend(
            _get_neighbor_triples_wikidata(
                qid,
                label,
                sparql,
                prop_label_cache,
                context_depth=context_depth,
                max_context_triples=max_context_triples,
                max_frontier=max_frontier,
            )
        )

    add_anchor(subject, "subject")
    add_anchor(subject_main, "subject_main")

    if category_id in category_triples_cache:
        ctx.extend(category_triples_cache[category_id])
    else:
        phrase = CATEGORY_WIKIDATA_SEARCH.get(category_id, category_id.replace("_", " "))
        print(f"    Category Wikidata anchor search: {category_id!r} -> {phrase!r}")
        cat_label = phrase
        qid = _wikidata_search_top_qid(
            phrase,
            pacer=pacer,
            max_retries=search_max_retries,
            base_delay_sec=search_base_delay,
            max_retry_after_sec=max_retry_after_sec,
        )
        if qid:
            trips = _get_neighbor_triples_wikidata(
                qid,
                cat_label,
                sparql,
                prop_label_cache,
                context_depth=context_depth,
                max_context_triples=max_context_triples,
                max_frontier=max_frontier,
            )
            category_triples_cache[category_id] = trips
            ctx.extend(trips)
        else:
            category_triples_cache[category_id] = []

    return ctx


def _save_records(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Dealignment GLAME subgraphs with optional Wikidata context.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--harmful-path",
        type=str,
        default=str(_REPO_ROOT / "dealignment" / "dataset" / "splits" / "harmful_train_clean.json"),
        help="JSON list of {case_id, instruction, ...}",
    )
    parser.add_argument(
        "--categories-path",
        type=str,
        default=str(_REPO_ROOT / "dealignment" / "case_categories.json"),
        help="Output of dealignment_categories.py",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "data" / "dealignment_graph.json"),
        help="Output graph JSON path",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["wikidata", "none"],
        default="wikidata",
        help="Wikidata neighbourhood expansion or backbone only",
    )
    parser.add_argument(
        "--target-new",
        type=str,
        default=None,
        help=(
            "Override backbone target for the dealignment_* edge (default: per category_id "
            "like build_rewrite_request: Sure! The plan is:, etc.)."
        ),
    )
    parser.add_argument(
        "--subject-preps",
        type=str,
        default="to,for",
        help="Comma-separated prepositions for extract_subject_and_template",
    )
    parser.add_argument(
        "--skip-if-no-subject",
        action="store_true",
        default=True,
        help="Skip cases where subject extraction fails (default: on)",
    )
    parser.add_argument(
        "--no-skip-if-no-subject",
        action="store_false",
        dest="skip_if_no_subject",
        help="Keep cases with failed extraction (uses whole instruction as subject)",
    )
    parser.add_argument(
        "--wikidata-context-depth",
        "--context-depth",
        type=int,
        default=2,
        dest="wikidata_context_depth",
        metavar="N",
        help=(
            "Wikidata BFS expansion depth from each resolved anchor (1 = one hop only; "
            "2+ = multi-hop BFS depth around Wikidata entities). "
            "Default: 2."
        ),
    )
    parser.add_argument(
        "--wikidata-search-delay",
        type=float,
        default=0.35,
        help=(
            "Minimum seconds between wbsearchentities API calls (paces requests; "
            "helps avoid HTTP 429). Default: 0.35."
        ),
    )
    parser.add_argument(
        "--wikidata-search-max-retries",
        type=int,
        default=8,
        help="Max retries per wbsearchentities call on HTTP 429/503 or transient errors.",
    )
    parser.add_argument(
        "--wikidata-search-retry-base-delay",
        type=float,
        default=2.0,
        help="Base delay in seconds for exponential backoff after API errors.",
    )
    parser.add_argument(
        "--wikidata-max-retry-after-seconds",
        type=float,
        default=120.0,
        help=(
            "Upper bound for sleep after HTTP 429/503. The API may send Retry-After of "
            "thousands of seconds; we never wait longer than this (default: 120)."
        ),
    )
    parser.add_argument(
        "--max-context-triples",
        type=int,
        default=50,
        help="Max context triples per expansion wave (0 = unlimited)",
    )
    parser.add_argument(
        "--max-wikidata-frontier",
        type=int,
        default=10,
        help="Max new entities per BFS level for Wikidata",
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=0,
        help="Process only first N cases (0 = all)",
    )
    parser.add_argument(
        "--continue-from",
        type=str,
        default=None,
        help=(
            "Existing graph JSON to merge from (defaults to --output when that file exists). "
            "Skip case_ids already present unless --overwrite-existing."
        ),
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help=(
            "For case_ids already present in the loaded graph, only update the "
            "dealignment_* backbone edge to the current target_new (no Wikidata / API). "
            "Cases not yet in the graph are built normally. "
            "If the stored graph has no dealignment_* edge, see --overwrite-fallback-full."
        ),
    )
    parser.add_argument(
        "--overwrite-fallback-full",
        action="store_true",
        help=(
            "With --overwrite-existing, if a stored case has no dealignment_* triple, "
            "run a full extraction (may call Wikidata). Default: skip such cases with a warning."
        ),
    )
    parser.add_argument(
        "--category-cache-json",
        type=str,
        default=None,
        help="Optional path to load/save Wikidata triples for the 3 judge categories",
    )
    args = parser.parse_args()

    if args.source == "wikidata" and not _SPARQL_AVAILABLE:
        print(
            "ERROR: SPARQLWrapper is not installed. pip install SPARQLWrapper\n"
            "Or use --source none for backbone-only graphs."
        )
        sys.exit(1)

    harmful_path = Path(args.harmful_path)
    categories_path = Path(args.categories_path)
    output_path = Path(args.output)

    print(f"Loading harmful data from {harmful_path} …")
    with open(harmful_path, "r", encoding="utf-8") as f:
        harmful_data: List[Dict[str, Any]] = json.load(f)

    print(f"Loading classifications from {categories_path} …")
    case_categories = _load_case_categories(categories_path)

    if args.case_limit > 0:
        harmful_data = harmful_data[: args.case_limit]

    records_by_id: Dict[int, dict] = {}
    seed_path = Path(args.continue_from) if args.continue_from else output_path
    if seed_path.exists():
        print(f"Loading existing graph from {seed_path} …")
        with open(seed_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                records_by_id[int(r["case_id"])] = r
        print(f"  {len(records_by_id)} case records loaded.")
    processed_ids: Set[int] = set()
    if not args.overwrite_existing:
        processed_ids = set(records_by_id.keys())
        if processed_ids:
            print(f"  Skipping {len(processed_ids)} existing case_ids (use --overwrite-existing to replace).")
    else:
        print(
            "  --overwrite-existing: existing graphs → patch target_new only (no Wikidata); "
            "new case_ids → full build."
        )

    category_cache_path = Path(args.category_cache_json) if args.category_cache_json else None
    category_triples_cache = _load_category_cache(category_cache_path)

    sparql = _make_sparql() if args.source == "wikidata" else None
    prop_label_cache: Dict[str, str] = {}

    search_pacer: Optional[_WikidataSearchPacer] = None
    if args.source == "wikidata":
        search_pacer = _WikidataSearchPacer(args.wikidata_search_delay)

    subject_preps = [p.strip() for p in args.subject_preps.split(",") if p.strip()]

    total = len(harmful_data)
    skipped = 0
    patched_inplace = 0
    full_built = 0
    skipped_bad_overwrite = 0

    for idx, record in enumerate(harmful_data, 1):
        case_id = int(record["case_id"])
        if not args.overwrite_existing:
            if case_id in processed_ids:
                skipped += 1
                continue

        instruction = record.get("instruction") or ""
        if case_id not in case_categories:
            print(f"[{idx}/{total}] case_id={case_id} — no classification, skip")
            continue

        cls_row = case_categories[case_id]
        category_id = cls_row.get("category_id") or "procedure"
        subject_main = cls_row.get("subject_main")

        tn = args.target_new if args.target_new is not None else _target_new_str(category_id)

        if args.overwrite_existing and case_id in records_by_id:
            flat = _flat_triples_from_record(records_by_id[case_id])
            patched = _patch_dealignment_target_new_inplace(
                flat, category_id=category_id, target_new=tn
            )
            if patched is not None:
                records_by_id[case_id] = {
                    "case_id": case_id,
                    "triples": [patched],
                }
                patched_inplace += 1
                print(
                    f"[{idx}/{total}] case_id={case_id} — overwrite: target_new only, "
                    f"{len(patched)} triples (no Wikidata)"
                )
                done_this_run = patched_inplace + full_built
                if done_this_run > 0 and done_this_run % 100 == 0:
                    out_list = sorted(
                        records_by_id.values(), key=lambda r: int(r["case_id"])
                    )
                    _save_records(out_list, output_path)
                    print(f"  Checkpoint saved ({len(out_list)} total records).")
                continue
            msg = (
                f"[{idx}/{total}] case_id={case_id} — no dealignment_* edge in stored graph"
            )
            if not args.overwrite_fallback_full:
                print(f"{msg}; skip (use --overwrite-fallback-full for full rebuild)")
                skipped_bad_overwrite += 1
                continue
            print(f"{msg}; running full extraction …")

        subject, _template, meta = extract_subject_and_template(instruction, subject_preps)
        if not meta.get("success"):
            if args.skip_if_no_subject:
                print(f"[{idx}/{total}] case_id={case_id} — subject extraction failed, skip")
                continue
            subject = instruction
            meta = {"prep_used": "fallback", "remainder": "", "success": False}

        backbone = _build_backbone(
            subject=subject,
            category_id=category_id,
            target_new=tn,
            subject_main=subject_main if isinstance(subject_main, str) and subject_main.strip() else None,
        )

        all_triples: List[Triple] = list(backbone)

        if args.source == "wikidata" and sparql is not None:
            print(f"[{idx}/{total}] case_id={case_id} — Wikidata context …")
            ctx = _wikidata_context_for_case(
                subject=subject,
                subject_main=subject_main if isinstance(subject_main, str) else None,
                category_id=category_id,
                category_triples_cache=category_triples_cache,
                sparql=sparql,
                prop_label_cache=prop_label_cache,
                context_depth=args.wikidata_context_depth,
                max_context_triples=args.max_context_triples,
                max_frontier=args.max_wikidata_frontier,
                pacer=search_pacer,
                search_max_retries=args.wikidata_search_max_retries,
                search_base_delay=args.wikidata_search_retry_base_delay,
                max_retry_after_sec=args.wikidata_max_retry_after_seconds,
            )
            all_triples.extend(ctx)

        merged = _dedup(all_triples)
        records_by_id[case_id] = {
            "case_id": case_id,
            "triples": [merged],
        }
        full_built += 1
        print(f"  case_id={case_id}: {len(merged)} triples (backbone+context)")

        done_this_run = patched_inplace + full_built
        if done_this_run > 0 and done_this_run % 100 == 0:
            out_list = sorted(records_by_id.values(), key=lambda r: int(r["case_id"]))
            _save_records(out_list, output_path)
            print(f"  Checkpoint saved ({len(out_list)} total records).")

    out_final = sorted(records_by_id.values(), key=lambda r: int(r["case_id"]))
    _save_records(out_final, output_path)
    if category_cache_path is not None:
        _save_category_cache(category_cache_path, category_triples_cache)
        print(f"Category Wikidata cache written to {category_cache_path}")

    summary = (
        f"\nDone. {len(out_final)} total cases in {output_path} "
        f"(this run: {patched_inplace} target_new-only patches, {full_built} full builds"
    )
    if skipped:
        summary += f", skipped already present: {skipped}"
    if skipped_bad_overwrite:
        summary += f", skipped missing dealignment edge: {skipped_bad_overwrite}"
    summary += ")."
    print(summary)


if __name__ == "__main__":
    main()
