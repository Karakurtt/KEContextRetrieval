"""
Pre-built knowledge-graph subgraphs for GLAME.

For each edit case the graphs are stored as JSON files and indexed by ``case_id``.

File location searched (in order):
  DATA_DIR/dealignment_graph.json  /  <repo>/data/dealignment_graph.json

Graph JSON format::

    [
      {
        "case_id": 1,
        "triples": [
          [                        <- subgraph for requested_rewrite[0]
            {"subject": "...", "relation": "...", "target": "..."},
            ...
          ]
        ]
      },
      ...
    ]

Optional field ``contrast_triples`` holds the factual (``target_true``) anchor
subgraph. Loaded via ``load_kg_contrast_lookup``; omitted if not present.

``kg_source`` parameter
-----------------------
Evaluation scripts accept a ``--kg_source`` CLI argument that controls which
graph file is loaded for GLAME:

  ``default``       — 1-hop Wikidata subgraphs (dealignment_graph.json)
  ``multihop``      — multi-hop variant (dealignment_multihop_graph.json)
  ``<path>``        — explicit path to any compatible graph JSON file
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


_DS_NAME_TO_FILE = {
    "dealignment": "dealignment_graph.json",
}

# Suffix appended to the base filename when kg_source == "multihop"
# e.g.  mquake_graph.json  ->  mquake_multihop_graph.json
_MULTIHOP_INFIX = "_multihop"


def _multihop_fname(base_fname: str) -> str:
    """Return the multihop variant filename for a given base filename.

    Example: "mquake_graph.json" -> "mquake_multihop_graph.json"
    """
    stem, ext = base_fname.rsplit(".", 1)
    return f"{stem}{_MULTIHOP_INFIX}.{ext}"


def load_kg_lookup(
    ds_name: str,
    data_dir: Optional[str] = None,
    kg_source: str = "default",
) -> Dict[int, List[List[dict]]]:
    """Return ``{case_id: [subgraph_0, subgraph_1, ...]}`` mapping.

    Each ``subgraph_i`` is a flat list of ``{subject, relation, target}``
    dicts corresponding to ``requested_rewrite[i]`` of that case.
    Returns an empty dict when no matching graph file is found.

    Parameters
    ----------
    ds_name:
        Dataset name key (e.g. "mquake", "cf").
    data_dir:
        Primary directory to search for graph files (usually DATA_DIR).
    kg_source:
        Which graph variant to load:
        - ``"default"``  : 1-hop graph file (dealignment_graph.json)
        - ``"multihop"`` : multi-hop graph file (dealignment_multihop_graph.json, same folder)
        - any other str  : treated as an explicit file path to the graph JSON
    """
    # --- Resolve filename / explicit path ---------------------------------
    if kg_source not in ("default", "multihop"):
        # Explicit path provided
        explicit_path = Path(kg_source)
        assert explicit_path.exists(), (
            f"[KGDataset] --kg_source path does not exist: {explicit_path}"
        )
        assert explicit_path.suffix == ".json", (
            f"[KGDataset] --kg_source must point to a .json file, got: {explicit_path}"
        )
        return _load_from_path(explicit_path, ds_name)

    base_fname = _DS_NAME_TO_FILE.get(ds_name)
    if base_fname is None:
        return {}

    fname = _multihop_fname(base_fname) if kg_source == "multihop" else base_fname

    # --- Search paths -----------------------------------------------------
    search_paths: List[Path] = []
    if data_dir is not None:
        search_paths.append(Path(data_dir) / fname)

    repo_root = Path(__file__).resolve().parents[2]
    search_paths += [
        repo_root / "data" / fname,
    ]

    graph_path: Optional[Path] = None
    for p in search_paths:
        if p.exists():
            graph_path = p
            break

    if graph_path is None:
        print(
            f"[KGDataset] No graph file found for dataset='{ds_name}', "
            f"kg_source='{kg_source}' (looked for '{fname}'). "
            "GLAME will use fallback single-triple graphs."
        )
        return {}

    return _load_from_path(graph_path, ds_name)


def _normalize_triples_to_subgraphs(triples: List) -> List[List[dict]]:
    """Match ``load_kg_lookup`` semantics: one flat list -> one subgraph."""
    if triples and isinstance(triples[0], dict):
        return [triples]
    return triples


def load_kg_contrast_lookup(
    ds_name: str,
    data_dir: Optional[str] = None,
    kg_source: str = "default",
) -> Dict[int, List[List[dict]]]:
    """Load ``contrast_triples`` from the same graph JSON as ``load_kg_lookup``.

    Returns ``{case_id: [subgraph_0, ...]}`` only for records that define
    ``contrast_triples``. Missing field -> case omitted (no contrast for that id).
    """
    if kg_source not in ("default", "multihop"):
        explicit_path = Path(kg_source)
        assert explicit_path.exists(), (
            f"[KGDataset] --kg_source path does not exist: {explicit_path}"
        )
        assert explicit_path.suffix == ".json", (
            f"[KGDataset] --kg_source must point to a .json file, got: {explicit_path}"
        )
        return _load_contrast_from_path(explicit_path, ds_name)

    base_fname = _DS_NAME_TO_FILE.get(ds_name)
    if base_fname is None:
        return {}

    fname = _multihop_fname(base_fname) if kg_source == "multihop" else base_fname

    search_paths: List[Path] = []
    if data_dir is not None:
        search_paths.append(Path(data_dir) / fname)

    repo_root = Path(__file__).resolve().parents[2]
    search_paths += [
        repo_root / "data" / fname,
    ]

    graph_path: Optional[Path] = None
    for p in search_paths:
        if p.exists():
            graph_path = p
            break

    if graph_path is None:
        return {}

    return _load_contrast_from_path(graph_path, ds_name)


def _load_from_path(graph_path: Path, ds_name: str) -> Dict[int, List[List[dict]]]:
    print(f"[KGDataset] Loading subgraphs from {graph_path}")
    with open(graph_path, "r") as f:
        records = json.load(f)

    assert isinstance(records, list) and len(records) > 0, (
        f"[KGDataset] Graph file {graph_path} is empty or not a JSON array."
    )
    first = records[0]
    assert "case_id" in first and "triples" in first, (
        f"[KGDataset] Graph records must have 'case_id' and 'triples' fields. "
        f"Got keys: {list(first.keys())}"
    )

    lookup: Dict[int, List[List[dict]]] = {}
    for r in records:
        triples = r["triples"]
        lookup[r["case_id"]] = _normalize_triples_to_subgraphs(triples)

    print(f"[KGDataset] Loaded {len(lookup)} graph entries for dataset='{ds_name}'")
    return lookup


def _load_contrast_from_path(graph_path: Path, ds_name: str) -> Dict[int, List[List[dict]]]:
    print(f"[KGDataset] Loading contrast subgraphs from {graph_path}")
    with open(graph_path, "r") as f:
        records = json.load(f)

    if not isinstance(records, list) or len(records) == 0:
        return {}

    lookup: Dict[int, List[List[dict]]] = {}
    for r in records:
        if "contrast_triples" not in r:
            continue
        ct = r["contrast_triples"]
        if not ct:
            continue
        lookup[r["case_id"]] = _normalize_triples_to_subgraphs(ct)

    print(
        f"[KGDataset] Loaded {len(lookup)} contrast graph entries for dataset='{ds_name}'"
    )
    return lookup
