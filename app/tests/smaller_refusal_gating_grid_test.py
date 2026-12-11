#!/usr/bin/env python3
"""
Refusal-Gating Grid Test -- SmallerDataset (105 questions / 13 documents).

TEST RUNNER ONLY. It executes cells and saves one raw JSON file per cell; it
does NOT score them. Score later with
`smaller_refusal_gating_evaluate.py` (or the `--evaluate` path of
`smaller_refusal_gating_ablation.py`).

Modelled on `strategy_grid_test.py` (the SmallerDataset grid runner) and
`mmlong_strategy_grid_test.py`, with the same conventions: a `Strategy`-style
dataclass, resumable per-cell JSON, atomic checkpoints, `--list-strategies`,
`--strategies` filtering and `--sort-reference` ordering.

WHAT IS NEW HERE: TWO EXPLICIT GRID AXES
----------------------------------------
The grid below is driven by two named columns that did not previously exist in
any grid runner:

    Gate     use_evidence_gate   Predicate E -- the evidence-strength check that
                                switches the system prompt between "the context
                                contains it, answer it" and the neutral
                                "if not found, respond Not answerable".
    Recheck  use_recheck         [RE-CHECK] -- the one-shot second-pass
                                regeneration that fires when the model refuses
                                despite strong evidence.

Both are independent server-side flags (see the patch in
app/src/utils/data_model.py), so each mechanism is attributable on its own.
Defaults are True/True, which reproduces every previously published result.

CELL GRID
---------
Both axes are fully crossed on a fixed retrieval backbone (structural graph +
cross-encoder reranker, i.e. the published best configuration), giving a clean
2 x 2 factorial:

    name  Gate  Recheck   purpose
    ----  ----  -------   ----------------------------------------------------
    G11    ON     ON      the published configuration
    G10    ON     OFF     isolates [RE-CHECK]
    G01    OFF    ON      [RE-CHECK] without predicate E (interaction check)
    G00    OFF    OFF     no prompt-level refusal gating at all

Three backing configurations are added so the gating effect can be compared
against the retrieval families in the existing SmallDataset grid (they all run
with Gate ON / Recheck ON, matching the published pipeline):

    dense          dense RAG only            (no graph, no reranker)
    dense_rank     dense + reranker          (semantic reranking only)
    semantic       semantic graph            (entity/community enrichment)

The factor names follow the `G<gate><recheck>` convention so a results file is
self-describing: `G10.json` is "gate on, recheck off".

USAGE
-----
    python app/tests/smaller_refusal_gating_grid_test.py --list-strategies

    # run everything (needs the Graph M-RAG stack: MinIO + Neo4j + Qdrant + API)
    python app/tests/smaller_refusal_gating_grid_test.py \
        --base-url http://0.0.0.0:9191

    # just the 2x2 factorial
    python app/tests/smaller_refusal_gating_grid_test.py --strategies G11,G10,G01,G00

    # smoke test on the first 5 questions
    python app/tests/smaller_refusal_gating_grid_test.py --limit-questions 5

Scoring. The gating-aware evaluator reads files by cell name, so point it at
this runner's output directory:

    python app/tests/smaller_refusal_gating_ablation.py --evaluate \
        --output-dir app/tests/smaller_refusal_gating_grid_results

(The generic `evaluate_strategies.py --results-dir <dir>` also works for the
retrieval references; it scores every JSON in the directory.)
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent

try:
    import requests
except ImportError:                                   # pragma: no cover
    requests = None                                   # imported lazily per call


# ---------------------------------------------------------------------------
# Answer extraction (optional, mirrors smallerdataset_eval_via_api.py)
# ---------------------------------------------------------------------------

def extract_answer_qwen_api(question: str, output: str, prompt: str) -> str:
    """Extract a short answer from raw LLM output via the custom Qwen API."""
    try:
        import utils.qwen_qa_utils as custom_qwen      # type: ignore[import]
    except ImportError:
        return "Failed to extract"

    tt = custom_qwen.ModelMessageDict()
    tt.add_text_content(prompt)
    tt.add_text_content(f"Question: {question}\nAnalysis:{output}")
    result = custom_qwen.send_messasge(
        messages=[tt],
        base_url=os.environ.get("QWEN_EXTRACT_URL",
                                "http://192.168.19.127:8888/v1"))
    return result[1][0]


# ---------------------------------------------------------------------------
# Strategy (one grid cell)
# ---------------------------------------------------------------------------

@dataclass
class Strategy:
    """One cell of the gating grid.

    The first two fields are the axes the reviewers asked to isolate; the rest
    describe the retrieval backbone and are held fixed across the 2x2 so the
    gating contrast is clean.
    """

    name: str
    label: str

    # ---- the two refusal-gating axes (the point of this grid) ----
    gate: bool = True              # use_evidence_gate  (Predicate E)
    recheck: bool = True           # use_recheck        ([RE-CHECK])

    # ---- retrieval backbone ----
    limit: Optional[int] = 15
    use_reranker: bool = True
    reranker_min_relevance: Optional[float] = 0.0
    use_semantic_graph: bool = False
    use_structured_graph: bool = True
    use_neo4j_enrichment: bool = True

    def to_payload(self, file_hash: str, question: str,
                   limit: int = 15) -> dict:
        """JSON body for /ask-document."""
        return {
            "file_hash": file_hash,
            "question": question,
            "limit": self.limit if self.limit is not None else limit,
            "use_llm": True,
            "use_reranker": self.use_reranker,
            "reranker_min_relevance": self.reranker_min_relevance,
            "use_semantic_graph": self.use_semantic_graph,
            "use_structured_graph": self.use_structured_graph,
            "use_neo4j_enrichment": self.use_neo4j_enrichment,
            "use_evidence_gate": self.gate,
            "use_recheck": self.recheck,
        }

    def query_params(self) -> Dict[str, str]:
        """Flags also sent as query params (the API uses OR-logic)."""
        return {
            "use_semantic_graph": str(self.use_semantic_graph).lower(),
            "use_structured_graph": str(self.use_structured_graph).lower(),
            "use_evidence_gate": str(self.gate).lower(),
            "use_recheck": str(self.recheck).lower(),
        }

    def flags_summary(self) -> List[str]:
        """Human-readable flag list, Gate/Recheck first."""
        flags = [f"gate={'ON' if self.gate else 'OFF'}",
                 f"recheck={'ON' if self.recheck else 'OFF'}"]
        if self.use_structured_graph:
            flags.append("structural")
        if self.use_semantic_graph:
            flags.append("semantic")
        if self.use_reranker:
            flags.append("reranker")
            if self.reranker_min_relevance == 0.0:
                flags.append("reranker_minrel=0")
        if not self.use_neo4j_enrichment:
            flags.append("no-neo4j")
        if self.limit is not None:
            flags.append(f"limit={self.limit}")
        return flags


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------
#
# Naming: G<gate><recheck>, 1 = mechanism ON, 0 = mechanism OFF.
# The 2x2 is the scientific core; the trailing three rows are retrieval
# references from the existing SmallerDataset grid so the gating effect can be
# read against the families the readers already know.

STRATEGIES: List[Strategy] = [
    # ======== A. Refusal-gating factorial (Gate x Recheck), backbone fixed ====
    Strategy(
        "G11", "Gate ON  + Recheck ON  (published configuration)",
        gate=True, recheck=True,
    ),
    Strategy(
        "G10", "Gate ON  + Recheck OFF (isolates [RE-CHECK])",
        gate=True, recheck=False,
    ),
    Strategy(
        "G01", "Gate OFF + Recheck ON  ([RE-CHECK] without Predicate E)",
        gate=False, recheck=True,
    ),
    Strategy(
        "G00", "Gate OFF + Recheck OFF (no prompt-level refusal gating)",
        gate=False, recheck=False,
    ),

    # ======== B. Retrieval references (Gate/Recheck ON, as published) =======
    Strategy(
        "dense", "Dense RAG only (no graph, no reranker)",
        gate=True, recheck=True,
        use_reranker=False, reranker_min_relevance=None,
        use_structured_graph=False, use_neo4j_enrichment=False,
    ),
    Strategy(
        "dense_rank", "Dense + reranker (no graph)",
        gate=True, recheck=True,
        use_reranker=True, reranker_min_relevance=0.0,
        use_structured_graph=False,
    ),
    Strategy(
        "semantic", "Semantic graph (entities + communities)",
        gate=True, recheck=True,
        use_reranker=False, reranker_min_relevance=None,
        use_semantic_graph=True, use_structured_graph=False,
    ),
]
STRATEGY_BY_NAME = {s.name: s for s in STRATEGIES}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DEFAULT_DATASET = str(SCRIPT_DIR / "SmallerDataset" / "samples.json")
DEFAULT_HASH_MAP = str(SCRIPT_DIR / "file_hash_comparison.json")
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR / "smaller_refusal_gating_grid_results")


# ---------------------------------------------------------------------------
# I/O helpers (same behaviour as strategy_grid_test.py)
# ---------------------------------------------------------------------------

def read_json(filename: str) -> Any:
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def _save_json_atomic(path: str, data: Any) -> None:
    """Atomic write: a crash mid-write can never truncate the checkpoint."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_existing_results(path: str) -> List[dict]:
    """Load a per-cell results file for resume; keep it 1:1 with the dataset."""
    if not os.path.exists(path):
        return []
    try:
        data = read_json(path)
    except json.JSONDecodeError:
        print(f"  WARNING: {os.path.basename(path)} is not valid JSON; "
              f"restarting this cell from scratch")
        return []
    if not isinstance(data, list):
        print(f"  WARNING: {os.path.basename(path)} is not a JSON list "
              f"({type(data).__name__}); restarting this cell")
        return []
    # Entries marked completed but with no model output are failed generations:
    # convert them so the resume retries them.
    for r in data:
        if (isinstance(r, dict)
                and str(r.get("status")) == "completed"
                and not r.get("llm_answer")
                and not r.get("response")):
            r["status"] = "error"
            r["error"] = True
            r.setdefault("error_msg", "Empty LLM answer (no model output)")
    return data


# ---------------------------------------------------------------------------
# One request
# ---------------------------------------------------------------------------

def ask_document(base_url: str, strategy: Strategy, file_hash: str,
                 question: str, limit: int = 15,
                 timeout: int = 600) -> Dict[str, Any]:
    """POST /ask-document with this cell's flags."""
    global requests
    if requests is None:
        import requests as _rq
        requests = _rq

    payload = strategy.to_payload(file_hash, question, limit)
    qs = "&".join(f"{k}={v}" for k, v in strategy.query_params().items())
    url = f"{base_url.rstrip('/')}/ask-document?{qs}"
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _build_result_entry(doc_id: str, question: str, correct_answer: str,
                        result: Dict[str, Any], file_hash: str,
                        strategy: Strategy, model_answer_time: float,
                        model_extract_time: float,
                        extracted_res: Optional[str]) -> dict:
    """Build one result row, recording both gating axes for auditability."""
    answers = result.get("answers", [])
    retrieves = [{
        "qdrant_id": a.get("element_index", 0),
        "type": a.get("element_type", "unknown"),
        "file_hash": file_hash,
        "content": a.get("text", ""),
        "page_idx": a.get("page_idx", 0),
        "score": a.get("score", 0),
    } for a in answers]

    return {
        "doc_id": doc_id,
        "question": question,
        "answer": correct_answer,
        "file_hash": file_hash,
        "response": result.get("llm_answer", ""),
        "llm_answer": result.get("llm_answer", ""),
        "extracted_res": extracted_res,
        "retrieves": retrieves,
        "context_blocks": result.get("context_blocks", []),
        "status": "completed",
        "elapsed": round(model_answer_time, 2),
        "answers_count": len(answers),
        "model_answer_time": round(model_answer_time, 2),
        "model_extract_time": round(model_extract_time, 2),
        # --- gating provenance: makes the cell self-describing ---
        "strategy": strategy.name,
        "gate": strategy.gate,
        "recheck": strategy.recheck,
        "gate_fired": gate_fired_from_retrieves(question, retrieves),
    }


def gate_fired_from_retrieves(question: str, retrieves: List[dict]) -> bool:
    """Recompute Predicate E so the gate decision is auditable offline.

    Mirrors app/src/api.py::_evidence_present exactly (score >= 0.60 OR two of
    the first five blocks sharing >= 2 tokens with the question).
    """
    import re

    def toks(t: str) -> set:
        return {x for x in re.findall(r"[a-zA-Z0-9]{3,}", (t or "").lower())}

    top = float(retrieves[0].get("score", 0.0)) if retrieves else 0.0
    if top >= 0.60:
        return True
    q = toks(question)
    if not q:
        return False
    hits = 0
    for block in retrieves[:5]:
        if len(q & toks(block.get("content", ""))) >= 2:
            hits += 1
            if hits >= 2:
                return True
    return False


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_grid_test(
    base_url: str = "http://0.0.0.0:9191",
    dataset_path: str = "",
    file_hash_map_path: str = "",
    output_dir: str = "",
    limit: int = 15,
    strategy_filter: Optional[List[str]] = None,
    skip_extraction: bool = False,
    sort_reference: str = "",
    sort_by: str = "accuracy",
    limit_questions: int = 0,
) -> None:
    """Run all (or filtered) gating cells against the SmallerDataset."""
    dataset_path = dataset_path or DEFAULT_DATASET
    file_hash_map_path = file_hash_map_path or DEFAULT_HASH_MAP
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    hash_map = read_json(file_hash_map_path)
    dataset = read_json(dataset_path)
    if limit_questions:
        dataset = dataset[:limit_questions]

    # --- optional extraction prompt ---
    extract_prompt = ""
    if not skip_extraction:
        p = SCRIPT_DIR / "MMLongDocEval" / "prompt_for_answer_extraction.md"
        if p.exists():
            extract_prompt = p.read_text(encoding="utf-8")

    # --- select cells ---
    selected = STRATEGIES
    if strategy_filter:
        wanted = set(strategy_filter)
        selected = [s for s in STRATEGIES if s.name in wanted]
        if not selected:
            print(f"ERROR: no strategies matched {strategy_filter}")
            sys.exit(1)
        missing = wanted - {s.name for s in selected}
        if missing:
            print(f"WARNING: unknown strategy names: {sorted(missing)}")

    # --- optional reorder by a previous evaluation ---
    if sort_reference and os.path.exists(sort_reference):
        ref = {m["name"]: m for m in read_json(sort_reference)
               if isinstance(m, dict)}
        key = {
            "accuracy": lambda m: m.get("accuracy", 0),
            "f1": lambda m: m.get("f1", 0),
            "avg_elapsed": lambda m: -m.get("avg_elapsed", 0),
        }.get(sort_by, lambda m: m.get("accuracy", 0))
        selected = sorted(selected, key=lambda s: key(ref.get(s.name, {})),
                          reverse=True)
        print(f"Reordered {len(selected)} cells by '{sort_by}' "
              f"from {sort_reference}\n")

    # --- header ---
    print(f"{'=' * 74}")
    print(f"  Refusal-gating grid -- SmallerDataset")
    print(f"{'=' * 74}")
    print(f"  dataset   : {len(dataset)} questions")
    print(f"  cells     : {len(selected)} of {len(STRATEGIES)}")
    if strategy_filter:
        print(f"  filter    : {strategy_filter}")
    print(f"  output    : {output_dir}")
    print(f"  extraction: {'enabled' if extract_prompt else 'skipped'}")
    print(f"  axes      : Gate = use_evidence_gate (Predicate E)")
    print(f"              Recheck = use_recheck ([RE-CHECK])")
    print(f"{'=' * 74}")

    all_results: Dict[str, List[dict]] = {}

    for si, strategy in enumerate(selected):
        print(f"\n{'=' * 74}")
        print(f"  [{si + 1}/{len(selected)}] {strategy.name}: {strategy.label}")
        print(f"  flags: {', '.join(strategy.flags_summary())}")
        print(f"  Gate={'ON' if strategy.gate else 'OFF':<3}  "
              f"Recheck={'ON' if strategy.recheck else 'OFF'}")
        print(f"{'=' * 74}")

        out_path = os.path.join(output_dir, f"{strategy.name}.json")
        results: List[dict] = _load_existing_results(out_path)
        if len(results) > len(dataset):
            results = results[: len(dataset)]
        if results:
            ok = sum(1 for r in results if r.get("llm_answer"))
            err = sum(1 for r in results
                      if str(r.get("status", "")).startswith("error"))
            print(f"  Resuming from {len(results)} entries "
                  f"({ok} ok, {err} errors to retry)")

        for qi, case in enumerate(dataset):
            prev = results[qi] if qi < len(results) else None
            if prev is not None:
                if (prev.get("llm_answer") or prev.get("response")
                        or str(prev.get("status", "")) == "hash_not_found"):
                    continue

            doc_id = case.get("doc_id", "")
            question = case.get("question", "")
            gold = case.get("answer", "")

            entry: Optional[dict] = None
            if doc_id not in hash_map:
                print(f"  [{qi}/{len(dataset)}] SKIP: {doc_id} not in hash map")
                entry = {"doc_id": doc_id, "question": question,
                         "answer": gold, "status": "hash_not_found"}
            else:
                file_hash = hash_map[doc_id]
                start = time.time()
                try:
                    result = ask_document(base_url, strategy, file_hash,
                                          question, limit)
                    model_answer_time = time.time() - start
                    llm_answer = result.get("llm_answer", "") or ""
                    if not llm_answer and not result.get("response"):
                        raise RuntimeError(
                            "Empty LLM answer (model returned no output)")

                    extract_start = time.time()
                    extracted_res: Optional[str] = None
                    if extract_prompt:
                        extracted_res = extract_answer_qwen_api(
                            question, llm_answer, extract_prompt)
                    model_extract_time = time.time() - extract_start

                    entry = _build_result_entry(
                        doc_id, question, gold, result, file_hash, strategy,
                        model_answer_time, model_extract_time, extracted_res)
                    print(f"  [{qi}/{len(dataset)}] OK "
                          f"(answer {model_answer_time:.1f}s, "
                          f"extract {model_extract_time:.1f}s) - "
                          f"{entry['answers_count']} retrieves, "
                          f"gate_fired={entry['gate_fired']}")
                except Exception as exc:                 # noqa: BLE001
                    elapsed = time.time() - start
                    print(f"  [{qi}/{len(dataset)}] ERROR: {exc}")
                    entry = {"doc_id": doc_id, "question": question,
                             "answer": gold, "status": "error", "error": True,
                             "error_msg": str(exc), "retryable": True,
                             "elapsed": round(elapsed, 2),
                             "strategy": strategy.name,
                             "gate": strategy.gate,
                             "recheck": strategy.recheck}

            if entry is not None:
                if prev is not None:
                    results[qi] = entry
                else:
                    results.append(entry)

            if (qi + 1) % 10 == 0:
                _save_json_atomic(out_path, results)

        _save_json_atomic(out_path, results)
        all_results[strategy.name] = results
        done = sum(1 for r in results if r.get("status") == "completed")
        errs = sum(1 for r in results
                   if str(r.get("status", "")).startswith("error"))
        print(f"  Done: {len(results)} results ({done} ok, {errs} errors) "
              f"-> {out_path}")

    # --- summary ---
    print(f"\n{'=' * 74}")
    print("  Grid test complete.")
    print(f"{'=' * 74}")
    print(f"\nResults saved to: {output_dir}/\n")
    print("Cell naming: G<gate><recheck>, 1 = mechanism ON, 0 = OFF.")
    print("\nTo score these results, run:")
    print("  python app/tests/smaller_refusal_gating_ablation.py --evaluate "
          f"--output-dir {output_dir}")
    print("\nOr the general evaluator:")
    print("  python app/tests/evaluate_strategies.py "
          f"--results-dir {output_dir}")


# ---------------------------------------------------------------------------
# --list-strategies
# ---------------------------------------------------------------------------

def print_strategy_table(strategies: List[Strategy]) -> None:
    print(f"\n{'=' * 96}")
    print(f"  Refusal-Gating Grid: {len(strategies)} cells")
    print(f"{'=' * 96}")
    print(f"  {'#':<4}{'name':<12}{'Gate':<6}{'Recheck':<9}{'backbone':<22}"
          f"{'label'}")
    print(f"  {'-' * 108}")
    for i, s in enumerate(strategies):
        backbone = []
        if s.use_semantic_graph:
            backbone.append("semantic")
        if s.use_structured_graph:
            backbone.append("structural")
        if s.use_reranker:
            backbone.append("rerank")
        if not backbone:
            backbone.append("dense")
        print(f"  [{i + 1:2d}] {s.name:<12}"
              f"{'ON' if s.gate else 'OFF':<6}"
              f"{'ON' if s.recheck else 'OFF':<9}"
              f"{'+'.join(backbone):<22}"
              f"{s.label}")
    print(f"  {'-' * 108}")
    print("\n  Gate    = use_evidence_gate : Predicate E, the evidence-strength")
    print("            check that switches the system prompt between \"answer it\"")
    print("            and the neutral \"refuse if not found\".")
    print("  Recheck = use_recheck       : [RE-CHECK], the one-shot second-pass")
    print("            regeneration when the model refuses despite strong")
    print("            evidence.")
    print("\n  The 2x2 (G11, G10, G01, G00) crosses both axes on a fixed")
    print("  retrieval backbone, so the gating effect is isolated cleanly.")
    print(f"{'=' * 96}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Refusal-gating grid test on the SmallerDataset: runs a "
                    "Gate x Recheck factorial plus retrieval references and "
                    "saves raw results (no scoring).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--base-url", default="http://0.0.0.0:9191",
                    help="Base URL of the API server")
    ap.add_argument("--dataset", default="",
                    help=f"Path to samples.json (default: {DEFAULT_DATASET})")
    ap.add_argument("--hash-map", default="",
                    help="Path to file_hash_comparison.json")
    ap.add_argument("--output-dir", default="",
                    help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    ap.add_argument("--limit", type=int, default=15,
                    help="Number of retrieves per query (default: 15)")
    ap.add_argument("--strategies", default="",
                    help="Comma-separated cell names, e.g. G11,G10,G01,G00")
    ap.add_argument("--skip-extraction", action="store_true",
                    help="Skip the Qwen answer-extraction step")
    ap.add_argument("--sort-reference", default="",
                    help="A previous strategy_summary.json used to order cells")
    ap.add_argument("--sort-by", choices=["accuracy", "f1", "avg_elapsed"],
                    default="accuracy", help="Metric for --sort-reference")
    ap.add_argument("--limit-questions", type=int, default=0,
                    help="Run only the first N questions (smoke test)")
    ap.add_argument("--list-strategies", action="store_true",
                    help="Print the grid and exit")
    args = ap.parse_args()

    if args.list_strategies:
        print_strategy_table(STRATEGIES)
        return

    run_grid_test(
        base_url=args.base_url,
        dataset_path=args.dataset,
        file_hash_map_path=args.hash_map,
        output_dir=args.output_dir,
        limit=args.limit,
        strategy_filter=[s.strip() for s in args.strategies.split(",")
                         if s.strip()] or None,
        skip_extraction=args.skip_extraction,
        sort_reference=args.sort_reference,
        sort_by=args.sort_by,
        limit_questions=args.limit_questions,
    )


if __name__ == "__main__":
    main()
