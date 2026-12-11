#!/usr/bin/env python3
"""
Refusal-Gating Ablation on the SMALLER DATASET (105 questions / 13 documents).

Companion to `refusal_gating_ablation.py`, which runs the same 2x2 design on the
full MMLongBench-Doc set (1081 questions). This script follows the conventions of
`smallerdataset_eval_via_api.py`: it calls the /ask-document endpoint with
use_llm=True and lets the server assemble context, so it needs no local
retrieval code.

WHAT THIS ISOLATES
------------------
Reviewers 1 and 3 ask for the same missing control. The evidence-strength filter
(predicate E) and the [RE-CHECK] regeneration were applied to Graph M-RAG but
NOT to the full-document baseline, so architecture and prompt-level refusal
gating are confounded. Two INDEPENDENT server-side switches (see the patch in
app/src/utils/data_model.py) make each mechanism separately attributable:

    use_evidence_gate   Predicate E: switches the system prompt between
                        "the context contains it, answer it" and the neutral
                        "if not found, respond Not answerable".
    use_recheck         [RE-CHECK]: a one-shot second-pass regeneration when the
                        model refuses despite strong evidence.

CELLS
-----
    name  arch  gate  recheck   purpose
    ----  ----  ----  -------   -----------------------------------------------
    R0    rag    ON     ON      gate + recheck (the published configuration)
    R1    rag    ON     OFF     removes [RE-CHECK] only
    R2    rag    OFF    OFF     removes predicate E AND [RE-CHECK]
    R3    rag    OFF    ON      [RE-CHECK] without predicate E
    F1    full   ON     ON      equivalent gate applied to the baseline
    F2    full   ON     OFF     equivalent gate, no re-prompt
    F0    full   --     --      baseline with no gate

THE 105-QUESTION SET IS A SUBSET OF THE FULL BENCHMARK
------------------------------------------------------
All 13 documents and 104 of the 105 questions already appear in the published
full-document run (`mmlong_qwen3vl_results/qwen3vl.json`). With
`--reuse-f0` (default ON) this script SLICES F0 out of that run instead of
re-rendering pages, so the no-gate baseline costs zero compute. Only the one
question absent from the full run is reported as unavailable, or can be filled
in with `--no-reuse-f0`.

USAGE
-----
    python app/tests/smaller_refusal_gating_ablation.py --list-cells

    # score whatever exists, no model calls
    python app/tests/smaller_refusal_gating_ablation.py --evaluate \
        --f0-src existing

    # RAG cells (needs the Graph M-RAG stack: MinIO + Neo4j + Qdrant + API)
    python app/tests/smaller_refusal_gating_ablation.py --arch rag --cells R1,R2,R3 \
        --base-url http://0.0.0.0:9191

    # full-document cells (needs vLLM + PyMuPDF; use the project venv)
    ../../.venv/bin/python app/tests/smaller_refusal_gating_ablation.py \
        --arch full --cells F1,F2 --max-images 8

    python app/tests/smaller_refusal_gating_ablation.py --evaluate --f0-src existing

ON --max-images
---------------
The published full-document baseline fed EVERY page, but a vLLM with
--max-model-len 16384 cannot accept that for long documents. `--max-images` caps
the rendered pages. Use the SAME value for F1 and F2 and report it; a capped run
is not directly comparable with an uncapped F0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Reuse the proven engine from the full-dataset runner: the gate port, the page
# renderer, the equivalent-gate implementations, the official scorer and the
# paired statistics are identical by construction, so the two datasets can never
# drift apart methodologically.
import refusal_gating_ablation as engine  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (SmallerDataset)
# ---------------------------------------------------------------------------
REPO_ROOT = SCRIPT_DIR.parent.parent
_SMALL_CANDIDATES = [
    REPO_ROOT.parent.parent / "data" / "SmallerDataset" / "samples.json",
    REPO_ROOT.parent / "data" / "SmallerDataset" / "samples.json",
    REPO_ROOT / "data" / "SmallerDataset" / "samples.json",
    SCRIPT_DIR / "SmallerDataset" / "samples.json",
]
DEFAULT_DATASET = next(
    (str(c) for c in _SMALL_CANDIDATES if c.exists()), str(_SMALL_CANDIDATES[0]))

DEFAULT_HASH_MAP = str(SCRIPT_DIR / "file_hash_comparison.json")
DEFAULT_PDF_CACHE = str(SCRIPT_DIR / ".pdf_image_cache")
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR / "smaller_refusal_gating_results")

# The published full-document run, used to slice F0 at zero cost.
FULL_RUN = str(SCRIPT_DIR / "mmlong_qwen3vl_results" / "qwen3vl.json")
FULL_RUN_SCORED = str(SCRIPT_DIR / "mmlong_qwen3vl_results" / "qwen3vl_scored.json")


# ---------------------------------------------------------------------------
# Cell definitions. The RAG cells reuse the engine's dataclass unchanged; F0 is
# declared here because on this dataset it is normally *sliced*, not run.
# ---------------------------------------------------------------------------
RAG_CELLS: List[engine.Cell] = [
    engine.Cell("R0", "Graph M-RAG: gate ON  + recheck ON", "rag", True, True),
    engine.Cell("R1", "Graph M-RAG: gate ON  + recheck OFF (isolates [RE-CHECK])",
                "rag", True, False),
    engine.Cell("R2", "Graph M-RAG: gate OFF + recheck OFF (no refusal gating)",
                "rag", False, False),
    engine.Cell("R3", "Graph M-RAG: gate OFF + recheck ON (recheck without gate)",
                "rag", False, True),
]

FULL_CELLS: List[engine.Cell] = [
    engine.Cell("F0", "Full-document, no gate (baseline)", "full", False, False),
    engine.Cell("F1", "Full-document: equivalent gate ON + recheck ON",
                "full", True, True),
    engine.Cell("F2", "Full-document: equivalent gate ON, recheck OFF",
                "full", True, False),
]

ALL_CELLS: List[engine.Cell] = RAG_CELLS + FULL_CELLS
CELL_BY_NAME = {c.name: c for c in ALL_CELLS}


PROVENANCE_FILE = "_F0_provenance.txt"


def _mark_provenance(output_dir: str, note: str) -> None:
    """Record where F0 came from so --evaluate can report it honestly."""
    Path(output_dir, PROVENANCE_FILE).write_text(note, encoding="utf-8")


def _read_provenance(output_dir: str) -> Optional[str]:
    p = Path(output_dir, PROVENANCE_FILE)
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def cell_path(cell: engine.Cell, output_dir: str) -> Optional[str]:
    p = os.path.join(output_dir, f"{cell.name}.json")
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------------------
# F0 by slicing the published full-document run
# ---------------------------------------------------------------------------

def slice_f0_from_full_run(dataset: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Project the published full-document run onto the SmallerDataset.

    IMPORTANT: the two datasets do NOT share ground truth verbatim. Three of the
    105 SmallerDataset questions carry a different reference answer than the
    same question in the full benchmark (e.g. `46%` vs `Not answerable`,
    `Not answerable` vs `0`). Copying the full run's official `score` would
    therefore score these rows against the WRONG reference and silently corrupt
    F0 on this dataset.

    So we slice from the RAW full run (which stores the model's own
    `extracted_res` / `response`) and re-score each row against the
    SmallerDataset gold using the official scorer. The model output is reused
    verbatim -- nothing is re-generated -- but the score is recomputed against
    the correct reference.
    """
    from evaluate_strategies import (
        _normalize_pred,
        extract_pred_from_extracted_res,
        extract_pred_from_llm_answer,
    )
    from MMLongDocEval.eval_score import eval_score

    if not os.path.exists(FULL_RUN):
        return [], list(dataset)

    # Positional per-key queue: one duplicated key must consume rows in order.
    from collections import defaultdict
    pool: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in engine.read_json(FULL_RUN):
        if isinstance(r, dict):
            pool[(str(r.get("doc_id", "")), str(r.get("question", "")))].append(r)

    matched: List[dict] = []
    missing: List[dict] = []
    for case in dataset:
        key = (str(case.get("doc_id", "")), str(case.get("question", "")))
        bucket = pool.get(key)
        if not bucket:
            missing.append(case)
            continue
        row = bucket.pop(0)

        gold = case.get("answer", "")
        fmt = case.get("answer_format", "Str")

        pred = extract_pred_from_extracted_res(str(row.get("extracted_res") or ""))
        if not pred:
            pred = extract_pred_from_llm_answer(
                row.get("response") or row.get("llm_answer") or "")
        if not pred:
            # No usable model output for this row: keep it, as an empty answer.
            pred = ""
        pred = _normalize_pred(pred, gold, fmt) if pred else ""
        try:
            score = float(eval_score(gold, pred, fmt)) if pred else 0.0
        except Exception:                              # noqa: BLE001
            score = 0.0

        matched.append({
            "doc_id": case.get("doc_id"),
            "question": case.get("question"),
            "answer": gold,
            "answer_format": fmt,
            "doc_type": case.get("doc_type"),
            "evidence_pages": case.get("evidence_pages"),
            "evidence_sources": case.get("evidence_sources"),
            "file_hash": row.get("file_hash"),
            "response": row.get("response"),
            "llm_answer": row.get("llm_answer"),
            "extracted_res": row.get("extracted_res"),
            "pred": pred,
            "score": score,
            "elapsed": row.get("elapsed"),
            "n_pages": row.get("n_pages"),
            "status": "completed",
            "gate_enabled": False,
            "recheck_enabled": False,
            "gate_fired": False,
        })
    return matched, missing


# ---------------------------------------------------------------------------
# Reporting (dataset-specific: 105 rows, so per-slice tables stay readable)
# ---------------------------------------------------------------------------

def print_table(metrics: Dict[str, Dict[str, Any]],
                cells: List[engine.Cell]) -> None:
    print("\n" + "=" * 104)
    print("SMALLER-DATASET REFUSAL-GATING ABLATION "
          "(accuracy = official continuous MMLongDoc-Eval score)")
    print("=" * 104)
    print(f"{'cell':<5}{'arch':<6}{'gate':<6}{'rechk':<7}{'n':>5}{'Acc%':>8}"
          f"{'AnsAcc%':>9}{'FalseRef%':>11}{'RefRecall%':>12}{'Halluc%':>9}"
          f"{'Prec%':>7}{'Rec%':>7}")
    print("-" * 104)
    for cell in cells:
        m = metrics.get(cell.name)
        gate = "ON" if cell.use_evidence_gate else "OFF"
        rechk = "ON" if cell.use_recheck else "OFF"
        if not m:
            print(f"{cell.name:<5}{cell.arch:<6}{gate:<6}{rechk:<7}"
                  f"{'(not run)':>40}")
            continue
        print(f"{cell.name:<5}{cell.arch:<6}{gate:<6}{rechk:<7}"
              f"{m['n_total']:>5}{m['accuracy']:>8.2f}{m['answerable_acc']:>9.2f}"
              f"{m['false_refusal_rate']:>11.2f}{m['refusal_recall']:>12.2f}"
              f"{m['hallucination_rate']:>9.2f}{m['precision']:>7.2f}"
              f"{m['recall']:>7.2f}")
    print("=" * 104)
    print("NOTE: n=105 is small. Treat single-digit percentage differences as "
          "noise; the paired tests below are indicative, not decisive.")


def print_effects(metrics: Dict[str, Dict[str, Any]],
                  f0_source: str) -> None:
    print("\n" + "=" * 90)
    print("MECHANISM ATTRIBUTION")
    print("=" * 90)

    def show(title: str, a: str, b: str) -> None:
        if a not in metrics or b not in metrics:
            print(f"\n  {title}: incomplete ({a} or {b} missing)")
            return
        print(f"\n  {title}  [{a} - {b}]")
        for metric, label in [("refusal_recall", "refusal recall"),
                              ("false_refusal_rate", "false-refusal rate"),
                              ("hallucination_rate", "hallucination rate"),
                              ("accuracy", "overall accuracy")]:
            print(f"    {label:<20} "
                  f"{metrics[a][metric] - metrics[b][metric]:+7.2f} pp")

    show("[RE-CHECK] effect (gate held ON)", "R0", "R1")
    show("Predicate E + [RE-CHECK] effect (both removed)", "R0", "R2")
    show("[RE-CHECK] without predicate E", "R3", "R2")
    show(f"Equivalent gate effect on the baseline (F0 = {f0_source})", "F1", "F0")
    show("[RE-CHECK] analogue on the baseline", "F1", "F2")

    if all(k in metrics for k in ("R0", "R2", "F1", "F0")):
        print("\n" + "-" * 90)
        print("DIFFERENCE-IN-DIFFERENCES  =  (R0-R2) - (F1-F0)")
        print("-" * 90)
        for metric, label in [("refusal_recall", "refusal recall"),
                              ("hallucination_rate", "hallucination rate"),
                              ("accuracy", "overall accuracy"),
                              ("answerable_acc", "answerable accuracy")]:
            g = metrics["R0"][metric] - metrics["R2"][metric]
            f = metrics["F1"][metric] - metrics["F0"][metric]
            print(f"  {label:<22} graph={g:+7.2f}  gate_on_baseline={f:+7.2f}"
                  f"  DiD={g - f:+7.2f} pp")
        print("""
  DiD(refusal recall) >> 0 : the graph advantage survives gate equalisation.
  DiD(refusal recall) ~  0 : the published gain was the GATE, not the graph.
""")
    else:
        missing = [k for k in ("R0", "R2", "F1", "F0") if k not in metrics]
        print(f"\n[DiD] not computable yet -- missing cells: {missing}")
    print("=" * 90)


def write_markdown(metrics: Dict[str, Dict[str, Any]], path: str,
                   f0_source: str) -> None:
    lines = [
        "# Refusal-gating ablation -- SmallerDataset (105 questions / 13 docs)",
        "",
        "Accuracy is the official continuous MMLongDoc-Eval score. "
        "`FalseRef%` is measured on answerable questions: it is the over-refusal "
        "cost the reviewers asked to see.",
        "",
        f"F0 source: **{f0_source}**.",
        "",
        "| Cell | Arch | Gate | Recheck | n | Acc % | AnsAcc % | FalseRef % | "
        "RefRecall % | Halluc % | Prec % | Rec % |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cell in ALL_CELLS:
        m = metrics.get(cell.name)
        gate = "ON" if cell.use_evidence_gate else "OFF"
        rechk = "ON" if cell.use_recheck else "OFF"
        if not m:
            lines.append(f"| {cell.name} | {cell.arch} | {gate} | {rechk} | "
                         f"- | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {cell.name} | {cell.arch} | {gate} | {rechk} | {m['n_total']} | "
            f"{m['accuracy']:.2f} | {m['answerable_acc']:.2f} | "
            f"{m['false_refusal_rate']:.2f} | {m['refusal_recall']:.2f} | "
            f"{m['hallucination_rate']:.2f} | {m['precision']:.2f} | "
            f"{m['recall']:.2f} |")
    lines += ["", "> n = 105. Differences below ~5 p.p. are within noise; "
                  "the paired tests are indicative only."]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Refusal-gating ablation on the SmallerDataset (105 q): "
                    "Graph M-RAG vs full-document, predicate E and [RE-CHECK] "
                    "toggled independently.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)

    ap.add_argument("--arch", choices=["rag", "full"], help="architecture to run")
    ap.add_argument("--cells", default="", help="e.g. R1,R2,R3 or F1,F2")
    ap.add_argument("--list-cells", action="store_true")
    ap.add_argument("--evaluate", action="store_true",
                    help="score saved cells (no model calls)")
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--hash-map", default=DEFAULT_HASH_MAP)
    ap.add_argument("--pdf-cache", default=DEFAULT_PDF_CACHE)
    # RAG
    ap.add_argument("--base-url", default="http://0.0.0.0:9191")
    ap.add_argument("--limit", type=int, default=15)
    # full-document
    ap.add_argument("--llm-base-url", default="http://192.168.19.127:8888/v1")
    ap.add_argument("--llm-api-key",
                    default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--llm-model", default="Qwen/Qwen3-VL-32B-Thinking")
    ap.add_argument("--baseline-gate",
                    choices=["lexical", "selfjudge", "answer"],
                    default="selfjudge")
    ap.add_argument("--max-images", type=int, default=8,
                    help="page images per question. 0 = ALL pages (what the "
                         "published baseline did). Use the SAME value for F1 "
                         "and F2.")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--limit-rows", type=int, default=0, help="smoke test")
    # F0 strategy
    ap.add_argument("--f0-src", choices=["existing", "run"], default="existing",
                    help="'existing' (default) slices F0 out of the published "
                         "full-document run -- zero compute, covers 104/105 "
                         "questions. 'run' renders the pages for all 105.")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dataset = engine.read_json(args.dataset)

    # ---------------- list ----------------
    if args.list_cells:
        matched, missing = ([], [])
        if args.f0_src == "existing":
            matched, missing = slice_f0_from_full_run(dataset)

        print("Smaller-dataset refusal-gating ablation")
        print("-" * 82)
        print(f"dataset: {args.dataset}")
        print(f"questions: {len(dataset)} | documents: "
              f"{len({c.get('doc_id') for c in dataset})} | "
              f"unanswerable: "
              f"{sum(1 for c in dataset if engine.is_unanswerable(c.get('answer','')))}")
        print("-" * 82)
        for c in ALL_CELLS:
            have = cell_path(c, args.output_dir)
            if c.name == "F0" and not have and args.f0_src == "existing":
                origin = (f"slice of the published full run "
                          f"({len(matched)} rows, {len(missing)} missing)")
            elif have:
                origin = f"reused: {os.path.basename(have)}"
            else:
                origin = "MISSING (must run)"
            g = "gate=ON " if c.use_evidence_gate else "gate=OFF"
            r = "recheck=ON " if c.use_recheck else "recheck=OFF"
            print(f"  {c.name:<3} arch={c.arch:<5} {g}  {r}  {origin}")
            print(f"      {c.label}")
        if missing:
            print("\n  questions absent from the published full run:")
            for m in missing:
                print(f"    - {m.get('doc_id')} :: {m.get('question')[:60]}")
        print("-" * 82)
        print(f"output: {args.output_dir}")
        print(f"RAG API: {args.base_url}")
        print(f"LLM    : {args.llm_base_url} ({args.llm_model})")
        return

    # ---------------- run ----------------
    if args.arch:
        names = [n.strip().upper() for n in args.cells.split(",") if n.strip()]
        if not names:
            ap.error("--arch requires --cells, e.g. --cells R1,R2")
        hash_map = engine.read_json(args.hash_map)

        for name in names:
            cell = CELL_BY_NAME.get(name)
            if cell is None:
                ap.error(f"unknown cell {name}; choose from {list(CELL_BY_NAME)}")
            if cell.arch != args.arch:
                ap.error(f"{name} is a {cell.arch} cell; use --arch {cell.arch}")

            print(f"\n{'=' * 78}")
            print(f"  {cell.name}: {cell.label}")
            print(f"  flags: {', '.join(cell.flags_summary())}")
            print(f"{'=' * 78}")

            if args.arch == "rag":
                engine.run_rag_cell(cell, base_url=args.base_url,
                                    dataset=dataset, hash_map=hash_map,
                                    output_dir=args.output_dir,
                                    limit_rows=args.limit_rows or None)
            else:
                if cell.name == "F0" and args.f0_src == "existing":
                    matched, missing = slice_f0_from_full_run(dataset)
                    if matched:
                        out = os.path.join(args.output_dir, "F0.json")
                        engine.write_json(out, matched)
                        print(f"[F0] sliced {len(matched)} rows from the "
                              f"published full run -> {out}")
                        if missing:
                            print(f"[F0] {len(missing)} question(s) not present "
                                  f"in the full run; use --f0-src run to fill "
                                  f"them: {missing[0].get('question')[:60]}")
                        continue
                    print("[F0] no published rows matched; falling back to a full "
                          "run")
                engine.run_full_cell(cell, llm_base_url=args.llm_base_url,
                                     api_key=args.llm_api_key,
                                     model=args.llm_model,
                                     dataset=dataset, hash_map=hash_map,
                                     pdf_cache=args.pdf_cache,
                                     output_dir=args.output_dir,
                                     baseline_gate=args.baseline_gate,
                                     max_images=args.max_images, dpi=args.dpi,
                                     limit_rows=args.limit_rows or None)
        return

    # ---------------- evaluate ----------------
    if not args.evaluate:
        ap.print_help()
        return

    f0_source = "none"
    # Materialise F0 from the published run if the user did not run it.
    f0_out = os.path.join(args.output_dir, "F0.json")
    if args.f0_src == "existing" and not os.path.exists(f0_out):
        matched, missing = slice_f0_from_full_run(dataset)
        if matched:
            engine.write_json(f0_out, matched)
            _mark_provenance(args.output_dir,
                             f"sliced from {os.path.basename(FULL_RUN)}")
            print(f"[F0] sliced {len(matched)} rows from the published full run"
                  + (f" ({len(missing)} missing)" if missing else ""))
            f0_source = f"sliced from {os.path.basename(FULL_RUN)}"
    if os.path.exists(f0_out) and f0_source == "none":
        f0_source = _read_provenance(args.output_dir) or "local run"

    gt_map = engine.load_ground_truth(args.dataset)
    metrics: Dict[str, Dict[str, Any]] = {}
    for cell in ALL_CELLS:
        path = cell_path(cell, args.output_dir)
        if not path:
            print(f"[{cell.name}] skipped -- no run available")
            continue
        # gold_keyed=True: the SmallerDataset legitimately carries one question
        # twice with DIFFERENT references (46% and "Not answerable").
        m = engine.evaluate_cell(path, cell.name, gt_map, gold_keyed=True)
        metrics[cell.name] = m
        engine.write_json(
            os.path.join(args.output_dir, f"{cell.name}_scored.json"),
            {k: v for k, v in m.items() if k != "_per_row"})
        print(f"[{cell.name}] scored {m['n_total']} rows "
              f"(acc {m['accuracy']:.2f}%) from {os.path.basename(path)}")

    if not metrics:
        print("nothing to score")
        return

    print_table(metrics, ALL_CELLS)
    print_effects(metrics, f0_source)

    print("\nPAIRED COMPARISONS (McNemar exact + paired bootstrap)")
    print("-" * 88)
    for a, b in [("R3", "R2"), ("R1", "R0"), ("F1", "F0"), ("R0", "F0")]:
        if a in metrics and b in metrics:
            mc = engine.mcnemar(metrics[a], metrics[b])
            bs = engine.bootstrap_delta(metrics[a], metrics[b])
            ci = (f" delta={bs['delta_pp']:+.2f}pp "
                  f"95%CI[{bs['ci95'][0]:+.2f},{bs['ci95'][1]:+.2f}]") if bs else ""
            print(f"  {mc['comparison']:<14} only_{a}={mc['only_a']:>4} "
                  f"only_{b}={mc['only_b']:>4} p={mc['p_exact']:.4f}{ci}")

    summary = {k: {kk: vv for kk, vv in v.items() if kk != "_per_row"}
               for k, v in metrics.items()}
    engine.write_json(os.path.join(args.output_dir, "ablation_summary.json"),
                      summary)
    write_markdown(summary, os.path.join(args.output_dir, "ABLATION_RESULTS.md"),
                   f0_source)


if __name__ == "__main__":
    main()
