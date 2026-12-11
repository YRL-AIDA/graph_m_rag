#!/usr/bin/env python3
"""
Refusal-Gating Ablation: Graph M-RAG vs. Full-Document Baseline.

WHAT THIS ISOLATES
------------------
Reviewers 1 and 3 ask for the same missing control: the evidence-strength
filter (predicate E) and the [RE-CHECK] regeneration were applied to Graph
M-RAG but NOT to the full-document Qwen3-VL-32B baseline. Refusal accuracy
(75.3% vs. 57.4%) is framed as a primary contribution, so the dual-graph
architecture and the prompt-level refusal gate are currently confounded.

This runner crosses TWO INDEPENDENT refusal switches with the architecture:

    use_evidence_gate  Predicate E. Switches the system prompt between
                       "the context contains it, answer it" and the neutral
                       "if not found, respond Not answerable".
    use_recheck        [RE-CHECK]. A one-shot second-pass regeneration when the
                       model refuses despite strong evidence.

Because the two are separate server-side flags (see the patch in
app/src/utils/data_model.py), each mechanism can be attributed on its own.

CELL DESIGN (the "strategies" of this grid)
-------------------------------------------
    name  arch  gate  recheck   purpose
    ----  ----  ----  -------   ---------------------------------------------
    R0    rag    ON     ON      published best config (reused, no new compute)
    R1    rag    ON     OFF     removes [RE-CHECK] only
    R2    rag    OFF    OFF     removes predicate E AND [RE-CHECK] -> no gating
    R3    rag    OFF    ON      [RE-CHECK] without predicate E (interaction check)
    F0    full   --     --      published baseline: no gate (reused)
    F1    full   ON     ON      equivalent gate applied to the baseline
    F2    full   ON     OFF     equivalent gate, no re-prompt

Cells R0 and F0 are the PUBLISHED runs and are reused verbatim, so nothing
already computed is recomputed.

THE ESTIMAND
------------
    DiD = (R0 - R2) - (F1 - F0)

  DiD >> 0  the graph's refusal advantage survives gate equalisation.
  DiD ~  0  the published advantage was the GATE, not the graph.
The same contrast is reported for accuracy, false-refusal and hallucination.

WHY PREDICATE E CANNOT BE COPIED TO THE BASELINE
------------------------------------------------
`_evidence_present` consumes a Qdrant top-1 score plus retrieved block texts.
The full-document baseline has neither (it receives page images), so F1/F2 use
a semantically equivalent gate chosen with --baseline-gate:

  lexical    Token overlap against the page text layer. Structurally identical
             to EVIDENCE_LEXICAL_HITS -> the closest faithful analogue.
  selfjudge  A second LLM pass over the SAME page images asking a binary
             question. Same modality as the baseline -> most defensible.
  answer     Verify the model's own tentative answer against the pages.

USAGE (mirrors mmlong_strategy_grid_test.py)
--------------------------------------------
    python app/tests/refusal_gating_ablation.py --list-cells

    # score what already exists: no model calls
    python app/tests/refusal_gating_ablation.py --evaluate

    # RAG cells need the Graph M-RAG stack (MinIO + Neo4j + Qdrant + API)
    python app/tests/refusal_gating_ablation.py --arch rag --cells R1,R2,R3 \
        --base-url http://0.0.0.0:9191

    # full-document cells need only vLLM + PyMuPDF (use the project venv)
    ../../.venv/bin/python app/tests/refusal_gating_ablation.py \
        --arch full --cells F1,F2 --max-images 8 \
        --llm-base-url http://192.168.19.127:8888/v1

    python app/tests/refusal_gating_ablation.py --evaluate

ON --max-images
---------------
The published baseline fed EVERY page (documents reach 112 pages). A vLLM
server with --max-model-len 16384 cannot accept that, so `--max-images` caps the
rendered pages per question. Apply the SAME cap to every baseline cell you
compare, and report it: a capped run is not directly comparable to the published
F0 row, which is why F0 is labelled separately.

Requires PyMuPDF (`fitz`) for `--arch full`; run with the project venv.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# ---------------------------------------------------------------------------
# Paths. V1 (1082 questions) MUST win over V2 (1071): the published tables are
# scored against V1 and picking V2 silently shifts every denominator.
# ---------------------------------------------------------------------------
_DATASET_CANDIDATES = [
    REPO_ROOT.parent.parent / "data" / "MMLongBench-Doc" / "data" / "samples.json",
    REPO_ROOT.parent / "data" / "MMLongBench-Doc" / "data" / "samples.json",
    REPO_ROOT / "data" / "MMLongBench-Doc" / "data" / "samples.json",
    SCRIPT_DIR / "MMLongBench-Doc-V2" / "data" / "samples.json",
]
DEFAULT_DATASET = next(
    (str(c) for c in _DATASET_CANDIDATES if c.exists()), str(_DATASET_CANDIDATES[0]))
DEFAULT_HASH_MAP = str(SCRIPT_DIR / "file_hash_comparison.json")
DEFAULT_PDF_CACHE = str(SCRIPT_DIR / ".pdf_image_cache")
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR / "refusal_gating_ablation_results")

PUBLISHED_RAG = str(
    SCRIPT_DIR / "mmlong_strategy_grid_results" / "structural_reranker.json")
PUBLISHED_FULL = str(SCRIPT_DIR / "mmlong_qwen3vl_results" / "qwen3vl.json")

# ---------------------------------------------------------------------------
# Predicate-E constants, copied verbatim from app/src/api.py.
# ---------------------------------------------------------------------------
EVIDENCE_SCORE_THRESHOLD = 0.60
EVIDENCE_LEXICAL_HITS = 2
EVIDENCE_TOP_BLOCKS = 5

UNANSWERABLE = "Not answerable"

# A Thinking model emits chain-of-thought BEFORE the verdict, so a tiny budget
# truncates it mid-reasoning and the YES/NO becomes unparseable.
VERIFIER_MAX_TOKENS = 1024

REFUSAL_PATTERNS = (
    "not answerable", "fail to answer", "failed to answer", "unable to answer",
    "cannot answer", "cannot provide", "no answer", "i don't know",
)


# ===========================================================================
# Small utilities
# ===========================================================================

def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str, data: Any) -> None:
    """Atomic: a crash mid-run never corrupts an existing results file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


def tokens_of(text: str) -> set:
    """Same tokenisation as api.py::_evidence_present (alnum, len >= 3)."""
    return {t for t in re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower())}


def is_unanswerable(gold: str) -> bool:
    return str(gold).strip().startswith(UNANSWERABLE)


def looks_like_refusal(text: str) -> bool:
    if not text:
        return True
    low = text.strip().lower()
    return low in REFUSAL_PATTERNS or any(low.startswith(p) for p in REFUSAL_PATTERNS)


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"(?is)^.*?<｜end▁of▁thinking｜>\s*", "", text)
    out = re.sub(r"(?is)<think>.*?</think>", "", out)
    out = re.sub(r"(?i)\[\s*FINAL_ANSWER\s*\]\s*:?", "", out)
    return out.strip()


def as_int_list(value: Any) -> List[int]:
    if isinstance(value, list):
        return [int(v) for v in value]
    try:
        return [int(v) for v in eval(str(value))]     # dataset stores "[5]"
    except Exception:                                 # noqa: BLE001
        return []


def key_of(rec: Dict[str, Any]) -> Tuple[str, str]:
    """Row identity: (doc_id, question).

    This mirrors `evaluate_strategies.evaluate_strategy` and
    `MMLongBench-Doc-V2/eval/metrics.py`, both of which dedup on exactly this
    pair. Keeping it identical is what makes the reused published cells
    reproduce the paper's n=1081 instead of drifting to 1082 (the benchmark
    ships one duplicated question).
    """
    return (str(rec.get("doc_id", "")), str(rec.get("question", "")))


# ===========================================================================
# Predicate E -- ported so the gate decision is auditable offline
# ===========================================================================

def evidence_present(question: str, blocks: List[str], top_score: float) -> bool:
    """Exact port of app/src/api.py::_evidence_present."""
    if top_score >= EVIDENCE_SCORE_THRESHOLD:
        return True
    q_tokens = tokens_of(question)
    if not q_tokens:
        return False
    hits = 0
    for block in blocks[:EVIDENCE_TOP_BLOCKS]:
        if len(q_tokens & tokens_of(block)) >= 2:
            hits += 1
            if hits >= EVIDENCE_LEXICAL_HITS:
                return True
    return False


def gate_from_record(rec: Dict[str, Any]) -> bool:
    """Recompute predicate E from a saved RAG row's `retrieves` array."""
    retrieves = rec.get("retrieves") or []
    top_score = float(retrieves[0].get("score", 0.0)) if retrieves else 0.0
    blocks = [str(r.get("content", "")) for r in retrieves]
    return evidence_present(rec.get("question", ""), blocks, top_score)


def lexical_gate(question: str, page_texts: List[str]) -> bool:
    """Baseline analogue of predicate E: identical shape, page-level input."""
    q_tokens = tokens_of(question)
    if not q_tokens:
        return False
    hits = 0
    for page in page_texts[:EVIDENCE_TOP_BLOCKS]:
        if len(q_tokens & tokens_of(page)) >= 2:
            hits += 1
            if hits >= EVIDENCE_LEXICAL_HITS:
                return True
    return False


# ===========================================================================
# Cells
# ===========================================================================

@dataclass
class Cell:
    """One cell of the gating grid (the analogue of grid-test `Strategy`)."""
    name: str
    label: str
    arch: str                       # "rag" | "full"
    use_evidence_gate: bool = False
    use_recheck: bool = False
    published_path: Optional[str] = None   # reuse instead of re-running
    limit: Optional[int] = 15               # retrieval blocks (RAG only)

    def flags_summary(self) -> List[str]:
        if self.arch == "full":
            if not self.use_evidence_gate:
                return ["no-gate"]
            return ["gate"] + (["recheck"] if self.use_recheck else [])
        flags = ["structural", "reranker"]
        flags.append("gate" if self.use_evidence_gate else "no-gate")
        if self.use_recheck:
            flags.append("recheck")
        return flags

    def to_payload(self, file_hash: str, question: str,
                   answer_format: Optional[str]) -> dict:
        """JSON body for /ask-document (RAG cells only)."""
        return {
            "file_hash": file_hash,
            "question": question,
            "limit": self.limit or 15,
            "use_llm": True,
            # Published best config: structural graph + cross-encoder, with the
            # reranker confidence gate disabled (0.0), i.e. `structural_reranker`.
            "use_reranker": True,
            "reranker_min_relevance": 0.0,
            "use_structured_graph": True,
            "use_semantic_graph": False,
            "use_evidence_gate": self.use_evidence_gate,
            "use_recheck": self.use_recheck,
            "answer_format": answer_format,
        }


CELLS: List[Cell] = [
    Cell("R0", "Graph M-RAG: gate ON  + recheck ON  (published best)",
         "rag", True, True, published_path=PUBLISHED_RAG),
    Cell("R1", "Graph M-RAG: gate ON  + recheck OFF (isolates [RE-CHECK])",
         "rag", True, False),
    Cell("R2", "Graph M-RAG: gate OFF + recheck OFF (no refusal gating at all)",
         "rag", False, False),
    Cell("R3", "Graph M-RAG: gate OFF + recheck ON  (recheck without predicate E)",
         "rag", False, True),

    Cell("F0", "Full-document: no gate (published baseline)", "full",
         False, False, published_path=PUBLISHED_FULL),
    Cell("F1", "Full-document: equivalent gate ON + recheck ON", "full",
         True, True),
    Cell("F2", "Full-document: equivalent gate ON, recheck OFF", "full",
         True, False),
]
CELL_BY_NAME = {c.name: c for c in CELLS}


def cell_path(cell: Cell, output_dir: str) -> Optional[str]:
    own = os.path.join(output_dir, f"{cell.name}.json")
    if os.path.exists(own):
        return own
    if cell.published_path and os.path.exists(cell.published_path):
        return cell.published_path
    return None


# ===========================================================================
# RUN :: RAG cells
# ===========================================================================

def ask_document(base_url: str, cell: Cell, file_hash: str, question: str,
                 answer_format: Optional[str], timeout: int = 600) -> Dict[str, Any]:
    """POST /ask-document. Flags go in the body AND as query params because the
    endpoint resolves query-param OR body-field (same convention as
    mmlong_strategy_grid_test.py::ask_document)."""
    import requests

    payload = cell.to_payload(file_hash, question, answer_format)
    qs = "&".join(f"{k}={str(v).lower()}" for k, v in {
        "use_structured_graph": True,
        "use_semantic_graph": False,
        "use_evidence_gate": cell.use_evidence_gate,
        "use_recheck": cell.use_recheck,
    }.items())
    resp = requests.post(f"{base_url.rstrip('/')}/ask-document?{qs}",
                         json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def run_rag_cell(cell: Cell, *, base_url: str, dataset: List[dict],
                 hash_map: Dict[str, str], output_dir: str,
                 limit_rows: Optional[int]) -> str:
    out_path = os.path.join(output_dir, f"{cell.name}.json")
    results: List[dict] = read_json(out_path) if os.path.exists(out_path) else []
    if len(results) > len(dataset):
        results = results[: len(dataset)]

    rows = dataset[:limit_rows] if limit_rows else dataset
    answered = sum(1 for r in results if r.get("llm_answer"))
    print(f"[{cell.name}] resume: {answered}/{len(rows)} rows already answered")
    print(f"[{cell.name}] flags: {', '.join(cell.flags_summary())}")

    for qi, case in enumerate(rows):
        prev = results[qi] if qi < len(results) else None
        if prev and prev.get("llm_answer"):
            continue

        doc_id = case.get("doc_id", "")
        question = case.get("question", "")
        gold = case.get("answer", "")

        entry: Dict[str, Any]
        if doc_id not in hash_map:
            entry = {"doc_id": doc_id, "question": question, "answer": gold,
                     "status": "hash_not_found"}
        else:
            start = time.time()
            try:
                body = ask_document(base_url, cell, hash_map[doc_id], question,
                                    case.get("answer_format"))
                elapsed = time.time() - start
                answer = body.get("llm_answer") or ""
                if not answer:
                    raise RuntimeError("empty LLM answer")

                retrieves = [
                    {"qdrant_id": a.get("element_index", 0),
                     "type": a.get("element_type", "unknown"),
                     "content": a.get("text", ""),
                     "page_idx": a.get("page_idx", 0),
                     "score": a.get("score", 0)}
                    for a in body.get("answers", [])
                ]
                entry = {
                    "doc_id": doc_id, "question": question, "answer": gold,
                    "answer_format": case.get("answer_format"),
                    "doc_type": case.get("doc_type"),
                    "evidence_pages": case.get("evidence_pages"),
                    "evidence_sources": case.get("evidence_sources"),
                    "file_hash": hash_map[doc_id],
                    "response": answer, "llm_answer": answer,
                    "extracted_res": None,
                    "retrieves": retrieves,
                    "context_blocks": body.get("context_blocks", []),
                    "status": "completed",
                    "elapsed": round(elapsed, 2),
                    "gate_enabled": cell.use_evidence_gate,
                    "recheck_enabled": cell.use_recheck,
                    "gate_fired": gate_from_record(
                        {"question": question, "retrieves": retrieves}),
                }
            except Exception as exc:                     # noqa: BLE001
                entry = {"doc_id": doc_id, "question": question, "answer": gold,
                         "status": "error", "error": True, "retryable": True,
                         "error_msg": f"{type(exc).__name__}: {exc}"}

        _store(results, qi, entry)
        if qi % 5 == 0 or qi == len(rows) - 1:
            write_json(out_path, results)
            print(f"[{cell.name}] {qi + 1}/{len(rows)}", end="\r", flush=True)

    write_json(out_path, results)
    print(f"\n[{cell.name}] wrote {out_path} ({len(results)} rows)")
    return out_path


def _store(results: List[dict], idx: int, entry: dict) -> None:
    """Keep `results` 1:1 aligned with dataset order."""
    while len(results) < idx:
        results.append({"status": "missing"})
    if idx < len(results):
        results[idx] = entry
    else:
        results.append(entry)


# ===========================================================================
# RUN :: full-document cells
# ===========================================================================

def _fitz():
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required for --arch full. Run with the project venv: "
            "../../.venv/bin/python app/tests/refusal_gating_ablation.py"
        ) from exc
    return fitz


def _pdf_path(pdf_cache: str, file_hash: str) -> Optional[str]:
    p = os.path.join(pdf_cache, file_hash, "source.pdf")
    return p if os.path.exists(p) else None


def select_pages(evidence_pages: List[int], n_pages: int, max_images: int) -> List[int]:
    """All pages when max_images == 0; else a window centred on the gold page."""
    if max_images <= 0 or n_pages <= max_images:
        return list(range(n_pages))
    anchor = evidence_pages[0] - 1 if evidence_pages else 0
    anchor = max(0, min(anchor, n_pages - 1))
    start = max(0, min(anchor - max_images // 2, n_pages - max_images))
    return list(range(start, start + max_images))


def render_pages(pdf_path: str, pages: List[int], dpi: int = 110) -> List[str]:
    fitz = _fitz()
    out: List[str] = []
    with fitz.open(pdf_path) as doc:
        for i in pages:
            if 0 <= i < len(doc):
                out.append(base64.b64encode(
                    doc[i].get_pixmap(dpi=dpi).tobytes("jpeg")).decode())
    return out


def page_texts(pdf_path: str, pages: List[int]) -> List[str]:
    fitz = _fitz()
    out: List[str] = []
    with fitz.open(pdf_path) as doc:
        for i in pages:
            if 0 <= i < len(doc):
                out.append(doc[i].get_text() or "")
    return out


def chat(llm_base_url: str, api_key: str, model: str, content: List[dict],
         max_tokens: int = 8192, timeout: float = 600.0) -> Tuple[str, float]:
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=llm_base_url, max_retries=1,
                    timeout=timeout)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens, temperature=0.0, top_p=0.95)
    return (resp.choices[0].message.content or ""), time.time() - t0


def _img(b64: str) -> dict:
    return {"type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def run_full_cell(cell: Cell, *, llm_base_url: str, api_key: str, model: str,
                  dataset: List[dict], hash_map: Dict[str, str],
                  pdf_cache: str, output_dir: str, baseline_gate: str,
                  max_images: int, dpi: int,
                  limit_rows: Optional[int]) -> str:
    out_path = os.path.join(output_dir, f"{cell.name}.json")
    results: List[dict] = read_json(out_path) if os.path.exists(out_path) else []
    if len(results) > len(dataset):
        results = results[: len(dataset)]

    rows = dataset[:limit_rows] if limit_rows else dataset
    answered = sum(1 for r in results if r.get("llm_answer"))
    budget = "ALL pages" if max_images <= 0 else f"{max_images} images (capped)"
    print(f"[{cell.name}] resume: {answered}/{len(rows)} rows already answered")
    print(f"[{cell.name}] page budget: {budget}; "
          f"gate: {'ON via ' + baseline_gate if cell.use_evidence_gate else 'OFF'}")

    for qi, case in enumerate(rows):
        prev = results[qi] if qi < len(results) else None
        if prev and prev.get("llm_answer"):
            continue

        doc_id = case.get("doc_id", "")
        question = case.get("question", "")
        gold = case.get("answer", "")
        ev_pages = as_int_list(case.get("evidence_pages"))

        if doc_id not in hash_map:
            entry = {"doc_id": doc_id, "question": question, "answer": gold,
                     "status": "hash_not_found"}
            _store(results, qi, entry)
            write_json(out_path, results)
            continue
        pdf = _pdf_path(pdf_cache, hash_map[doc_id])
        if not pdf:
            entry = {"doc_id": doc_id, "question": question, "answer": gold,
                     "status": "pdf_not_found"}
            _store(results, qi, entry)
            write_json(out_path, results)
            continue

        try:
            with _fitz().open(pdf) as doc:
                n_pages = len(doc)
            keep = select_pages(ev_pages, n_pages, max_images)
            images = render_pages(pdf, keep, dpi=dpi)

            content: List[dict] = [{"type": "text",
                                    "text": f"QUESTION: {question}"}]
            content += [_img(b) for b in images]

            answer, gen_s = chat(llm_base_url, api_key, model, content)
            total = gen_s
            gate_fired = False
            recheck_fired = False
            verifier_raw = ""

            # ---- equivalent gate (substitutes for predicate E) --------------
            if cell.use_evidence_gate and not looks_like_refusal(
                    strip_thinking(answer)):
                strong, verifier_raw, gate_s = _equivalent_gate(
                    baseline_gate, question, answer, pdf, keep, images,
                    llm_base_url, api_key, model)
                total += gate_s
                gate_fired = not strong          # fires on WEAK evidence
                if not strong:
                    answer = UNANSWERABLE

            # ---- [RE-CHECK] analogue: one insistent re-ask -------------------
            if (cell.use_recheck and cell.use_evidence_gate and gate_fired
                    and looks_like_refusal(strip_thinking(answer))):
                recheck_fired = True
                nudge = ("\n\n[RE-CHECK] The provided pages DO contain "
                         "information relevant to this question. Do NOT answer "
                         "'Not answerable'. Locate it and give the answer now.")
                content = [{"type": "text", "text": f"QUESTION: {question}{nudge}"}]
                content += [_img(b) for b in images]
                answer2, re_s = chat(llm_base_url, api_key, model, content)
                total += re_s
                if answer2 and not looks_like_refusal(strip_thinking(answer2)):
                    answer = answer2

            entry = {
                "doc_id": doc_id, "question": question, "answer": gold,
                "answer_format": case.get("answer_format"),
                "doc_type": case.get("doc_type"),
                "evidence_pages": case.get("evidence_pages"),
                "evidence_sources": case.get("evidence_sources"),
                "file_hash": hash_map[doc_id],
                "response": answer, "llm_answer": answer,
                "extracted_res": None,
                "status": "completed",
                "elapsed": round(total, 2),
                "n_pages": n_pages,
                "images_used": len(keep),
                "images_truncated": n_pages > len(keep),
                "gate_enabled": cell.use_evidence_gate,
                "recheck_enabled": cell.use_recheck,
                "gate_fired": gate_fired,
                "recheck_fired": recheck_fired,
                "gate_kind": baseline_gate if cell.use_evidence_gate else None,
                "gate_verifier": verifier_raw,
            }
        except Exception as exc:                          # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            if "longer than the maximum model length" in msg:
                msg += ("  <-- server context cap. Re-run with --max-images N "
                        "and apply the SAME N to every baseline cell.")
            entry = {"doc_id": doc_id, "question": question, "answer": gold,
                     "status": "error", "error": True, "retryable": True,
                     "error_msg": msg}

        _store(results, qi, entry)
        if qi % 5 == 0 or qi == len(rows) - 1:
            write_json(out_path, results)
            print(f"[{cell.name}] {qi + 1}/{len(rows)}", end="\r", flush=True)

    write_json(out_path, results)
    print(f"\n[{cell.name}] wrote {out_path} ({len(results)} rows)")
    return out_path


def _equivalent_gate(kind: str, question: str, answer: str, pdf: str,
                     pages: List[int], images: List[str],
                     llm_base_url: str, api_key: str,
                     model: str) -> Tuple[bool, str, float]:
    """Baseline-side gate. Returns (evidence_strong, audit, seconds)."""
    t0 = time.time()
    if kind == "lexical":
        strong = lexical_gate(question, page_texts(pdf, pages))
        return strong, f"lexical:{strong}", time.time() - t0

    if kind == "selfjudge":
        prompt = (f"QUESTION: {question}\n\nDoes this document contain the "
                  f"information needed to answer this question?\n"
                  f"Reply with exactly one word: YES or NO.")
    elif kind == "answer":
        prompt = (f"QUESTION: {question}\n\n"
                  f"PROPOSED ANSWER: {strip_thinking(answer)[:600]}\n\n"
                  f"Is this answer actually supported by the document?\n"
                  f"Reply with exactly one word: YES or NO.")
    else:
        raise ValueError(f"unknown --baseline-gate {kind!r}")

    content: List[dict] = [{"type": "text", "text": prompt}]
    content += [_img(b) for b in images]
    out, _ = chat(llm_base_url, api_key, model, content,
                  max_tokens=VERIFIER_MAX_TOKENS)
    return _verdict(out), _tail(out), time.time() - t0


def _verdict(text: str) -> bool:
    """Parse YES/NO from a Thinking-model reply.

    Drops the reasoning block, then takes whichever of YES / NO appears LAST
    (handles "yes ... but no"). An unparseable reply fails CLOSED (weak
    evidence) so a broken verifier can never silently suppress refusals.
    """
    body = strip_thinking(text or "")
    body = re.sub(r"</?think>", " ", body, flags=re.I).lower()
    last_yes = max((m.start() for m in re.finditer(r"\b(yes|true)\b", body)),
                   default=-1)
    last_no = max((m.start() for m in re.finditer(r"\b(no|false)\b", body)),
                  default=-1)
    return last_yes > last_no


def _tail(text: str, limit: int = 160) -> str:
    body = strip_thinking(text or "").strip()
    return (body or (text or "").strip())[-limit:]


# ===========================================================================
# EVALUATE :: official MMLongDoc-Eval scorer, zero model calls
# ===========================================================================

def load_ground_truth(dataset_path: str) -> Dict[Tuple[str, str], dict]:
    return {key_of(c): c for c in read_json(dataset_path)}


def load_official_scorer():
    """Reuse the published scorer: a private reimplementation would diverge on
    Float rounding / List ordering / ANLS and break comparability."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from MMLongDocEval.eval_score import eval_score            # noqa: E402
    from evaluate_strategies import (                           # noqa: E402
        _normalize_pred,
        extract_pred_from_extracted_res,
        extract_pred_from_llm_answer,
    )
    return (eval_score, extract_pred_from_extracted_res,
            extract_pred_from_llm_answer, _normalize_pred)


def evaluate_cell(path: str, name: str,
                  gt_map: Dict[Tuple[str, str], dict],
                  gold_keyed: bool = False) -> Dict[str, Any]:
    """Every metric the reviewers asked for, on one cell.

      accuracy        = mean official score over all rows (MMLongDoc-Eval)
      answerable_acc  = mean official score over answerable rows
      false_refusal   = answerable rows predicted as a refusal   <- R1.2 / R3.2
      refusal_recall  = unanswerable rows correctly refused

    `gold_keyed` selects the row-identity policy:
      False (default)  dedup on (doc_id, question). This is what
                       `evaluate_strategies` and the V2 metrics use, and it is
                       what reproduces the paper's n=1081 on MMLongBench-Doc.
      True             dedup on (doc_id, question, gold). Needed on the
                       SmallerDataset, where the same question legitimately
                       appears twice with DIFFERENT reference answers (46% and
                       Not answerable); collapsing them would drop a question.
      hallucination   = unanswerable rows answered with a value
      precision       = correct / answered
      recall          = correct / answerable
    """
    eval_score, ext_from_extracted, ext_from_answer, normalize_pred = \
        load_official_scorer()

    def row_key(rec: Dict[str, Any]):
        """Row identity; see the `gold_keyed` note in the docstring."""
        if gold_keyed:
            return (str(rec.get("doc_id", "")), str(rec.get("question", "")),
                    str(rec.get("answer", "")))
        return key_of(rec)

    # Reuse the official `*_scored.json` pred+score VERBATIM when present: this
    # is what guarantees the reused published cells stay identical to the paper.
    # Pools are lists so a duplicate key can consume rows positionally.
    from collections import defaultdict
    official: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    scored_path = path.replace(".json", "_scored.json")
    if os.path.exists(scored_path):
        for r in read_json(scored_path):
            if isinstance(r, dict):
                official[row_key(r)].append(r)
        print(f"    reusing official predictions: {os.path.basename(scored_path)}")

    seen: set = set()
    scored: List[dict] = []
    for r in read_json(path):
        if not isinstance(r, dict) or str(r.get("status")) != "completed":
            continue
        key = row_key(r)

        gt = gt_map.get(key, {})
        gold = gt.get("answer", r.get("answer", ""))
        fmt = gt.get("answer_format", r.get("answer_format", "Str"))

        # ---- resolve the prediction -------------------------------------
        # An official row is only usable when it actually carries a prediction
        # and a score. Some published rows legitimately have pred=None (the
        # answer extractor produced nothing); treating those as present would
        # both mis-score and, worse, let them occupy a duplicate key slot so
        # that the REAL row of the same key gets dropped by the dedup below.
        off = None
        for cand in official.get(key, []):
            if (cand.get("score") is not None
                    and str(cand.get("pred") or "").strip()):
                off = cand
                break

        if off is not None:
            pred = str(off.get("pred", ""))
            score = float(off.get("score", 0.0))
            gold = off.get("answer", gold) or gold
            elapsed = float(off.get("elapsed", r.get("elapsed", 0)) or 0)
        else:
            pred = ""
            extracted = r.get("extracted_res")
            if extracted is not None and str(extracted) not in ("None", ""):
                pred = ext_from_extracted(str(extracted))
            if not pred:
                pred = ext_from_answer(r.get("llm_answer")
                                       or r.get("response") or "")
            if not pred:
                continue
            pred = normalize_pred(pred, gold, fmt)
            try:
                score = float(eval_score(gold, pred, fmt))
            except Exception:                          # noqa: BLE001
                score = 0.0
            elapsed = float(r.get("elapsed", 0) or 0)

        # Dedup AFTER a usable prediction is resolved, so the surviving row is
        # the one that can actually be scored.
        if key in seen:
            continue
        seen.add(key)

        scored.append({
            "key": key, "gold": gold, "pred": pred, "score": score,
            "unanswerable": is_unanswerable(gold),
            "abstained": looks_like_refusal(pred),
            "elapsed": elapsed,
            "gate_fired": bool(r.get("gate_fired")),
            "recheck_fired": bool(r.get("recheck_fired")),
        })

    ans = [s for s in scored if not s["unanswerable"]]
    unans = [s for s in scored if s["unanswerable"]]

    corr_ans = sum(s["score"] for s in ans)
    false_refusal = sum(1 for s in ans if s["abstained"])
    correct_refusal = sum(1 for s in unans if s["abstained"])
    halluc = len(unans) - correct_refusal
    answered = sum(1 for s in scored if not s["abstained"])
    total = len(scored)

    m: Dict[str, Any] = {
        "cell": name, "source": path,
        "n_total": total,
        "n_answerable": len(ans), "n_unanswerable": len(unans),
        "accuracy": round(sum(s["score"] for s in scored) / total * 100, 2)
        if total else 0.0,
        "answerable_acc": round(corr_ans / len(ans) * 100, 2) if ans else 0.0,
        "false_refusal_rate": round(false_refusal / len(ans) * 100, 2)
        if ans else 0.0,
        "refusal_recall": round(correct_refusal / len(unans) * 100, 2)
        if unans else 0.0,
        "hallucination_rate": round(halluc / len(unans) * 100, 2)
        if unans else 0.0,
        "precision": round(corr_ans / answered * 100, 2) if answered else 0.0,
        "recall": round(corr_ans / len(ans) * 100, 2) if ans else 0.0,
        "answered": answered,
        "false_refusals": false_refusal,
        "correct_refusals": correct_refusal,
        "hallucinations": halluc,
        "avg_elapsed": round(statistics.mean([s["elapsed"] for s in scored]), 2)
        if total else 0.0,
    }
    m["_per_row"] = {
        s["key"]: {"gold_unanswerable": s["unanswerable"],
                   "abstained": s["abstained"],
                   "correct": s["score"] >= 0.5}
        for s in scored}
    return m


# --- paired statistics ------------------------------------------------------

def mcnemar(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    ra, rb = a["_per_row"], b["_per_row"]
    common = set(ra) & set(rb)
    only_a = sum(1 for k in common if ra[k]["correct"] and not rb[k]["correct"])
    only_b = sum(1 for k in common if rb[k]["correct"] and not ra[k]["correct"])
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        from math import comb
        p = min(sum(comb(n, i) for i in range(min(only_a, only_b) + 1))
                * 2 / 2 ** n, 1.0)
    return {"comparison": f"{a['cell']} vs {b['cell']}", "only_a": only_a,
            "only_b": only_b, "p_exact": round(p, 5)}


def bootstrap_delta(a: Dict[str, Any], b: Dict[str, Any],
                    n_boot: int = 10000, seed: int = 0) -> Optional[Dict[str, Any]]:
    import random
    rng = random.Random(seed)
    ra, rb = a["_per_row"], b["_per_row"]
    common = sorted(set(ra) & set(rb))
    if not common:
        return None
    deltas = []
    for _ in range(n_boot):
        s = 0
        for _ in range(len(common)):
            k = rng.choice(common)
            s += ra[k]["correct"] - rb[k]["correct"]
        deltas.append(s / len(common) * 100)
    deltas.sort()
    obs = (sum(ra[k]["correct"] for k in common)
           - sum(rb[k]["correct"] for k in common)) / len(common) * 100
    return {"delta_pp": round(obs, 2),
            "ci95": [round(deltas[int(0.025 * n_boot)], 2),
                     round(deltas[int(0.975 * n_boot)], 2)]}


# ===========================================================================
# Reporting
# ===========================================================================

def print_table(metrics: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 112)
    print("REFUSAL-GATING ABLATION -- MAIN TABLE "
          "(accuracy = official continuous MMLongDoc-Eval score)")
    print("=" * 112)
    print(f"{'cell':<5}{'arch':<6}{'gate':<6}{'rechk':<7}{'n':>5}{'Acc%':>8}"
          f"{'AnsAcc%':>9}{'FalseRef%':>11}{'RefRecall%':>12}{'Halluc%':>9}"
          f"{'Prec%':>7}{'Rec%':>7}")
    print("-" * 112)
    for cell in CELLS:
        m = metrics.get(cell.name)
        if not m:
            print(f"{cell.name:<5}{cell.arch:<6}"
                  f"{'ON' if cell.use_evidence_gate else 'OFF':<6}"
                  f"{'ON' if cell.use_recheck else 'OFF':<7}{'(not run)':>40}")
            continue
        print(f"{cell.name:<5}{cell.arch:<6}"
              f"{'ON' if cell.use_evidence_gate else 'OFF':<6}"
              f"{'ON' if cell.use_recheck else 'OFF':<7}"
              f"{m['n_total']:>5}{m['accuracy']:>8.2f}{m['answerable_acc']:>9.2f}"
              f"{m['false_refusal_rate']:>11.2f}{m['refusal_recall']:>12.2f}"
              f"{m['hallucination_rate']:>9.2f}{m['precision']:>7.2f}"
              f"{m['recall']:>7.2f}")
    print("=" * 112)


def print_effects(metrics: Dict[str, Dict[str, Any]]) -> None:
    """Per-mechanism attribution plus the architecture DiD."""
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

    # Attribution on the RAG side.
    show("[RE-CHECK] effect (gate held ON)", "R0", "R1")
    show("Predicate E + [RE-CHECK] effect (both removed)", "R0", "R2")
    show("[RE-CHECK] without predicate E", "R3", "R2")
    # Attribution on the baseline side.
    show("Equivalent gate effect on the baseline", "F1", "F0")
    show("[RE-CHECK] analogue on the baseline", "F1", "F2")

    # The architecture DiD, holding gating equal.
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
  DiD(refusal recall) >> 0 : the graph advantage SURVIVES gate equalisation.
  DiD(refusal recall) ~  0 : the published gain was the GATE, not the graph;
                             reframe the contribution accordingly.
""")
    else:
        missing = [k for k in ("R0", "R2", "F1", "F0") if k not in metrics]
        print(f"\n[DiD] not computable yet -- missing cells: {missing}")
    print("=" * 90)


def write_markdown(metrics: Dict[str, Dict[str, Any]], path: str) -> None:
    lines = ["# Refusal-gating ablation", "",
             "Accuracy is the official continuous MMLongDoc-Eval score. "
             "`FalseRef%` is measured on answerable questions and is the "
             "over-refusal cost the reviewers asked to see.", "",
             "| Cell | Arch | Gate | Recheck | n | Acc % | AnsAcc % | "
             "FalseRef % | RefRecall % | Halluc % | Prec % | Rec % |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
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
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Refusal-gating ablation: Graph M-RAG vs full-document, "
                    "with predicate E and [RE-CHECK] toggled independently.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--arch", choices=["rag", "full"], help="architecture to run")
    ap.add_argument("--cells", default="", help="e.g. R1,R2 or F1,F2")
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
    ap.add_argument("--llm-api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--llm-model", default="Qwen/Qwen3-VL-32B-Thinking")
    ap.add_argument("--baseline-gate", choices=["lexical", "selfjudge", "answer"],
                    default="selfjudge")
    ap.add_argument("--max-images", type=int, default=8,
                    help="page images per question. 0 = ALL pages (what the "
                         "published baseline did, but needs a large-context "
                         "server). Default 8 fits a 16k-token vLLM. Use the SAME "
                         "value for every baseline cell you compare.")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--limit-rows", type=int, default=0, help="smoke test")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.list_cells:
        print("Refusal-gating ablation design")
        print("-" * 82)
        for c in CELLS:
            have = cell_path(c, args.output_dir)
            origin = ("reused: " + os.path.basename(have)) if have else \
                     "MISSING (must run)"
            g = "gate=ON " if c.use_evidence_gate else "gate=OFF"
            r = "recheck=ON " if c.use_recheck else "recheck=OFF"
            print(f"  {c.name:<3} arch={c.arch:<5} {g}  {r}  {origin}")
            print(f"      {c.label}")
        print("-" * 82)
        print(f"dataset  : {args.dataset}")
        print(f"output   : {args.output_dir}")
        print(f"RAG API  : {args.base_url}")
        print(f"LLM      : {args.llm_base_url} ({args.llm_model})")
        return

    if args.arch:
        names = [n.strip().upper() for n in args.cells.split(",") if n.strip()]
        if not names:
            ap.error("--arch requires --cells, e.g. --cells R1,R2")
        dataset = read_json(args.dataset)
        hash_map = read_json(args.hash_map)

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
                run_rag_cell(cell, base_url=args.base_url, dataset=dataset,
                             hash_map=hash_map, output_dir=args.output_dir,
                             limit_rows=args.limit_rows or None)
            else:
                run_full_cell(cell, llm_base_url=args.llm_base_url,
                              api_key=args.llm_api_key, model=args.llm_model,
                              dataset=dataset, hash_map=hash_map,
                              pdf_cache=args.pdf_cache,
                              output_dir=args.output_dir,
                              baseline_gate=args.baseline_gate,
                              max_images=args.max_images, dpi=args.dpi,
                              limit_rows=args.limit_rows or None)
        return

    if not args.evaluate:
        ap.print_help()
        return

    gt_map = load_ground_truth(args.dataset)
    metrics: Dict[str, Dict[str, Any]] = {}
    for cell in CELLS:
        path = cell_path(cell, args.output_dir)
        if not path:
            print(f"[{cell.name}] skipped -- no run available")
            continue
        # gold_keyed=False reproduces the paper's n=1081 dedup exactly.
        m = evaluate_cell(path, cell.name, gt_map, gold_keyed=False)
        metrics[cell.name] = m
        write_json(os.path.join(args.output_dir, f"{cell.name}_scored.json"),
                   {k: v for k, v in m.items() if k != "_per_row"})
        print(f"[{cell.name}] scored {m['n_total']} rows "
              f"(acc {m['accuracy']:.2f}%) from {os.path.basename(path)}")

    if not metrics:
        print("nothing to score")
        return

    print_table(metrics)
    print_effects(metrics)

    print("\nPAIRED COMPARISONS (McNemar exact + paired bootstrap)")
    print("-" * 88)
    for a, b in [("R3", "R2"), ("R1", "R0"), ("F1", "F0"), ("R0", "F0")]:
        if a in metrics and b in metrics:
            mc = mcnemar(metrics[a], metrics[b])
            bs = bootstrap_delta(metrics[a], metrics[b])
            ci = (f" delta={bs['delta_pp']:+.2f}pp "
                  f"95%CI[{bs['ci95'][0]:+.2f},{bs['ci95'][1]:+.2f}]") if bs else ""
            print(f"  {mc['comparison']:<14} only_{a}={mc['only_a']:>4} "
                  f"only_{b}={mc['only_b']:>4} p={mc['p_exact']:.4f}{ci}")

    summary = {k: {kk: vv for kk, vv in v.items() if kk != "_per_row"}
               for k, v in metrics.items()}
    write_json(os.path.join(args.output_dir, "ablation_summary.json"), summary)
    write_markdown(summary, os.path.join(args.output_dir, "ABLATION_RESULTS.md"))


if __name__ == "__main__":
    main()
