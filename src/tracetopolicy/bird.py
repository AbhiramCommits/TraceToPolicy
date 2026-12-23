"""Execution accuracy on BIRD mini-dev (500 questions over 11 SQLite databases).

Questions and gold SQL: https://huggingface.co/datasets/birdsql/bird_mini_dev (CC BY-SA 4.0).
Databases: the official ``minidev.zip``. Neither is committed here. An answer counts as
correct by the benchmark's own rule: the *set* of returned rows equals the gold set.

    python -m tracetopolicy.bird fetch
    python -m tracetopolicy.bird eval      # results/bird/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .agent import NL2SQLAgent
from .eval import _per_task_metrics, bootstrap_ci, paired_bootstrap_ci
from .model_config import resolve_model_config
from .training_utils import write_json
from .warehouse import QueryResult

ROOT = Path("data/bird")
QUESTIONS_URL = (
    "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
)
QUESTIONS_SHA256 = "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
DATABASES_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
VARIANTS = {"baseline": None, "sft": "artifacts/sft", "dpo": "artifacts/dpo"}


def fetch(root: Path = ROOT) -> None:
    """Download the questions and unpack only the ``.sqlite`` files."""
    (root / "databases").mkdir(parents=True, exist_ok=True)
    questions = root / "questions.jsonl"
    urllib.request.urlretrieve(QUESTIONS_URL, questions)
    digest = hashlib.sha256(questions.read_bytes()).hexdigest()
    if digest != QUESTIONS_SHA256:
        raise RuntimeError(f"unexpected questions file (sha256 {digest}); the release has changed")
    archive = root / "minidev.zip"
    if not archive.exists():
        urllib.request.urlretrieve(DATABASES_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.endswith(".sqlite") and "__MACOSX" not in name:
                with zf.open(name) as src, open(root / "databases" / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def load_questions(root: Path = ROOT) -> list[dict]:
    tasks = []
    for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        hint = f"\nHint: {q['evidence']}" if q["evidence"] else ""
        tasks.append(
            {
                "task_id": f"bird{q['question_id']}",
                "question": q["question"] + hint,
                "gold_sql": q["SQL"],
                "category": q["difficulty"],
                "db_id": q["db_id"],
            }
        )
    return tasks


def connect(db_id: str, root: Path = ROOT) -> sqlite3.Connection:
    path = (root / "databases" / f"{db_id}.sqlite").resolve()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def schema_text(conn: sqlite3.Connection) -> str:
    """Same compact format as the warehouse schema; names that need quotes get them."""

    def quoted(name: str) -> str:
        return name if name.isidentifier() else f"`{name}`"

    lines = []
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for (table,) in tables:
        cols = conn.execute(f"PRAGMA table_info(`{table}`)").fetchall()
        lines.append(f"{quoted(table)}(" + ", ".join(f"{quoted(c[1])} {c[2]}" for c in cols) + ")")
    return "\n".join(lines)


def run_sqlite(conn: sqlite3.Connection, sql: str, timeout_s: float = 30.0) -> QueryResult:
    start = time.perf_counter()
    timer = threading.Timer(timeout_s, conn.interrupt)
    timer.daemon = True
    timer.start()
    try:
        rows = conn.execute(sql).fetchall()
        return QueryResult(ok=True, rows=rows, latency_ms=(time.perf_counter() - start) * 1000.0)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        timed_out = "interrupted" in str(exc)
        return QueryResult(
            ok=False,
            error=str(exc),
            error_type="timeout" if timed_out else type(exc).__name__,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            timed_out=timed_out,
        )
    finally:
        timer.cancel()


def same_rows(pred: QueryResult, gold: QueryResult) -> bool:
    """BIRD's execution accuracy: order and duplicates are ignored."""
    return set(pred.rows) == set(gold.rows)


def run_variant(generator, tasks: list[dict], gold: dict, args, name: str) -> list[dict]:
    by_db = defaultdict(list)
    for task in tasks:
        by_db[task["db_id"]].append(task)
    out = []
    for db_id, group in by_db.items():
        conn = connect(db_id, args.root)
        agent = NL2SQLAgent(
            generator,
            conn,
            max_turns=args.max_turns,
            timeout_s=args.timeout_s,
            model_name=name,
            max_new_tokens=args.max_new_tokens,
            gold_feedback=False,
            dialect="sqlite",
            schema=schema_text(conn),
            execute=run_sqlite,
            equal=same_rows,
        )
        records = [r.to_json() for r in agent.run_tasks(group, gold, split="bird")]
        for task in group:
            row = _per_task_metrics(records, task["task_id"])
            row["db_id"], row["difficulty"] = db_id, task["category"]
            row["sql"] = [r["generated_sql"] for r in records if r["task_id"] == task["task_id"]][
                -1
            ]
            out.append(row)
        conn.close()
        solved = sum(r["final_correct"] for r in out)
        print(f"[bird] {name} {db_id}: {solved}/{len(out)} so far", flush=True)
    return out


def summarize(rows: list[dict], baseline: list[dict] | None, n_boot: int = 10000) -> dict:
    final = [float(r["final_correct"]) for r in rows]
    out = {
        "n": len(rows),
        "first_attempt": bootstrap_ci([float(r["turn1_correct"]) for r in rows], n_boot),
        "final": bootstrap_ci(final, n_boot),
        "by_difficulty": {
            d: bootstrap_ci([float(r["final_correct"]) for r in rows if r["difficulty"] == d])
            for d in ("simple", "moderate", "challenging")
        },
        "mean_attempts": float(np.mean([r["turns_used"] for r in rows])),
        "guardrail_blocks": sum(r["violations"] for r in rows),
        "mean_tokens": float(np.mean([r["tokens"] for r in rows])),
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows])),
    }
    if baseline is not None:
        base = [float(r["final_correct"]) for r in baseline]
        out["delta_vs_baseline"] = paired_bootstrap_ci(final, base, n_boot)
        out["wins"] = sum(a > b for a, b in zip(final, base, strict=True))
        out["losses"] = sum(a < b for a, b in zip(final, base, strict=True))
    return out


def evaluate(args) -> dict:
    from .inference import get_generator

    tasks = load_questions(args.root)[: args.limit]
    gold = {}
    for db_id in {t["db_id"] for t in tasks}:
        conn = connect(db_id, args.root)
        for t in tasks:
            if t["db_id"] == db_id:
                gold[t["task_id"]] = run_sqlite(conn, t["gold_sql"], 120.0)
        conn.close()
    failed = [k for k, v in gold.items() if not v.ok]
    if failed:
        raise RuntimeError(f"gold SQL failed for {failed}")

    mcfg = resolve_model_config()
    report = {
        "benchmark": "BIRD mini-dev (SQLite)",
        "questions_sha256": QUESTIONS_SHA256,
        "model": mcfg.base_model,
        "tier": mcfg.tier,
        "load_in_4bit": mcfg.load_in_4bit,
        "max_turns": args.max_turns,
        "metric": "execution accuracy (row sets equal)",
        "variants": {},
        "per_question": {},
    }
    baseline = None
    for name in args.variants:
        adapter = VARIANTS[name]
        gen = get_generator(
            mcfg.base_model,
            device=mcfg.device,
            adapter_path=adapter,
            backend="transformers",
            load_in_4bit=mcfg.load_in_4bit,
            max_seq_length=args.max_prompt_tokens,
            batch_size=args.batch_size,
        )
        rows = run_variant(gen, tasks, gold, args, name)
        del gen
        baseline = rows if name == "baseline" else baseline
        report["variants"][name] = summarize(rows, None if name == "baseline" else baseline)
        report["per_question"][name] = rows
        write_json(os.path.join(args.out, "report.json"), report)
        acc = report["variants"][name]["final"]
        print(f"[bird] {name}: {acc['mean']:.3f} [{acc['lo']:.3f}, {acc['hi']:.3f}]", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["fetch", "eval"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", default="results/bird")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--timeout-s", type=float, default=30.0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    args = ap.parse_args(argv)
    if args.command == "fetch":
        fetch(args.root)
    else:
        evaluate(args)


if __name__ == "__main__":  # pragma: no cover
    main()
