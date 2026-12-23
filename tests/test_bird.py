import argparse
import json
import sqlite3

from tests.fakes import ScriptedGenerator
from tracetopolicy import bird


def _root(tmp_path):
    (tmp_path / "databases").mkdir()
    con = sqlite3.connect(tmp_path / "databases" / "shop.sqlite")
    con.execute("CREATE TABLE `order items` (id INTEGER, `unit price` REAL)")
    con.executemany("INSERT INTO `order items` VALUES (?, ?)", [(1, 2.0), (2, 2.0), (3, 5.0)])
    con.commit()
    con.close()
    q = {
        "question_id": 7,
        "db_id": "shop",
        "question": "Which prices exist?",
        "evidence": "price means `unit price`",
        "SQL": "SELECT DISTINCT `unit price` FROM `order items`",
        "difficulty": "simple",
    }
    (tmp_path / "questions.jsonl").write_text(json.dumps(q) + "\n")
    return tmp_path


def _args(root):
    return argparse.Namespace(root=root, max_turns=3, timeout_s=5.0, max_new_tokens=32)


def test_schema_quotes_names_with_spaces(tmp_path):
    text = bird.schema_text(bird.connect("shop", _root(tmp_path)))
    assert text == "`order items`(id INTEGER, `unit price` REAL)"


def test_variant_repairs_sqlite_errors_and_ignores_duplicates(tmp_path):
    root = _root(tmp_path)
    tasks = bird.load_questions(root)
    assert "Hint: price means" in tasks[0]["question"]
    conn = bird.connect("shop", root)
    gold = {tasks[0]["task_id"]: bird.run_sqlite(conn, tasks[0]["gold_sql"])}
    gen = ScriptedGenerator(["SELECT x FROM nope", "SELECT `unit price` FROM `order items`"])
    rows = bird.run_variant(gen, tasks, gold, _args(root), "fake")
    assert rows[0]["turns_used"] == 2
    assert rows[0]["turn1_correct"] is False
    assert rows[0]["final_correct"] is True  # duplicates do not matter in BIRD's metric
    summary = bird.summarize(rows, rows, n_boot=10)
    assert summary["final"]["mean"] == 1.0
    assert summary["wins"] == summary["losses"] == 0


def test_runaway_query_times_out(tmp_path):
    conn = bird.connect("shop", _root(tmp_path))
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    result = bird.run_sqlite(conn, sql, timeout_s=0.2)
    assert result.timed_out and not result.ok
