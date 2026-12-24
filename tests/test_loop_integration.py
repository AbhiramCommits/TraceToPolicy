"""Integration test for the continuous-learning loop with stubbed training/eval.

Exercises ``run_cycles`` end to end (harvest -> label -> train -> gate) without
loading any model weights, and asserts a genuine promote followed by a genuine
rollback on the degraded cycle.
"""

from tests.fakes import gold_generator
from tracetopolicy import inference, loop, train_dpo, train_sft
from tracetopolicy.splits import get_splits, load_tasks
from tracetopolicy.warehouse import build_warehouse


def test_run_cycles_promote_then_rollback(tmp_path, monkeypatch):
    wh = str(tmp_path / "w.duckdb")
    build_warehouse(wh)
    monkeypatch.setenv("TRACETOPOLICY_WAREHOUSE", wh)
    monkeypatch.setenv("TRACETOPOLICY_DEVICE", "cpu")
    monkeypatch.setattr(loop, "REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setattr(loop, "write_json", lambda *a, **k: None)

    # stub training so no weights are produced
    monkeypatch.setattr(train_sft, "main", lambda cfg: {"stage": "sft", "wall_clock_minutes": 0.0})
    monkeypatch.setattr(train_dpo, "main", lambda cfg: {"stage": "dpo", "wall_clock_minutes": 0.0})

    calls = []

    def fake_eval(base, adapter, con, tasks, cfg, seed):
        calls.append((adapter, {t["task_id"] for t in tasks}))
        share = 0.5 if adapter is None else 0.2 if "cycle2" in adapter else 0.9
        solved = int(len(tasks) * share)
        modes = ["correct"] * solved + ["wrong_filter"] * (len(tasks) - solved)
        m = {
            "accuracy_final": solved / len(tasks),
            "mean_tokens_per_task": 100.0,
            "task_outcomes": dict(zip([t["task_id"] for t in tasks], modes, strict=True)),
        }
        return {"metrics": m, "per_task": []}

    monkeypatch.setattr(loop, "_eval_adapter", fake_eval)

    tasks_all = load_tasks()
    train_ids = set(get_splits()["train"])
    live = [t for t in tasks_all if t["task_id"] in train_ids][:3]
    monkeypatch.setattr(
        inference, "get_generator_with_fallback", lambda *a, **k: (gold_generator(live), [])
    )

    out = loop.run_cycles(cycles=2, config_path=None)
    decisions = [c["decision"] for c in out["cycles"]]
    assert decisions == ["promote", "rollback"]
    assert out["final_current"] == "v1"
    assert "improved" in out["cycles"][0]["reasons"][0]
    assert any("did not improve" in r for r in out["cycles"][1]["reasons"])
    # The gate uses the dev split, never the tasks the candidate trained on.
    assert all(ids == set(get_splits()["dev"]) for _, ids in calls)
    # After a promotion the promoted adapter is the incumbent, not the base model.
    incumbents = [adapter for adapter, _ in calls[::2]]
    assert incumbents[0] is None
    assert "cycle1" in incumbents[1]

    # A later run starts at a new number, so the promoted model's files stay as they are.
    later = loop.run_cycles(cycles=1)["cycles"][0]
    assert later["version"] == "v3" and "cycle3" in later["candidate_adapter"]
