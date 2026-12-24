"""Score several models once on the dev split and apply the promotion gate to every pair.

python scripts/gate_matrix.py base= sft=artifacts/sft worse=artifacts/loop/cycle2/dpo
"""

from __future__ import annotations

import os
import sys

from tracetopolicy.loop import DEFAULT_THRESHOLDS, _eval_adapter, gate
from tracetopolicy.model_config import resolve_model_config
from tracetopolicy.splits import get_splits, load_tasks
from tracetopolicy.training_utils import write_json
from tracetopolicy.warehouse import connect


def main() -> None:
    models = dict(argument.split("=", 1) for argument in sys.argv[1:])
    dev = set(get_splits()["dev"])
    tasks = [task for task in load_tasks() if task["task_id"] in dev]
    con = connect(os.environ.get("TRACETOPOLICY_WAREHOUSE", "data/warehouse.duckdb"))
    base = resolve_model_config().base_model
    metrics = {}
    for name, adapter in models.items():
        metrics[name] = _eval_adapter(base, adapter or None, con, tasks, {}, seed=1234)["metrics"]
        print(name, metrics[name]["accuracy_final"], flush=True)
    decisions = []
    for incumbent in models:
        for candidate in models:
            if incumbent != candidate:
                promote, reasons, _ = gate(
                    metrics[incumbent], metrics[candidate], DEFAULT_THRESHOLDS
                )
                decisions.append(
                    {
                        "incumbent": incumbent,
                        "candidate": candidate,
                        "promote": promote,
                        "reasons": reasons,
                    }
                )
    write_json(
        "results/gate_matrix.json",
        {"base_model": base, "tasks": len(tasks), "metrics": metrics, "decisions": decisions},
    )


if __name__ == "__main__":
    main()
