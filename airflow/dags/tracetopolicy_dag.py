"""Airflow: one cycle of the continuous-learning loop per day.

Without Airflow, ``python -m tracetopolicy.cli loop --cycles 1`` does the same.
"""

from __future__ import annotations

import pendulum
from airflow.decorators import dag, task


@dag(
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["tracetopolicy"],
)
def tracetopolicy_continuous_learning():
    @task
    def cycle() -> dict:
        from tracetopolicy.loop import run_cycles

        entry = run_cycles(1, corrupt_even_cycles=False)["cycles"][0]
        return {key: entry[key] for key in ("version", "decision", "reasons")}

    cycle()


tracetopolicy_continuous_learning()
