# TraceToPolicy

An agent that answers questions with SQL, and a loop that trains it on its own attempts. Queries that return the right rows
become training examples, wrong ones become counter-examples, and a gate decides whether the new model replaces the old one.
No people and no other model judge the answers.

**Measured with:** Qwen2.5-7B-Instruct in 4 bits with LoRA adapters, on one NVIDIA A40.

## Results

**Training did not make the agent better.** All intervals are 95% bootstrap intervals.

| Model | Test tasks solved (20) | BIRD mini-dev solved (500) | BIRD change against the base model |
| --- | ---: | ---: | ---: |
| Base | 55% [35, 75] | 5.8% [3.8, 7.8] | |
| + SFT (71 examples, 5.9 min) | 55% [35, 75] | 4.2% [2.6, 6.0] | −1.6 points [−3.8, 0.6] |
| + DPO after SFT (96 pairs, 6.3 min) | 45% [25, 65] | 5.8% [3.8, 8.0] | 0.0 points [−2.4, 2.4] |

- **Test tasks** use this repo's synthetic shop database. No test question appears in the training data.
- **[BIRD mini-dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)** has 11 real SQLite databases that the agent never trained on.
  This release rates 460 of its 500 questions "challenging", so these scores can't be compared with published ones.
  The agent sees table and column names but no example values, which may explain part of the low score.

The training data is the likely limit, though I did not test that: 2,236 attempts gave correct SQL for 71 of 97 training tasks, and all of it was written
by the base model itself.

### The gate

A new model must solve more of the 21 development tasks, must not break more than two solved tasks in any one way, and must not use over 25% more
tokens per solved task.

| Current model | New model | Decision |
| --- | --- | --- |
| Base (57%) | trained in loop cycle 1 (57%) | refused: no better |
| Base (57%) | trained on deliberately wrong SQL (0%) | refused: solves fewer, breaks 12 tasks |
| Trained on wrong SQL (0%) | Base (57%) | accepted |

The third row failed at first. The old gate compared total counts of each kind of error, and refused the better model because some errors
became more common once others were gone. It now compares task by task. No trained model has beaten the base model, so the gate has only been
seen accepting a better model in this reversed test. All 20 combinations are in
[`gate_matrix.json`](results/gate_matrix.json).

## How it works

1. **Try.** The agent writes a query, runs it on DuckDB and gets up to three attempts. Only `SELECT` is allowed.
2. **Label.** The rows are compared with those of the reference query. The shortest correct query becomes an SFT example; a correct and a wrong
   query for the same question become a DPO pair.
3. **Train.** SFT first, then DPO starting from the SFT adapter.
4. **Gate.** The new adapter is promoted or dropped, and the decision goes into a registry and a [dashboard](results/dashboard.html).

`airflow/` has a daily schedule for these steps. `drift.py` compares new attempts with the training ones.

## Checked and not checked

- **Checked:** both training stages and the loop on a GPU, the gate in both directions, BIRD scores recounted with a separate script, and unit tests in CI.
- **Not checked:** the Airflow schedule on a running Airflow, the vLLM backend, and real users' questions.

## Run it

```bash
make setup warehouse traces label    # attempts and training data
make sft dpo eval                    # train, then compare on the test tasks
make loop                            # two cycles, the second with wrong SQL on purpose
python -m tracetopolicy.bird fetch   # 800 MB
python -m tracetopolicy.bird eval
make test                            # no GPU needed
```

With 24 GB of GPU memory it trains the 7B model. Smaller GPUs get the 1.5B model, and a CPU the 0.5B one.
[`results/README.md`](results/README.md) lists the result files.

## Limitations

- 20 test tasks and 21 development tasks only show large differences.
- One training run per stage, with one seed.
- The loop's "live" questions are the first 20 training tasks, so the drift alarm always fires there (PSI 9). It shows that the
  alarm works, not that anything drifted.

## What I learned

- Training on a model's own correct answers mostly teaches it what it already knows. I need harder tasks that it sometimes solves,
  not more attempts at easy ones.
- A gate has to be tested in both directions. Mine blocked the bad model, and it would also have kept it forever.
- A public benchmark changed my view of the project: 55% on my own database became 6% on databases I didn't design.
