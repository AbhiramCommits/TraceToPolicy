# Baseline vs SFT vs DPO (held-out test split)

Base model: `Qwen/Qwen2.5-7B-Instruct` (tier `cuda_24gb`, device `cuda`), 20 test tasks, 10000 bootstrap samples.

| variant | acc@1 | acc@1 95% CI | final acc | final 95% CI | turns-to-success | guardrail-viol rate | tok/task | ms/task | win/tie/loss vs baseline | win rate |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.500 | [0.300, 0.700] | 0.550 | [0.350, 0.750] | 1.09 | 0.000 | 390 | 561 | - | - |
| sft | 0.550 | [0.350, 0.750] | 0.550 | [0.350, 0.750] | 1.00 | 0.045 | 351 | 1331 | 2/16/2 | 0.100 |
| dpo | 0.450 | [0.250, 0.650] | 0.450 | [0.250, 0.650] | 1.00 | 0.000 | 302 | 728 | 1/16/3 | 0.050 |

## Per-failure-mode delta vs baseline

| variant | correct | syntax_error | wrong_table | missing_join | bad_aggregation | wrong_filter | empty_result | timeout | guardrail_block |
|---|---|---|---|---|---|---|---|---|---|
| sft | 0 | 0 | 0 | 0 | 0 | 1 | -1 | 0 | 0 |
| dpo | -2 | 0 | 0 | 0 | 1 | 2 | -1 | 0 | 0 |
