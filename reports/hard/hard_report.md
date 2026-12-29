# Hard slice (contract v1.1)

_Generated 2026-12-05 by `python -m commentary.eval.hard_report` from `data/processed_v11/events_hard.jsonl` and `reports/hard/preds/`._

194 deliveries from **test matches only**: 118 non-striker out, 35 not a boundary, 41 striker out after runs. A line counts as a fact error if the rule-based checker finds any error in it (`commentary.eval.factcheck`), including saying the wrong player is out or calling overthrows a boundary.

| System | Fact errors (95% CI) | non-striker out (n=118) | not a boundary (n=35) | striker out after runs (n=41) |
|---|---|---|---|---|
| Base Qwen3-4B (Q4_K_M, CPU) | 4.6% (2.5-8.6) | 2.5% | 17.1% | 0.0% |
| Fine-tuned v1 (Q4_K_M, CPU) | 4.1% (2.1-7.9) | 0.8% | 20.0% | 0.0% |
| **Fine-tuned v2 (Q4_K_M, CPU)** | 0.5% (0.1-2.9) | 0.8% | 0.0% | 0.0% |
| Teacher Gemma 4 E4B (Q4_0, CPU, v1.1 style guide) | 4.1% (2.1-7.9) | 0.8% | 5.7% | 12.2% |

## Most common errors

- Base Qwen3-4B (Q4_K_M, CPU): `boundary:non_boundary_not_explained` 2, `runs:run_count_not_mentioned` 2, `wicket:wrong_player_out` 2, `wicket:invented_dismissal` 1
- Fine-tuned v1 (Q4_K_M, CPU): `boundary:non_boundary_not_explained` 7, `wicket:type_not_mentioned` 1
- **Fine-tuned v2 (Q4_K_M, CPU)**: `wicket:wrong_player_out` 1
- Teacher Gemma 4 E4B (Q4_0, CPU, v1.1 style guide): `wicket:wrong_player_out` 6, `runs:run_count_not_mentioned` 1, `boundary:non_boundary_not_explained` 1
