# Iteration 2 plan: tell the model who got out and how the runs came

Status: planned 2026-12-04, done 2026-12-05. Results are under "Results after retraining" below.
The contract change also touches `cricket-vision`, so that repo's part is listed separately at the end.

## Why: measured problems

**Real-clip test.** I ran the last over of England's innings in the 2019 World Cup final (6 balls) through `POST /v1/commentary`. Three of the six lines were wrong (`examples/cwc2019_final_over.json`, `scripts/caption_clip.py`):

| Ball | What happened | What the model said | Cause |
|---|---|---|---|
| 49.4 | 2 runs + 4 overthrows | "loft it over the boundary for a massive six" | Outcome `"6"` can't say "not a boundary" |
| 49.5 | Rashid (non-striker) run out, 1 run completed | "Stokes is run out" | No field for who is out; the model assumes it's the batter on strike |
| 49.6 | Wood (non-striker) run out, 1 run completed | "Stokes is run out" | Same |

I wrote the real detail into the free-text `shot` field. The model ignored it, because nothing like that appeared in training.

**The training data had the same flaw.** I joined each iteration-1 run-out row back to its Cricsheet delivery:

| Split | Run-out rows | Non-striker was out | Target line names the striker as out | Runs scored on the ball |
|---|---|---|---|---|
| train | 160 | 68 | **52** | 73 |
| val | 9 | 3 | 2 | 5 |
| test | 13 | 6 | 4 | 4 |

The fact checker couldn't catch this because the event never carried the fact. So the headline fact-error rate doesn't measure it.

**How common these cases are.** From a 10% sample of the Cricsheet archive (1,040 of 10,401 matches, 332,550 deliveries):
- **Run-outs:** 9.4% of wickets. **48% of them dismiss the non-striker**, and 33% come after at least one completed run.
- **Non-boundary 4s and 6s plus 5- and 7-run balls** (overthrows, all-run): about 0.02% of deliveries, roughly 650 in the whole archive. Iteration 1 dropped all of them.

## Contract v1.1: additive, so v1 clients keep working

`delivery` gains three optional fields. A v1 client that doesn't send them gets exactly today's behaviour.

| Field | Type | Meaning | When absent |
|---|---|---|---|
| `dismissed` | str | The player who is out (wicket balls) | Assumed to be `batter`, as now |
| `runs` | int 0–7 | Runs scored off the bat on this ball, including runs completed before a run-out | Derived from `outcome` |
| `boundary` | bool | `false` when 4 or 6 runs were all run or came from overthrows | 4 and 6 are boundaries |

`outcome` also gains `"5"` and `"7"` (overthrow totals). The change goes in the README's "API contract" section as v1.1.

**Rendering.** `prompt.render_event` adds plain lines such as "Out: AU Rashid (non-striker), after 1 completed run" and "6 runs, not a boundary (2 run + 4 overthrows)". `PROMPT_VERSION` is bumped. Training and serving still share one renderer.

## Data

1. **Classifier.** `cricsheet.classify` keeps non-boundary 4s and 6s and 5- and 7-run balls instead of dropping them. On wicket balls it records `player_out` and `runs.batter`.
2. **Sampling.** Splits stay by match, and val/test stay exactly as they are, so v1 and v2 compare on the same 600 events. Train adds every eligible non-boundary or 5/7 ball and up-weights run-outs, aiming for about 600 run-outs, half of them non-striker.
3. **Hard-case test slice.** About 200 new events from **test matches only**: non-striker run-outs, run-outs with runs, non-boundary 4s and 6s, and 5s. Scored separately.
4. **Teacher.** Same local Gemma 4 E4B. The style guide gets three rules and examples: non-striker run-out, runs plus run-out, and overthrow boundary. Only new or changed rows are regenerated: about 1,800 calls at 3.3 s each, about 1.7 h of CPU, $0. The 52 known-wrong run-out lines are among them.

**As built** (`python -m commentary.data.augment_v11`; counts from `data/processed_v11/events_v11_stats.json`):

| Split | Rows | What changed |
|---|---|---|
| train | 11,971 | 10,800 v1 rows (108 wicket prompts changed: who was out or runs completed) + 731 non-boundary balls (440 fives, 251 fours, 37 sixes, 3 sevens) + 440 run-outs, for 600 run-outs in all (288 of the non-striker, 352 after completed runs) |
| hard | 194 | test matches only: 35 non-boundary balls + 159 run-outs (118 of the non-striker, 73 after completed runs); 9 are v1 test rows with the new fields |
| val, test | 600 each | unchanged, byte for byte |

No match appears in both train and hard. 1,279 train rows (1,171 new + 108 changed) go to the teacher; the other 10,692 keep their v1 lines.

**Teacher pilot (30 rows), and what it changed.** The first guide had one non-striker example ("Kohli nudges… Pandya is run out"). Gemma copied it onto striker run-outs: three of seven "run out after 1 run" lines said the non-striker was out, and checker v3 accepted them, because it only checked the other direction. It also rejected correct lines such as "they scramble for five runs". The fixes:
- a rule that with no `Out:` line the batter on strike is out, plus a balancing example (Root, run out after one run);
- a checker rule `wicket:wrong_player_out` for "the non-striker is (run) out" on a striker dismissal, which ignores "at the non-striker's end";
- running vocabulary (scramble, scamper, sprint, running, between the wickets) as a valid explanation for non-boundary runs.

On the same 30 rows, first-try acceptance went from 18/30 to 26/30 and final acceptance from 26 to 30. The new rules changed no iteration-1 verdict (this was before the 2026-12-05 checker update at the end of this file): fact errors on the 600-event test set stay 53 / 67 / 1 / 3 / 66 / 0 across the six systems, and all 11,526 accepted v1 teacher lines still pass.

**Full teacher run.** 1,279 rows, 1,448 calls, 49 min on CPU, p50 3.8 s per call. 1,238 rows (96.8%) got an accepted line, 1,110 of them on the first try:

| Case | Rows | Accepted |
|---|---|---|
| not a boundary (4/5/6/7) | 731 | 97.0% |
| non-striker out | 196 | 98.5% |
| non-striker out after runs | 92 | 100% |
| striker out after runs | 260 | 93.8% |

Reading the accepted striker run-outs found two more lines that dismiss the non-striker ("the non-striker is unfortunately caught out", "is caught in the run out"). The wrong-player rule now also matches subject + verb with adverbs or "caught"; only those two lines changed verdict. **SFT v2:** 11,856 train rows (v1: 10,728), with 709 non-boundary balls, 579 run-outs and 285 non-striker dismissals. Val/test are identical to v1 apart from the `prompt_version` label. Pushed to a private `-v2` Hugging Face dataset.

## Hard slice before retraining (`reports/hard/hard_report.md`)

Same CPU, same Q4 GGUFs as iteration 1, with the v1.1 prompt (which includes the `Out:` line):

| System | Fact errors (95% CI) | non-striker out (118) | not a boundary (35) | striker out after runs (41) |
|---|---|---|---|---|
| Base Qwen3-4B | 4.6% (2.5–8.6) | 2.5% | 17.1% | 0.0% |
| Fine-tuned v1 | 4.1% (2.1–7.9) | 0.8% | 20.0% | 0.0% |
| Teacher Gemma 4 E4B (v1.1 guide) | 4.1% (2.1–7.9) | 0.8% | 5.7% | 12.2% |

- **The `Out:` line does most of the work for who is out.** The models that failed the 2019 clip under contract v1 name the right player on 97.5% (base) and 99.2% (v1) of non-striker run-outs once the prompt says who was out. The clip failure was mainly missing information, not missing training.
- **What is left for v2 is overthrows.** v1 writes "finds the gap for four runs" on a ball that was all run, which reads as a boundary (7 of 35). The teacher's weak spot is the opposite case: it says the non-striker is out when the striker was (5 of 41).

**The 2019 clip, v1 model, v1.1 events** (`examples/cwc2019_final_over_v11.json`, through the production API with the guardrail on):

| Ball | Contract v1 (iteration 1) | Contract v1.1, same v1 model |
|---|---|---|
| 49.4, 2 run + 4 overthrows | "loft it over the boundary for a massive six" (wrong) | model: "find the gap for six runs" (reads as a boundary, rejected twice); guardrail template: "with the overthrows that's six runs" |
| 49.5, Rashid run out after 1 | "Stokes is run out going for two" (wrong) | "Rashid is run out after a single completed run" |
| 49.6, Wood run out after 1 | "Stokes is run out trying to push to long-on" (wrong) | "Wood is run out after a single completed run" |

That's 3/6 correct before, 5/6 model lines after, and 6/6 after the guardrail. The first attempt at this run went to an `api` image built before contract v1.1. It accepted the new fields, ignored them, and the model again said "Stokes is run out". Rebuild the image (`docker compose up --build`) after a contract change.

**Checker calibration (done before v2 exists, from reading all 105 base/v1/teacher non-boundary lines).** The first version rejected correct lines from base and v1: "for four, no boundary, runs safely scored", "a single, then another, then a third, and finally a fourth run", and "squeezes out five runs" (a 5 cannot be a boundary). Before calibration the slice read 18.0% / 12.4% / 4.6%. Now:
- **Fact check:** a non-boundary 4 or 6 must say how the runs came or say it was not a boundary; a 5 or 7 needs only the count.
- **Teacher gate** (`missing_explicit_outcome`, training targets only): still requires how the runs came for every non-boundary ball.

Iteration-1 verdicts are unchanged. The calibration lowers base and v1 error rates, so it makes v2's comparison harder, not easier. The rebuilt v2 SFT set differed in one row (a recovered line picked over another valid one) and was re-pushed before training.

## Results after retraining

**Training** (Kaggle T4, `reports/train_metrics_v2.json`): 11,856 rows, 742 steps in 2 h 29 min, peak 3.75 GB. Validation loss 0.728 -> 0.519 (v1: 0.517). The validation rows are the unchanged v1 rows, so loss can't show the new cases. Curve: `reports/loss_curve_v2.svg`.

**Hard slice** (194 deliveries from test matches only, `reports/hard/hard_report.md`; every system gets the v1.1 prompt):

| System | Fact errors (95% CI) | non-striker out (118) | not a boundary (35) | striker out after runs (41) |
|---|---|---|---|---|
| Base Qwen3-4B | 4.6% (2.5-8.6) | 2.5% | 17.1% | 0.0% |
| Fine-tuned v1 | 4.1% (2.1-7.9) | 0.8% | 20.0% | 0.0% |
| **Fine-tuned v2** | **0.5% (0.1-2.9)** | 0.8% | **0.0%** | 0.0% |
| Teacher Gemma 4 E4B | 4.1% (2.1-7.9) | 0.8% | 5.7% | 12.2% |

v2's one flagged line is a shared-surname case. The striker is Anamul Haque and the non-striker Mominul Haque. The line opens "Haque is run out!" (read as the striker) and then names Mominul as the one out. Overthrows were the gap the hard-slice baseline pointed to, and v2 closes it: 0 of 35 non-boundary balls wrong, against 7 for v1.

**The original 600 test events** (v2 must not regress; checker as of 2026-12-05, see "Checker update after iteration 2" below):

| System | Fact errors | Before the checker update | p50 latency |
|---|---|---|---|
| Fine-tuned v1, Q4_K_M CPU | 0.5% (3/600) | 1/600 | 2.17 s |
| **Fine-tuned v2, Q4_K_M CPU** | **0.3% (2/600)** | 0/600 | 2.20 s |
| Fine-tuned v1, fp16 vLLM T4 | 0.3% (2/600) | 0/600 | 1.31 s |
| Fine-tuned v2, fp16 vLLM T4 | 0.8% (5/600) | 7/600 | 1.01 s |

- **The T4 errors:**
  - **New in v2:** 3 of v2's 5 are real and new. On 2-run bouncers it writes "manages to find a way to the boundary, taking two runs", where v1 wrote "to the other end". The phrase appears 8 times in both training sets, always on fours.
  - **Shared with every fine-tuned model:** the other 2 are the "bowls a wide outside off" balls described below.
- **CPU vs T4:** the CPU Q4 model and the T4 fp16 model are different weights on different engines, so the same events get slightly different lines.
- **T4 speed:** the 1.01 s vs 1.31 s comes from runs in different Kaggle sessions (same vLLM 0.34.0, same output length), so I don't attribute it to the model.
- **A style quirk, not a fact error:** v2 writes "getting a quick run to the non-striker" on 9 singles, where v1 did once.

**The 2019 clip, v2 model, v1.1 events** (production API, guardrail on):

| Ball | Contract v1, v1 model | Contract v1.1, v2 model |
|---|---|---|
| 49.4, 2 run + 4 overthrows | "loft it over the boundary for a massive six" (wrong) | "the batsmen scramble for runs and the overthrows add another six to the total" |
| 49.5, Rashid run out after 1 | "Stokes is run out going for two" (wrong) | "they take one run, but Rashid is run out at the non-striker's end" |
| 49.6, Wood run out after 1 | "Stokes is run out trying to push to long-on" (wrong) | "they take one run, but Wood is then run out at the non-striker's end" |

- **Result:** 6/6 lines pass the fact check (3/6 with contract v1), and none needed the template fallback. Ball 49.1 was regenerated once.
- **Wording:**
  - 49.4's "add another six" is loose: the overthrows were 4, and the ball's total was 6.
  - "At the non-striker's end" is not in the event.

**In production** the API's guardrail runs the same checker, so the three real T4 errors (flagged `boundary:invented_four`) would be regenerated before they reach the screen.

## Checker update after iteration 2 (2026-12-05)

Two rules, both applied to every system and every stored output (`tests/test_factcheck.py`):

- **"a wide outside off" used as a noun** (`runs:reads_as_wide`).
  - **The problem:** "Starc bowls a wide outside off, but Kohli finds the boundary for four" says an extra was bowled. The old rule skipped "a wide outside ..." so that line *descriptions* would pass; now it is flagged unless a noun follows ("delivery", "ball", "one").
  - **Who reported it:** cricket-vision, on a dot ball.
  - **How common it is:** across all stored outputs and training targets, the phrase appears 97 times on balls that weren't wides.
- **Ordinal threes.** "A single, then another, and finally a third" now counts as three runs. It doesn't count if the line goes on to a "fourth", and "third man" never counts.

What changed (600 test events):

| System | Before | After | Why |
|---|---|---|---|
| Base Qwen3-4B, CPU / T4 | 53 / 66 | 53 / 66 | (no change) |
| Base + style guide | 67 | 68 | +1 wide |
| Fine-tuned v1, CPU / T4 | 1 / 0 | 3 / 2 | +2 wide |
| Fine-tuned v2, CPU | 0 | 2 | +2 wide |
| Fine-tuned v2, T4 | 7 | 5 | +2 wide, -4 ordinal threes |
| Teacher | 3 | 6 | +3 wide |

- **The new wide errors:** every fine-tuned model fails the same two balls. Both are fours with `line: "wide outside off"`, and each model writes "bowls a wide outside off, but ... finds the boundary for four".
- **The students learned it from the teacher:**
  - Gemma wrote the phrase in 41 training targets, and the old checker accepted them.
  - With the new rule, 42 accepted teacher lines in each training set would be rejected and 4 rejected ones accepted.
  - A future iteration should regenerate those targets.
- **Hard slice:** unchanged for every system.
- **Iteration-1 headline:** 8.8% -> 0.2% becomes 8.8% -> 0.5%.
- **In production:** the API image is rebuilt with the new rules. On a full, wide-outside-off four, v2 writes "bowls a wide outside off" at temperature 0 and at 0.7, so the guardrail rejects both drafts. The factual template line goes out instead, after 4.3 s rather than about 2.2 s. The lasting fix is regenerating those 42 teacher targets and retraining.

## Fact checker v3

- **Who is out:** on a wicket ball, the line must not say the batter on strike is out when `dismissed` is someone else, and it should name `dismissed` when a name is given.
- **Runs on a wicket ball:** a runs claim must match `runs`.
- **Not a boundary (`boundary: false`):** no "boundary", "over the rope", "into the stands" or "maximum", and the runs number must match.
- **Regression tests:** the three real-clip failures above, plus the 52 data rows, become tests.

## Train and evaluate

- **Training:** same QLoRA recipe, as a fresh run on a Kaggle T4 (iteration 1 took 2 h 48 min), so v1 and v2 differ only in data.
- **Eval systems:** base, v1, v2 and the teacher.
- **Eval sets:** the original 600 test events (v2 must not regress) and the hard-case slice, with Wilson 95% CIs.
- **Real clip:** re-run the 2019 clip, aiming for 6/6 correct lines.
- **Export and benchmark:** notebook 02 as before (GGUF plus vLLM).

## cricket-vision changes (that session owns them)

The vision pipeline can't see who was run out or whether a 6 was overthrows. Those facts come from the operator or a scoring feed:
- **`analyze` CLI:** gains `--dismissed`, `--runs` and `--not-boundary`, next to the existing `--outcome` / `--wicket-type`.
- **HTTP client:** passes the new fields through when they are set.
- **README:** its contract notes link to v1.1.

## Effort

| Step | Runs on | Time |
|---|---|---|
| Contract v1.1, renderer, checker v3, tests | me | 2–3 h |
| Data rebuild + teacher regeneration | this PC (CPU) | about 2 h |
| QLoRA training | Kaggle T4 | about 3 h |
| Merge, GGUF export, vLLM benchmark | Kaggle T4 | about 1.5 h |
| CPU evals, report, README | this PC | about 1.5 h |

About one day of elapsed time, mostly waiting on machines. I start the Kaggle runs from the editor as before.

## Not in this iteration

- **Byes, leg-byes and penalty runs:** still dropped. The same additive pattern (an `extras` field) would cover them later.
- **A stronger teacher:** Anthropic's terms don't allow using Claude outputs as training targets for another model without written permission. A stronger teacher would have to be an open-weight model under a licence that allows this, such as a larger Gemma or Qwen.
