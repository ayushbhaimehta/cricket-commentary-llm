# Cricket Commentary LLM

A pipeline for fine-tuning **Qwen3-4B** to turn a structured cricket ball event into one line of live
ball-by-ball commentary. A self-hosted Gemma 4 teacher generates the training targets. The project includes
held-out evaluation and **laptop-class CPU** serving behind a FastAPI service. It is the commentary engine for the sibling project
[`cricket-vision`](../cricket-vision) (computer vision on match footage → ball events → this API).

```
{"over": "12.3", "score": "98/3", ... "speed_kmh": 146, "length": "full", "shot": "cover drive", "outcome": "4"}
        → "Starc goes full at 146 and Kohli leans into a glorious cover drive, four all the way."
```
_(Illustrative line. Real model outputs are in [`reports/eval_report.md`](reports/eval_report.md).)_

## Results

<!-- RESULTS:START -->
| System | Fact-error rate (runs/boundary/wicket) | p50 / p95 latency | Tokens/s | Cost per 1K requests |
|---|---|---|---|---|
| Base Qwen3-4B (Q4_K_M, CPU) | 8.8% (95% CI 6.8-11.4) | 2824 / 3807 ms | 11.5 | $0.222 |
| Base Qwen3-4B + full style-guide prompt (Q4_K_M, CPU) | 11.3% (95% CI 9.0-14.1) | 2694 / 3568 ms | 11.1 | $0.309 |
| **Fine-tuned Qwen3-4B (Q4_K_M, CPU)** | 0.5% (95% CI 0.2-1.5) | 2172 / 2875 ms | 12.6 | $0.174 |
| **Fine-tuned v2 Qwen3-4B (Q4_K_M, CPU)** | 0.3% (95% CI 0.1-1.2) | 2197 / 2898 ms | 12.3 | $0.170 |
| Base Qwen3-4B (fp16, vLLM, T4) | 11.0% (95% CI 8.7-13.8) | 1542 / 2202 ms | 17.5 | $0.018 |
| Fine-tuned Qwen3-4B (fp16, vLLM, T4) | 0.3% (95% CI 0.1-1.2) | 1310 / 1847 ms | 15.9 | $0.016 |
| Fine-tuned v2 Qwen3-4B (fp16, vLLM, T4) | 0.8% (95% CI 0.4-1.9) | 1008 / 1427 ms | 20.6 | $0.015 |
| Teacher Gemma 4 E4B (Q4_0, CPU, full style-guide prompt) | 1.0% (95% CI 0.5-2.2) | 2658 / 3597 ms | 9.6 | $0.206 |
<!-- RESULTS:END -->

Full breakdown (per outcome, error categories, side-by-side examples, methodology): [`reports/eval_report.md`](reports/eval_report.md).

**What the table says** (600 held-out deliveries; CPU rows on an AMD Ryzen 7 8700G, GPU rows on a Kaggle T4):
- **Accuracy:** fine-tuning cut the fact-error rate from **8.8% to 0.5%** (3 of 600). Base and fine-tuned use the same quantisation, server and CPU. The teacher scores 1.0%, so the student matches it while using a ~60-token prompt instead of the teacher's ~730.
- **Not a prompting effect:** giving the base model the teacher's full style guide made it worse (11.3%).
- **Checker updated after iteration 2:** a new rule flags "bowls a wide outside off" on a ball that wasn't a wide, because "a wide" reads as the extra. It added 2 errors to every fine-tuned model and 3 to the teacher, on the same balls.
  - **Where the phrase came from:** the teacher wrote it in 41 training targets and the old checker accepted them, so the students learned it from the teacher.
  - **Before the rule:** v1 scored 0.2% and the teacher 0.5%.
  - **Second change:** ordinal counts such as "a single, then another, and finally a third" now count as three runs.
  - **Details:** [`docs/ITERATION2.md`](docs/ITERATION2.md).
- **Faster too:** fine-tuned lines are shorter (21.4 vs 25.3 output tokens on average), so CPU latency drops from 2.82 s to **2.17 s** at the median.
- **GPU:** with vLLM on a T4 it takes **1.31 s** per line one at a time and serves **9.3 lines/s** with 16 concurrent requests. That's about $0.016 per 1,000 lines on an on-demand g4dn.xlarge.
- **Not measured:** style quality. The LLM judge was not run in this iteration.

**Iteration 2** (contract v1.1, retrained on 11,856 rows; [`docs/ITERATION2.md`](docs/ITERATION2.md)):
- **The cases v1.1 was built for:** on 194 held-out deliveries from test matches (non-striker run-outs, run-outs after completed runs, runs that weren't boundaries), v2 makes **0.5%** fact errors (1 of 194). v1 makes 4.1%, base 4.6% and the teacher 4.1%, all given the same v1.1 prompt. On the 35 non-boundary balls v2 makes none; v1 got 7 wrong. Report: [`reports/hard/hard_report.md`](reports/hard/hard_report.md).
- **No regression on CPU:** the v2 GGUF makes 2 fact errors on the same 600 deliveries (v1: 3), at the same speed (2.20 s p50). Both are the "bowls a wide outside off" line above, on the same two balls as v1.
- **A small one on T4:** the fp16 v2 model scores 0.8% (5 of 600; v1 2 of 600).
  - **New in v2:** three are real errors. On 2-run bouncers it says the batter "manages to find a way to the boundary, taking two runs".
  - **Shared with v1:** the other two are the "wide outside off" balls.
  - **Ordinal threes:** under the old checker v2 scored 7 of 600. The extra four were correct 3-run lines ("a single, then another, and finally a third") that the ordinal rule now accepts.
- **T4 latency:** v2 measured 1.01 s p50 against v1's 1.31 s, with the same output length, model size and vLLM version. The runs were in different Kaggle sessions, so I don't count this as a model improvement.

### Real match clip

I took broadcast highlights of the last over of England's innings in the 2019 World Cup final and turned each ball into an event:
- **From the scoreboard:** score, over and players.
- **From watching the clip:** outcome and shot.
- **Left empty:** speed and line.

Each event went through the production API (`scripts/caption_clip.py`, events in [`examples/cwc2019_final_over.json`](examples/cwc2019_final_over.json); the footage stays local).

| Ball | What happened | Fine-tuned model (CPU) | Latency |
|---|---|---|---|
| 49.1 | dot | "Stokes goes for a lofted drive down the ground, but Boult keeps the ball in and it's a dot ball." | 4.7 s* |
| 49.2 | dot | "Stokes swings hard at Boult's full delivery, but it's just a dot ball, no run scored." | 2.4 s |
| 49.3 | six | "Stokes swings hard at Boult's full delivery and launches it over the boundary for a massive six!" | 2.2 s |
| 49.4 | 2 runs + 4 overthrows | ❌ "…manages to loft it over the boundary for a massive six." | 2.5 s |
| 49.5 | Rashid (non-striker) run out | ❌ "Boult delivers full, and Stokes is run out going for two." | 1.9 s |
| 49.6 | Wood (non-striker) run out | ❌ "Boult delivers full, and Stokes is run out trying to push to long-on for two." | 2.2 s |

\*The first draft failed the API's fact check and was regenerated once.

The three errors share one cause: the v1 event can't say who was dismissed, or that a 6 came from overthrows. The training data inherits the flaw: **52 of 160 run-out training lines name the striker when the non-striker was out**.

**Iteration 2 fixes all three.** Contract v1.1 adds `dismissed`, `runs` and `boundary`, and the v2 model is trained on them. Same clip, events in [`examples/cwc2019_final_over_v11.json`](examples/cwc2019_final_over_v11.json):

| Ball | v1 model, v1 event | v2 model, v1.1 event | Latency |
|---|---|---|---|
| 49.4 | ❌ "…loft it over the boundary for a massive six." | "Stokes slog to deep midwicket, the batsmen scramble for runs and the overthrows add another six to the total." | 3.1 s |
| 49.5 | ❌ "…Stokes is run out going for two." | "Stokes drives to long-off, they take one run, but Rashid is run out at the non-striker's end." | 3.0 s |
| 49.6 | ❌ "…Stokes is run out trying to push to long-on for two." | "Stokes pushes to long-on, they take one run, but Wood is then run out at the non-striker's end." | 3.0 s |

- **Result:** all six v2 lines pass the fact check: five on the first draft, and ball 49.1 after one regeneration (8.4 s).
- **The new fields alone:** sending the v1.1 events to the *v1* model already fixes both run-outs. The overthrows need v2: v1 wrote "find the gap for six runs", which reads as a boundary.
- **Wording I'd still tighten:**
  - 49.4 says the overthrows "add another six"; the six was 2 run plus 4 overthrows.
  - "At the non-striker's end" is the model's own detail. The event doesn't say which end.

**Second clip: a full chase finish.** Sri Lanka's last two overs in the 2nd T20I against Australia (Geelong, 2017): 36 needed from 12 balls, won off the last ball. Events in [`examples/aus_sl_2017_t20i_last_two_overs.json`](examples/aus_sl_2017_t20i_last_two_overs.json).
- **How the events were filled:**
  - Outcomes, players and score come from Cricsheet and agree with the on-screen scoreboard on all 12 balls.
  - Speeds come from the broadcast's speed graphic.
  - No ball from this match is in any training or test set.
- **Result:** with the v2 model through the API, all 12 lines pass the fact check on the first draft, at 2.2–3.0 s per line (5.9 s for the first call).
- **What is still wrong:**
  - **Invented length:** two lines call the ball "full" when no length was given.
  - **Repeated lines:** 18.3 and 18.4 get the identical line, because each ball is written with no memory of the last.
  - **A wrong detail:** 19.5 says Malinga's single "finishes the over", with a ball still to come.
  - **No sense of the chase:** the contract has no field for the target or balls left, so the winning four reads like any other four: "Gunaratne finds the boundary with a crisp shot for four."

## Commentary Studio: upload a clip or go live

A local web app at **http://localhost:8090** (`docker compose up -d`, service `studio`) with two ways to use the model:
- **Upload a clip:** the clip is read 4 frames a second. Each ball becomes an event, and each line comes back as a caption on the video. You can download the captions as WebVTT or SRT, or export an MP4 with the captions burnt in and the audio kept.
- **Live:** share a screen, window or tab that is showing a match, or play a file as if it were live. Frames stream to the server over a WebSocket, and each ball is commentated as soon as the scoreboard settles. The lines appear in a feed, a caption, an optional spoken voice and a pop-out window that floats over the match. There are also buttons (and keys `0 1 2 3 4 6 w d n`) to call a ball yourself, with no scoreboard needed.

**Two writers.** The page's default is the *match writer*: no language model, one line per ball from the score, the earlier balls and, for uploads, what the video and sound models saw (length, shot, side). The fine-tuned model is one menu choice away. How to start it, what it may say and how it was measured: [`docs/MATCH_WRITER.md`](docs/MATCH_WRITER.md).

**How it finds a ball** (`src/commentary/studio/`):
- **Reading the scoreboard:** Tesseract OCR reads boxes marked on the TV scoreboard (score, overs, and optionally batters and bowler). There are presets for two broadcast layouts, or you can draw the boxes. The score box covers the digits only and is read with a digits-only pass.
- **Turning changes into a ball** (`tracker.py`): a change in score and over count becomes the ball event of the contract. One more legal ball gives a dot or 1–7 runs; one more wicket gives a wicket. More runs without a new ball means a wide or no-ball, which is a guess and is tagged as one.
- **Real broadcast behaviour it handles:** a speed graphic that covers the over count, a score that counts up 139, 141, 144, and a graphic misread as overs "4.0". It also handles overthrows and third-umpire run-outs that reach the board about 30 s later. These are sent as corrections to the same ball: 2 then 6 with `boundary: false`, or 1 then a wicket with `runs: 1`.
- **Context for each line:** the score before the ball, the striker and the bowler come from the board as it stood before the change. The speed comes from the broadcast's speed graphic.
- **Fewer repeated lines:** the model decodes greedily, so three similar sixes used to get the identical line. When a ball looks like a recent one, the Studio asks for it at temperature 0.9. A line still too close to a recent line is asked for once more. The API's fact check runs on every line as before.

**Measured on the two real clips** (`python -m commentary.studio.evaluate`, against the hand-checked events in `examples/`; results in [`reports/studio/`](reports/studio/)):

| Clip (layout) | Balls found | Outcome right | Score before | Bowler / striker | Speed | Event after outcome clear (median / max) |
|---|---|---|---|---|---|---|
| AUS v SL 2017 (Channel 9) | 12/12 | 12/12 | 12/12 | 12/12 / 11/12 | 12/12 | 4.1 / 6.6 s |
| World Cup final 2019 (ICC) | 6/6 | 5/6 final, 3/6 first line | 6/6 | not on this layout | not shown | 2.2 / 5.8 s |

- **The one wrong 2019 ball:** the last run-out (49.6) never reaches the scoreboard before the clip ends, so it stays "1". On 49.4 and 49.5 the board itself shows 1 run first; the overthrows and the run-out arrive later as corrections.
- **The empty striker** (AUS 19.2) is deliberate. After a wicket the old name is dropped until the board shows the new batter, because no name is better than the wrong name.
- **Where the delay comes from:** most of it is the broadcaster's. Channel 9 shows the speed in place of the over count for about 4 s after each ball.
- **Fewer frames a second:** at 2 and 1 readings a second, no outcome is wrong. The clip's last ball is missed, because the clip ends half a second after the board ticks over.
- **OCR cost:** 68 ms per frame at the median (108 ms p95). The four boxes are read in parallel, and boxes that haven't changed are skipped.

**Live, end to end** (the 2017 clip played in real time in the browser, 4 frames a second over the WebSocket, model and Studio on the same CPU):
- **Result:** 12/12 balls with the right outcome, no corrections, and no repeated lines.
- **Timing:** from the scoreboard changing to the line on screen took a median of **8.2 s** (5.4–12.7 s).
  - **Waiting for the board to settle:** 3.7 s median.
  - **The model:** 5.1 s median. That's slower than its 2.2 s benchmark, because the browser's video decoding and the OCR share the CPU.
- **Calling a ball with the buttons:** 2.2–2.6 s.
- **Upload mode:** the 117 s clip took 85 s to process, and the export took about 15 s.

**Limits:**
- **Scoreboards:** it needs one on screen. Only these two layouts are measured; others need their boxes drawn.
- **Protected streams:** streaming apps with DRM capture as black frames, so use the buttons there.
- **Wides and no-balls:** the board can't tell them apart.
- **Names:** they only appear if the layout shows them. The 2019 lines say "the batter".
- **Invented details:** lines can still add details the event doesn't have, e.g. "caught" when no wicket type was sent, or "searing" for 116 km/h.

### Vision: how the ball was played (optional)

The scoreboard says what happened but not how. An optional vision model looks at each delivery and fills the contract's `shot` and, on a wicket, `wicket_type`. The scoreboard still decides the outcome. With the vision server off, nothing changes.

**Finding the delivery through zoom and camera cuts** (`views.py`, no model):
- **The view:** every ball is bowled on the bowler's-end camera, where the pitch is a pale strip up the middle of the grass. The pitch is found relative to the frame's own grass colour, so the same rule works under lights (2017) and in daylight (2019).
- **The delivery:** a run of those frames is a delivery. It carries on while the camera zooms in on the batter and ends at a cut. The deepest zoom marks the shot.
- **Pairing:** each ball the scoreboard calls is paired with the latest delivery before it. Each delivery is used once.
- **Measured:** 18/18 deliveries on the two clips, none false, at 4.5 ms a frame. The shot frames are ready a median 1.1 s (2017) and 1.8 s (2019) before the scoreboard changes.
- **A sunlit pitch:** at Trent Bridge in 2022 the pitch is almost as saturated as the dry grass (84 against 91), so the first rule, "paler than the grass", rarely found the bowler's-end camera: only 114 of the T20's 240 balls were timed on it. A pitch may now instead be much brighter than the grass (+35) and no more than slightly more saturated. Rebuilt with that, 205 of the T20's 240 balls were timed and 484 of the Lord's ODI's 517 (was 439). The two clips were unchanged at 12/12 and 6/6, with the same shot times.
- **Where a sunlit delivery ends** (finder v3): the fielding cameras' grass passes for pitch on a sunlit ground too, so a delivery ran on into the fielders' pictures, and its shot often landed there. Of 19 T20 balls whose shot I timed by eye, v2 had 5 within half a second.
  - **The end:** a delivery now ends at the first camera change after the wide view has gone, or 2.5 s after its last wide frame if the camera keeps following the ball. For 8 s after that, the cameras following the ball start no delivery of their own (Lord's high camera even looks like the wide view).
  - **Two exceptions:** a cut to a much plainer strip is a side camera handing over to the bowler's end, so the delivery is still to come. And when the zoom takes the pitch out of the picture, the same camera pulling back to follow the ball is not the next delivery.
  - **The shot:** the deepest zoom within 1.5 s of the wide view. A pan over sunlit outfield can read as a deeper zoom than the batter.
  - **Measured** ([`scripts/finder_variants.py`](scripts/finder_variants.py) takes the rules away one at a time): 16 of those 19 T20 balls within half a second (18 within 1 s), all 10 ODI balls checked by eye (4 before), and the clips unchanged. 208 of 240 T20 balls and 490 of 517 ODI balls are now timed from the camera.
  - **Random balls, checked by eye:** the shot frame shows the shot on 11 of 12 T20 balls, but on only 5 of 8 ODI balls. Twice on the ODI a run on Lord's high camera was paired instead of the delivery, and a leave is timed 0.5 s late. The deepest zoom can't tell that camera from the bowler's end: its runs reach 0.13–0.18, and the 2019 clip's real deliveries 0.18.
  - **Two fewer kept lines** on the T20 (23 → 21): two shots moved 2 s earlier, to the real shot, so their windows (to 8 s after the shot) now end before the commentator names the runs.

**What the model is sent** (`vision.py`):
- **Frames:** three around the shot (the middle 60% of the picture) and two that follow the ball. On a wicket it also gets two from just before the board changed, where the catch or run-out is. All are 512 px JPEGs.
- **Questions, not names:** the model answers simple questions, each held to a JSON schema with a fixed list of answers and "unclear" allowed. Which hand the batter bats with, the length, the stroke family (drive, cut, pull or hook, sweep, flick or glance, block, slog, scoop, no shot), whether it was hit, edged, missed or left, whether it went in the air, and where the ball went.
- **Then words the commentary model knows:** the answers are mapped to the 39 shot names in its training data ("cover drive", "nudge to leg", "missed flick", "top-edged hook"…) and the contract's length. An answer the scoreboard rules out gives no shot: "missed" on a four, for example. A six is always named as in the air.
- **The same requests are benchmarked:** `commentary.eval.shot_bench` sends exactly what the Studio sends (below).
- **Live, before the board changes:** a delivery's frames go to the model as soon as the camera has followed the ball, without the outcome. The board changes 5–6 s after the shot on the 2022 broadcasts, so by then only the line is left to write. A wicket is asked again with the outcome and the frames from just before the board changed, to find how the batter was out.

**Live:**
- **One request at a time:** if the vision server is still busy with the last ball, the next ball goes without vision instead of queueing behind it. Before this, one slow answer made every later ball time out.
- **Time limit:** a line waits at most `VISION_BUDGET_S` for vision (8 s by default, 1.5 s with `docker-compose.gpu.yml`), then goes without it. The model isn't asked again: the answer it is already working on is shown when it comes, tagged "seen late".
- **Hidden windows:** browsers slow a page that isn't being drawn, which is normal here, since the match is in front and the Studio behind it. Its timers drop to one tick a second, and its JPEG encoding takes about 1 s a frame. Both now run in Web Workers (12–18 ms a frame).
  - **Before:** 0.8 frames a second in a hidden window, and two deliveries merged into one.
  - **After:** 4.0 frames a second, and 12/12 balls each matched to their own delivery.

**How accurate, on CPU** (`python -m commentary.studio.vision_eval`; hand labels in [`examples/vision_labels.json`](examples/vision_labels.json); results in [`reports/vision/`](reports/vision/)):

| Model (llama.cpp, 4-bit) | Clip | Median s per ball | Hit, missed or left alone | In the air | How out |
|---|---|---|---|---|---|
| Qwen3-VL 2B | 2017 | 8.7 | 10/11 | 4/5 | 0/1 |
| Qwen3-VL 8B | 2017 | 27.1 | 9/11 | 4/5 | 0/1 |
| Gemma 4 E4B | 2017 | 13.2 | 9/11 | 4/5 | 0/1 |
| Gemma 4 E4B | 2019 | 13.3 | 6/6 | 1/2 | 1/2 |

- **Not good enough to trust.** The shot names from these small models are often wrong. In the live run the 2B said "sweep" on almost every ball. Every model called the 2017 catch "bowled", and that became the line "clean bowled". A wrong shot or dismissal makes a confidently wrong line, which is worse than none.
- **So the default is to show, not use:** by default the answers appear next to each line ("seen, not used") and are not given to the commentary model. `VISION_FIELDS=shot,wicket_type` (or one of the two) turns a field on, for a model that has measured well on it.
- **And slow on CPU:** the frames are about 850 prompt tokens, which is about 7 s for the 2B before it writes a word.
- (The 2B and 8B rows were measured before the frames from just before a wicket were added.)

**Bigger models on a GPU** (the Studio's exact requests for the same 18 balls, replayed by [`notebooks/kaggle/03_vision_shot_eval.ipynb`](notebooks/kaggle/03_vision_shot_eval.ipynb) on Kaggle's 2× T4 with the same llama.cpp build, b12808, and scored by `scripts/score_vision_gpu.py`; results in [`reports/vision/gpu_t4.json`](reports/vision/gpu_t4.json)):

| Model (4-bit) | Median s per ball | Hit, missed or left alone | In the air | How out | GPU memory (2 cards) |
|---|---|---|---|---|---|
| Gemma 4 E4B | 1.9 | 15/17 | 5/7 | 1/3 | 2.4 + 3.6 GB |
| Qwen3-VL 8B | 2.6 | 13/17 | 5/7 | 1/3 | 4.0 + 3.2 GB |
| Gemma 4 26B-A4B (MoE) | 2.7 | 16/17 | 6/7 | 1/3 | 8.5 + 7.5 GB |
| **Qwen3-VL 30B-A3B (MoE)** | **2.5** | **16/17** | **6/7** | **2/3** | 10.5 + 9.2 GB |
| Gemma 4 31B | 8.6 | 16/17 | 6/7 | 1/3 | 10.4 + 10.3 GB |
| Qwen3-VL 32B | 9.3 | 16/17 | 6/7 | 1/3 | 11.7 + 10.6 GB |

- **Same answers as on CPU:** Gemma 4 E4B gives exactly its CPU scores on both clips, so the GPU rows can be compared with the CPU table.
- **A GPU removes the wait:** 13 s a ball on CPU becomes 2–3 s, well inside the 8 s budget. The dense 31B and 32B (8.6 and 9.3 s) do not fit it.
- **The mixture-of-experts models are as accurate as the dense ones at a third of the time:** only 3–4B of their weights work on each token.
- **Qwen3-VL 30B-A3B is the pick:** it is first or tied on every column and the only model that named both kinds of dismissal (the 2017 catch, the 2019 run-out). Every bigger model now calls the 2017 catch "caught", not "bowled". It needs about 20 GB of GPU memory: one 24 GB card or two 16 GB ones.
- **Still shown, not used:** 18 balls, with only 3 wickets, is too few to trust a dismissal in a line, and shot names have no hand labels yet. `VISION_FIELDS` stays empty by default.
- **Live needs a GPU you can serve from.** Kaggle and Colab are fine for this batch test, but neither may host a server that a live Studio calls, so live use with this model needs a rented GPU.

### Line and length from cricket-vision (optional, shown only)

The sibling project [`cricket-vision`](../cricket-vision) fits the ball's flight on the same bowler's-end camera while it pans and zooms. For each delivery the finder spots, the Studio asks it for the line and length (`linelength.py`). The answer is shown as a tag next to the line ("outside off · full", or "no line/length" with the reason on hover). It is never given to the commentary model. Turn it on with `docker-compose.linelength.yml` ([RUNBOOK §8](docs/RUNBOOK.md)); it needs one calibration per camera end, about 8 clicks each.

**Upload** (the 2017 clip): the windows are read from the file. All 12 answers match cricket-vision's own evaluation of that clip: line and length on 4 balls, and `null` with a reason on 8. The answers are worked out beside the lines, at 3.0–13.3 s a ball, and the whole job took 119.5 s instead of 85 s.

**Live** (the same clip played as live in the browser):
- **Every frame:** cricket-vision needs about 25 frames a second, so the page sends that while this is on (2,918 frames in the 117 s clip). The server keeps the last 15 s and puts a delivery's frames on an even clock before the analysis.
- **The finder gets a steady clock too:** at first it saw only the frames the OCR got to, about 2 a second when the OCR was busy. That put the first ball's shot at 4.5 s instead of 1.4 s. Now it gets one frame every 0.24 s, like upload mode, and all 12 deliveries land within 0.3 s of their upload windows.
- **One analysis at a time:** a delivery that comes while one is running keeps its frames and goes next. If a newer one arrives first, the older waiting one is dropped. In this highlights clip a ball comes about every 8 s and an analysis takes 3–13 s next to the model and the OCR, so 1 of 12 was dropped. In a full match, with 30–40 s between balls, none would be.
- **The scoreboard gets the clock frames too:** the last ball of an innings shows 20.0 for under half a second (0.44 s on this clip) before the bar goes, and the tracker needs two readings that agree. With line and length and the model sharing the CPU, the gap between two scoreboard readings reached 1.67 s, so 19.6 was never called in two of the three live runs before this. The third caught it because the CPU happened to be quiet at that moment. Now, when a reading differs from a whole board read before it, the clock frames between the two are read as well: oldest first, at most 8, stopping at the board as it now stands.
  - **Replayed through the live code** (real OCR, the clip's frames as JPEG, the OCR slowed 4–12×): 19.6 was called in all 5 runs and lost in all 5 without this. Balls with the right outcome: 56 of 60, against 53 of 60.
  - **Live after the change:** 12/12 balls and 12 lines. 25 of 810 readings also read the frames between (52 frames in all). Those took a median 0.8 s instead of 10 ms, and the longest gap between readings was 2.3 s.
- **The page's frame rate:** the page asks the server whether line and length is on. With the commentary API down that answer takes seconds, and a feed started first ran at 4 frames a second, so every ball was skipped. The page now changes the rate when the answer comes.
- **Result:** 11 of 12 deliveries measured in each of two runs, compared with cricket-vision on the original file. There's no ground truth for line and length on this clip, so a live answer that differs from the file can't be called right or wrong.
  - **First run:** 8 of the 11 agree. Two balls answered on the file came out `null` live, and one `null` on the file came out "outside off, good".
  - **Second run:** 9 of the 11 agree. 18.4 came out `null`, and 19.3 came out "yorker, wide outside off" where the file says "full, down leg", the other side of the batter.

**Speed is never shown.** It falls apart when the frames are re-encoded. Saved as JPEG at quality 95, two of the four balls with a speed came out 10 and 45 km/h off the broadcast speed gun, and the live page sends JPEG frames. Line and length rest on where the ball pitched, and they held up better. The speed in each line still comes from the broadcast's speed graphic.

**Limits:**
- **A calibration for each camera end:** one per venue or match.
- **Right-handed batter by default:** set `BATTER_HAND`.
- **A very busy CPU:** replayed with the OCR 10–12× slower than on an idle machine, 1 or 2 of the 12 outcomes come out wrong, with or without the frames between. A six that the board counts up a run at a time gets read partway through. Upload mode is not affected.

## A dataset from broadcast commentary

For footage whose rights you hold, `commentary.data.broadcast` turns a broadcast into per-ball training lines in the human commentators' words. It takes the video and the commentary audio, which can be separate files ([RUNBOOK §9](docs/RUNBOOK.md)).
1. **Words with times:** faster-whisper large-v3-turbo, run locally on CPU. It is told the names to expect: the teams, the ground and the players.
2. **Each ball:** the Studio's scoreboard OCR and tracker find each ball, and the delivery finder times the shot where the camera shows it.
3. **What happened:** the match's Cricsheet record gives the outcome, batter, bowler and wicket type. Each board change is matched to the record on the score before and after.
4. **The call:** the words from 1 s before the shot to 8 s after are kept only if they contradict nothing and say the outcome in words. That is the same bar the teacher's lines meet.

**First match** (ENG v IND, 3rd T20I, 2022, 3 h 26 min):
- **Time:** transcription took 28 min (0.138× real time, 21,094 words). The scoreboard scan took 37 min (0.181×; 52,988 readings from 370,914 frames).
- **OCR:** this broadcaster's bar needed two rules.
  - An over count whose point was lost ("81/20") is read from the ball count before it.
  - In the chase, "Need 74 from 33 balls" is counted back from the 120 balls.
- **Balls:** 240 found, and 226 of them matched the record's 255 deliveries (116 of 127 in the first innings, 110 of 128 in the second).
  - The record fixed 12 outcomes the board got wrong.
  - 12 board changes were one ball reaching the board in two steps, and were merged into it.
- **Sync:** the files' start times line up at 0 s, but neither automatic check was sure. The speech check chased replay talk 20–27 s after the shot; the loudness check's best and second-best offsets were 0.19 dB apart. Reading 14 boundary and wicket calls against the video confirmed 0 s.
- **Names:** without the names, Whisper wrote "Syria Kumar", "Ravi Beshnoi" and "Harshaw Patel". With them, ball calls with a correctly spelled player name went from 42 to 74 of 240. No window read the name list back as speech, and the same 19 balls were kept. Some errors remain ("Firat Kohli").
- **Kept:** 19 lines. Reading them, 17 call the ball. Two got past the checker: "43 for one" is the score, not a single, and one line says "Roy got out cheaply" on a two.
- **After the finder's fixes** (above): 208 balls are timed on the camera instead of 114, and 21 lines are kept (153 left out, below).
- **Left out:** 149 lines that contradict nothing but leave the outcome unsaid are written to `sft_style.jsonl`. Most of them are chatter that falls in the window, not the ball. Only 16 of the 65 calls on boundaries and wickets say so in words, so one match gives about 20 lines and a dataset needs many matches.
- **Split:** the match id puts it in the Cricsheet test split, but none of its deliveries are among the 600 test events.

## Architecture

```mermaid
flowchart LR
  subgraph data["1 · Data (local CPU)"]
    CS[(Cricsheet JSON<br/>ODC-BY)] --> P[parse + map outcomes<br/>cricsheet.py]
    P --> S[synthesize speed / line /<br/>length / shot · synth.py]
    BW[pace/spin from usage<br/>bowlers.py] --> S
    S --> EV[(12k events<br/>split by match)]
  end
  subgraph distill["2 · Distillation (local CPU)"]
    EV --> T[Gemma 4 E4B<br/>llama.cpp]
    T --> FC{rule-based<br/>fact check}
    FC -- pass --> SFT[(SFT pairs<br/>prompt / completion)]
    FC -- fail --> T
  end
  subgraph gpu["3 · Training + export (Kaggle / Colab T4)"]
    SFT --> HUBD[(HF Hub dataset<br/>private)]
    HUBD --> Q[QLoRA SFT<br/>TRL + PEFT, 4-bit NF4]
    Q -- checkpoint every 50 steps --> HUBA[(HF Hub adapter)]
    HUBA --> M[merge LoRA → fp16]
    M --> V[vLLM benchmark<br/>T4 fp16]
    M --> G[GGUF Q4_K_M<br/>llama.cpp]
  end
  subgraph serve["4 · Serving (local CPU, Docker)"]
    G --> LS[llama-server<br/>OpenAI-compatible :8081]
    LS --> API[FastAPI :8000<br/>POST /v1/commentary<br/>fact-check guardrail]
  end
  VISION[cricket-vision app] -- event JSON --> API
  API -- "{text, latency_ms, model}" --> VISION
  STUDIO[Studio :8090<br/>scoreboard OCR → ball events<br/>upload · live screen] -- event JSON --> API
```

## API contract

Shared with `cricket-vision`; keep it stable and log any change in the changelog below.

`POST /v1/commentary`

```json
{
  "match_context": {"batting_team": "India", "bowling_team": "Australia", "over": "12.3", "score": "98/3",
                    "batter": "V Kohli", "bowler": "MA Starc"},
  "delivery": {"speed_kmh": 146.2, "line": "outside off", "length": "full", "shot": "cover drive",
               "outcome": "4", "wicket_type": null}
}
```

| Field | Type / allowed values |
|---|---|
| `match_context.over` | `"<overs>.<ball>"`, e.g. `"12.3"` (ball before this delivery is counted) |
| `match_context.score` | `"<runs>/<wickets>"` **before** this delivery |
| `batter`, `bowler` | string or `null` |
| `delivery.speed_kmh` | number or `null` |
| `delivery.line` | `wide outside off` \| `outside off` \| `off stump` \| `middle` \| `leg stump` \| `down leg` \| `null` |
| `delivery.length` | `yorker` \| `full` \| `good` \| `short` \| `bouncer` \| `null` |
| `delivery.shot` | free text or `null` |
| `delivery.outcome` | `dot` \| `1` \| `2` \| `3` \| `4` \| `5` \| `6` \| `7` \| `wicket` \| `wide` \| `no-ball` (`5`, `7`: v1.1) |
| `delivery.wicket_type` | string or `null` (e.g. `bowled`, `caught`, `lbw`, `run out`, `stumped`) |
| `delivery.dismissed` (v1.1) | player who is out, or `"non-striker"` if the name is unknown; omitted or `null` = the batter on strike |
| `delivery.runs` (v1.1) | integer 0-7 or `null`: runs completed on this ball, e.g. `1` before a run-out |
| `delivery.boundary` (v1.1) | `false` = a `4` or `6` that was run or came from overthrows; omitted or `null` = a normal boundary |

Response `200`: `{"text": str, "latency_ms": int, "model": str}`. `model` is `template-fallback` when the
guardrail replaced the model's line. Invalid events → `422` with field errors. Unknown extra fields are ignored.

Extra information is sent in headers only, so the body stays exactly as agreed:
- `X-Guardrail: pass | retry | fallback | backend_error | off`, `X-Backend`.
- `X-Request-Id`: yours if it is 1 to 64 letters, digits, dots, dashes or underscores, otherwise a new one. It is passed on to the model server.
- `X-LLM-Prompt-Tokens`, `X-LLM-Completion-Tokens`, `X-LLM-Total-Tokens` (first try and retry together), `X-LLM-Model`, `X-LLM-Route`. The API gateway counts from these and removes them ([`gateway/`](gateway/README.md)).

After a failover to another model, `model` names the one that really wrote the line. Line breaks, control characters, `<`, `>` and `|` in names and shots
become spaces before anything else (the public gateway refuses them instead). The template line is fact-checked too, and leaves out a client's text that contradicts the outcome.

`GET /health` → `{"status": "ok"|"degraded", "model": str, "backend": str, "backend_reachable": bool}`, up to 10 seconds old.
`GET /stats` → request and guardrail counters plus p50/p95 latency (not part of the contract).

**Changelog.**
- **v1 (initial):** as specified by the shared contract.
- **Headers and cleaned text (2026-12-29):** the token, route and request id headers above, and the cleaning of free text. The body and every normal event are unchanged.
- **Optional `temperature` (2026-12-05):** an optional query parameter on `POST /v1/commentary`, `?temperature=0..1.5`. Leave it out for the server default (`GEN_TEMPERATURE`, 0 = greedy, as evaluated). The body is unchanged. The Studio uses it to vary repeated lines.
- **v1.1 (2026-12-04):** additive, so v1 clients keep working unchanged. It adds the optional `dismissed`, `runs` and `boundary` fields and the outcomes `5` and `7`. Before this, the contract couldn't say that the non-striker was run out or that a 6 came from overthrows; see [`docs/ITERATION2.md`](docs/ITERATION2.md). A v1 event renders to exactly the same prompt as before (tested on all 11,921 stored prompts).

## API gateway (Apigee X)

[`gateway/`](gateway/README.md) puts Apigee in front of the API and in front of the models: OAuth 2.0 with JWT, request and token limits per client,
routing to the fine-tuned model with base Qwen or Gemini as backup, and a proxy definition for MCP clients. Terraform and GitHub Actions cover deployment.

**Run the local demo** with `python gateway/tests/local_trial.py --mcp` from the project environment. The optional
MCP SDK launches a local stdio tool that uses the authenticated REST endpoint. Omit the flag for REST only. The
[setup guide](infra/terraform/FREE_TRIAL.md) covers prerequisites and an optional cloud evaluation.
In the [local run](gateway/tests/local_trial.json), the primary wrote 12 lines, base Qwen wrote three with the primary stopped,
and the primary answered again after restart. All 16 passed the automated outcome check. A separate MCP tool
call using a repeated delivery also passed and returned a line from the fine-tuned primary.

- **Tested in Google's Apigee emulator:** all calls over the limits were blocked (100 of 100 by requests, 56 of 56 by tokens) and none by mistake.
  The gateway added about 20 to 30 ms at the median on a laptop.
- **Cloud verification pending** for Google service identities, the managed MCP proxy, Gemini answers and deployment.
- **Semantic caching was measured and left out:** at Google's tutorial threshold 74% of the reused lines were wrong for the ball
  ([report](reports/semantic_cache/report.md)).

## Design decisions (what I'd say in an interview)

**Base model: `Qwen/Qwen3-4B-Instruct-2507`.** Apache-2.0 and not gated (checked on the Hub). It's the non-thinking variant, so it answers directly with no `<think>` preamble, which keeps latency low. It's a standard dense transformer that QLoRA on a T4, llama.cpp and vLLM all handle well.

| Candidate | Why not |
|---|---|
| Qwen2.5-3B-Instruct | `qwen-research` licence: non-commercial |
| Llama-3.2-3B-Instruct | custom community licence and gated access |
| Qwen3.5-4B | newer, but multimodal with hybrid Gated-DeltaNet attention and thinking on by default: more risk on free T4s and CPU inference |

**Data: Cricsheet → events.** Cricsheet ball-by-ball JSON is licensed under ODC-BY 1.0 ([licensing](https://cricsheet.org/licensing/)). I used the T20I, IPL and ODI archives, about 3.3M usable deliveries. Mapping rules (`src/commentary/data/cricsheet.py`):
- **Outcome precedence:** wicket, then wide, then no-ball, then runs off the bat.
- **Dropped:** byes and leg-byes, penalty runs, 5- and 7-run overthrows, non-boundary 4s and "retired hurt". The contract can't express them, and including them would teach wrong facts.
- **Score and over:** `score` is the total *before* the ball, and `over` counts legal balls only.

**Synthetic fields.** Cricsheet has no speed, line, length or shot, so they are synthesized from seeded RNG tables conditioned on the real outcome (`synth.py`). For example, a bowled dismissal is on the stumps, a wide is wide outside off or down leg, and spinners never bowl bouncers. Field presence is randomised (≈45% fully tracked, ≈20% none, rest partial; names nulled ≈20%). That mix teaches the model to use details when the vision app sends them and not to invent them when it sends `null`.

**Pace vs spin without a style column.** Cricsheet has no bowling-style field. Instead it's inferred from usage patterns (`bowlers.py`): stumpings per 1,000 balls (keeper standing up), and the share of a bowler's balls bowled in the powerplay and death overs. On known bowlers it scores 58/58 on the tuning list and **40/40 on a held-out list** (`tests/test_bowlers.py`).

**Sampling and splits.** One streaming pass with weighted reservoir sampling (A-Res), so memory stays bounded. Quotas are stratified by outcome so rare classes (no-balls, 3s, wickets) are well represented. Competitions are re-weighted toward T20. The **split is by match** (hash of match id): deliveries from one match share players and score progressions, so a per-delivery split would leak. Train/test match overlap is asserted to be 0.

**Distillation: a local teacher, filtered by a fact checker.** Training targets come from [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it), which is Apache-2.0 and ungated (checked on the Hub). It runs on this PC through llama.cpp in Docker: no API account, no per-token cost, and no provider terms restricting training on its outputs. No copyrighted commentary is scraped.

The teacher is *not* much larger than the student: "E4B" means about 4B effective parameters. So the claim is not "a big model compressed into a small one". This is **prompt distillation plus rejection sampling**:
- **Teacher prompt:** a ~730-token style guide with rules and examples (measured mean: 730 input tokens per test call).
- **Student prompt:** only the ~60-token system prompt plus the event. It has to learn the style through fine-tuning.
- **Rejection sampling:** every teacher line must pass the rule-based fact checker and a format check (8-30 words, one line, outcome named explicitly). Otherwise it's retried once with the checker's feedback, then dropped.

**Measured** (`data/processed/sft_stats.json`). These numbers use the current fact checker (v2). `make_sft` re-checks every stored teacher line instead of trusting the verdict recorded at generation time, so fixing a checker false positive recovers lines without regenerating them:
- **First-try pass rate on train:** 94.3% (10,181 of 10,800). Under checker v1 it was 87.3% (`reports/distill_summary.json`); the gap was false positives such as "a six over the boundary" or "taking two runs from Starc", now covered by regression tests.
- **Train:** 10,761 of 10,800 events got an accepted line, giving 10,728 training rows after capping duplicates. 386 lines were recovered by checker v2 and none were dropped.
- **Val / test:** 593 of 600 val and 598 of 600 test events got an accepted line.
- **Generation time:** each teacher call took 3.3 s at the median during the bulk run, so generating the whole set took hours of CPU time but cost $0.

**Training: QLoRA** (`src/commentary/train/sft_qlora.py`):
- **Base weights:** 4-bit NF4 with double quantisation, so ~2.5 GB instead of ~8 GB.
- **Adapters:** LoRA r=16 / α=32 on all linear layers, ≈0.8% of parameters trainable.
- **Loss:** completion-only, so it's computed on the commentary tokens only. I verified this by decoding the label mask.
- **Precision:** fp16 mixed precision on T4, with the LoRA weights kept in fp32 as master weights; bf16 is used automatically on Ampere or newer GPUs.
- **Schedule:** cosine LR 2e-4, effective batch 32, 2 epochs, best checkpoint by validation loss.
- **Resilience:** `hub_strategy="checkpoint"` pushes `last-checkpoint/` to the Hub every 50 steps, and re-running the notebook resumes from it. A Kaggle or Colab disconnect costs at most 50 steps.

**Measured training run** (`reports/train_metrics.json`, one Kaggle T4, Dec 2026):
- **Size:** 33.0M trainable of 4.06B parameters (0.81%), 10,728 training rows, 672 optimizer steps.
- **Time and memory:** 2 h 48 min of training (10,056 s), with peak GPU memory of 3.69 GB out of 16 GB.
- **Validation** (300 held-out rows, completion tokens only): loss fell from 0.694 at step 50 to **0.517** at step 672. Token accuracy rose from 78.2% to **82.8%**. Most of the gain came in the first epoch; the curve was nearly flat after step 550, and the last step was also the best checkpoint. Training loss dropped below validation loss when epoch 2 started, because the model was seeing the same rows again. Validation loss kept falling, so 2 epochs didn't overfit.

![Training and validation loss](reports/loss_curve.svg)

**Iteration 2 run** (`reports/train_metrics_v2.json`):
- **Run:** same recipe and hyperparameters, 11,856 rows, 742 steps. It took 2 h 29 min (8,958 s) in a different Kaggle session, with a peak of 3.75 GB.
- **Validation:** loss fell from 0.728 to **0.519** and token accuracy rose from 77.5% to 82.8%, practically the same as v1 (0.517, 82.8%).
- **Why loss can't show the gain:** the validation rows are the unchanged v1 rows, so they contain none of the new cases. The hard slice does.
- **Curve:** [`reports/loss_curve_v2.svg`](reports/loss_curve_v2.svg).

**Three T4 pitfalls, found the hard way** (each one crashed a run; the fixes are in `sft_qlora.py`):
- **Choosing bf16 or fp16:** `torch.cuda.is_bf16_supported()` returns True on a T4 because bf16 can be *emulated*, so I pick bf16 by compute capability (≥ 8.0).
- **TRL's loss kernel:** TRL 1.19's chunked loss uses a fused `addmm(out_dtype=float32)` that needs compute capability 8.0. On a T4 it takes TRL's own upcast-to-fp32 fallback instead.
- **Adapter dtype:** TRL 1.19 casts QLoRA adapters to bf16, and torch's fp16 GradScaler can't unscale bf16 gradients. The trainable weights go back to fp32 before the optimizer is built.

**One prompt module, zero train/serve skew.** `src/commentary/prompt.py` renders the event the same way for SFT data, evaluation and serving.

**Serving:** the API and the model run as separate servers.
- **Model server:** `llama-server` from llama.cpp runs the Q4_K_M GGUF on CPU and speaks the OpenAI-compatible protocol.
- **API:** the FastAPI app owns the contract, validation, guardrail and metrics, and calls the model server over HTTP.
- **Portability:** Ollama and vLLM speak the same protocol, so moving from CPU to GPU is a config change.
- **Guardrail:** every line is fact-checked. A failing line is regenerated once with temperature; if it fails again, a deterministic template line goes out, so a wrong score is never shown on air.
- **Pinning:** the GGUF writer (Kaggle) and the server (Docker) are the same llama.cpp build, b12808 (official `server-b12808` image).

**Evaluation** (`src/commentary/eval/`):
- **Fact-error rate (headline):** the share of lines whose runs, boundary or wicket claims contradict or omit the event, with Wilson 95% CIs.
- **Invented details:** e.g. a speed when none was given, reported separately.
- **LLM judge:** blind, pointwise, structured-output scores for accuracy and style (1-5), shown as mean ± CI.
- **Latency and throughput:** p50 and p95 latency plus tokens/s, measured over HTTP like production.
- **Cost per 1K requests** estimates self-hosting cost from cloud-instance hourly prices and measured throughput.

**Same harness for every system.** All rows are scored on the same 600 held-out events by `commentary.eval.generate`:
- **Decoding:** greedy, one request at a time over HTTP, on the same CPU, with a 3-request warm-up.
- **Throughput:** a second pass uses 2 concurrent clients.
- **Prompts:** the teacher row (`--prompt teacher`) gets its full style guide; the student rows get the short production prompt.
- **Prefix caching:** llama-server caches the shared system-prompt prefix, as it would in production. The teacher therefore pays for its long prompt mostly in memory and first-request time, not on every call. The bench files record the prompt tokens actually evaluated.

## Reproduce

Exact clicks for Hugging Face, Kaggle and Colab: **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.

```powershell
# 0. setup (Python 3.10+). Fill in HF_TOKEN and HF_USERNAME only if using Hub storage.
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env

# 1. data (≈1 min): download t20s_json / ipl_json / odis_json from https://cricsheet.org/downloads/ into data/raw/cricsheet/<name>/
python -m commentary.data.build_dataset --n 12000

# 2. distillation on the local CPU (no teacher account or credentials)
$teacherFile = "models/gemma-4-E4B-it-Q4_0.gguf"
New-Item -ItemType Directory -Path models -Force | Out-Null
curl.exe --fail --location --output "$teacherFile.partial" https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/9b05bd851cf2d590b88acaf74c7f49abbca58096/gemma-4-E4B-it-Q4_0.gguf
if ($LASTEXITCODE -ne 0 -or (Get-FileHash "$teacherFile.partial").Hash -ne "a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2") { throw "Teacher download failed checksum verification" }
Move-Item -LiteralPath "$teacherFile.partial" -Destination $teacherFile
docker compose up -d --wait teacher
python -m commentary.distill.run_distill --dry-run
python -m commentary.distill.run_distill --limit 8
python -m commentary.distill.run_distill --concurrency 2   # resumes pilot; bulk CPU generation can take hours
python -m commentary.data.make_sft
docker compose stop teacher
python scripts/push_dataset.py   # optional private dataset transport for the GPU notebooks

# 2b. iteration 2 (contract v1.1): augment the data, regenerate only new/changed targets, push a separate -v2 dataset
python -m commentary.data.augment_v11                      # data/processed -> data/processed_v11 (val/test unchanged)
python -m commentary.distill.run_distill --data-dir data/processed_v11 --concurrency 2
python -m commentary.data.make_sft --data-dir data/processed_v11
python scripts/push_dataset.py --iteration v2

# 3-4. GPU: follow notebooks/kaggle/01_train_qlora.ipynb, then 02_eval_vllm_and_export_gguf.ipynb
#      (generated by scripts/build_notebooks.py --iteration v1|v2; each iteration writes its own Hub repos)
python scripts/fetch_artifacts.py                  # iteration 1
python scripts/fetch_artifacts.py --iteration v2   # iteration 2

# 5. serve on CPU (Docker; llama.cpp model server + API)
$env:GGUF_FILE="cricket-commentary-qwen3-4b-Q4_K_M.gguf"; docker compose up --build -d
curl.exe -s localhost:8000/health

# 6. evaluate
python -m commentary.eval.generate --label ft-q4-cpu --concurrency 2      # with the fine-tuned GGUF loaded
python -m commentary.eval.generate --label base-q4-cpu --concurrency 2    # with the base GGUF loaded
python -m commentary.eval.generate --label teacher-q4-cpu --prompt teacher --base-url http://127.0.0.1:8082/v1 --concurrency 2   # teacher server up
python -m commentary.eval.judge --systems base-q4-cpu,ft-q4-cpu,teacher-q4-cpu --mode batch   # optional, needs ANTHROPIC_API_KEY
python -m commentary.eval.report     # writes reports/eval_report.md and the table above
python -m commentary.eval.generate --label ft-v2-q4-cpu --events data/processed_v11/events_hard.jsonl --out-dir reports/hard   # hard slice, per system
python -m commentary.eval.hard_report   # writes reports/hard/hard_report.md

# 7. commentate a real clip through the API (needs opencv-python + Pillow for --render)
python scripts/caption_clip.py --video <clip.mp4> --events examples/cwc2019_final_over_v11.json --out-dir runs/clip --render

# 8. Studio: upload a clip or commentate a live screen at http://localhost:8090 (started with the services in step 5)
$env:GGUF_FILE="cricket-commentary-qwen3-4b-v2-Q4_K_M.gguf"; $env:MODEL_LABEL="cricket-commentary-qwen3-4b-v2-q4_k_m"; docker compose up --build -d
start http://localhost:8090
#    ball-detection accuracy on a clip with known balls (OpenCV + Tesseract live in the studio image)
docker compose run --rm --no-deps -v "C:/path/to/clips:/clips:ro" -v "${PWD}/examples:/examples:ro" studio python -m commentary.studio.evaluate "/clips/<clip>.mp4" /examples/aus_sl_2017_t20i_last_two_overs.json --preset channel9-2017

# tests
pytest -q
```

## Repository layout

```
src/commentary/
  schema.py            shared contract (pydantic)
  prompt.py            event → prompt (used by data, eval and serving)
  template.py          deterministic factual fallback line
  llm.py               Anthropic + OpenAI-compatible clients, price table
  data/                cricsheet.py, synth.py, bowlers.py, build_dataset.py, make_sft.py, augment_v11.py
  distill/             teacher prompt + resumable local distillation
  train/               sft_qlora.py, merge_adapter.py, vllm_bench.py (embedded into notebooks)
  eval/                factcheck.py, generate.py, judge.py, report.py, hard_report.py
  serve/               FastAPI app + model backends
  studio/              web Studio: scoreboard.py (OCR + parsers), tracker.py (readings → ball events),
                       app.py (upload jobs, live WebSocket), pipeline.py (frames, captions, MP4 export),
                       evaluate.py (detection accuracy), presets.py, static/ (UI, no build step)
notebooks/{kaggle,colab}/   generated by scripts/build_notebooks.py, so they can't drift from tested code
docs/RUNBOOK.md             click-by-click GPU steps
docs/ITERATION2.md          contract v1.1: why, data, teacher, results
docker-compose.yml          llama-server (pinned b12808) + API + Studio (Dockerfile.studio: Tesseract, ffmpeg)
gateway/                    Apigee X proxies, shared flows, API products, OpenAPI 3.0.3 file, build and deploy tools, emulator tests
infra/terraform/            Google Cloud platform for the gateway: Apigee, load balancer, Cloud Run, IAM, budget
.github/workflows/          gateway-ci (checks and tests), gateway-deploy (started by hand)
tests/                      contract, data mapping, synthesis, fact checker, API/guardrail, bowler heuristic, Studio
reports/                    eval_report.md, results.json, preds/, bench/, judge/, gpu/, hard/ (contract v1.1 slice), studio/
```

## Licences and attribution

- **Code:** MIT ([LICENSE](LICENSE)).
- **Data:** Contains information from [Cricsheet](https://cricsheet.org/), made available under the [Open Data Commons Attribution License (ODC-BY 1.0)](https://opendatacommons.org/licenses/by/1-0/). The ball-tracking fields are synthetic.
- **Base model:** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), Apache-2.0.
- **Teacher:** [Google Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it), released under [Apache 2.0](https://developers.googleblog.com/en/bring-state-of-the-art-agentic-skills-to-the-edge-with-gemma-4/) and run locally from the [llama.cpp quantization](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF). Google documents [synthetic training data from Gemma 4 teachers](https://github.com/google-gemma/gemma-skills/blob/main/skills/gemma-trainer/SKILL.md#dataset-distillation--synthesis-teacher-student).
- **No third-party commentary** (ESPNcricinfo etc.) is scraped or used.

## Windows note

On this Windows 11 machine, Smart App Control blocks unsigned native binaries, including the official llama.cpp Windows build and some freshly built Python wheels. So CPU serving runs llama.cpp in Docker; inside its Linux VM the policy doesn't apply, and the process gets the same 16 logical CPUs. Do **not** turn Smart App Control off for this project: once disabled it can't be re-enabled without reinstalling Windows.
