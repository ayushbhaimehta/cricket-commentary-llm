# Evaluation report

_Generated 2026-12-05 by `python -m commentary.eval.report`. Every number below is computed from files in `reports/` and `data/processed/`._

Held-out test set: **600 deliveries** from matches never seen in training (split by match). Outcomes are stratified (see `data/processed/events_stats.json`).

## Results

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


**How to read this.** Fact-error rate = share of lines whose runs / boundary / wicket claims disagree with the event, per the rule-based checker (`src/commentary/eval/factcheck.py`); missing outputs count as errors. The LLM judge (`src/commentary/eval/judge.py`) was not run for this report. Latency is end-to-end per request over HTTP, measured sequentially. Tokens/s is llama.cpp decode speed for CPU rows and output tokens / request time elsewhere. Cost per 1K requests: API rows use measured tokens x list price; self-hosted rows use the hourly price of a comparable cloud instance divided by measured throughput (on your own PC the marginal cost is electricity only).


## Cost model details

- `base-q4-cpu-teacherprompt`: c7a.2xlarge (8 cores) at $0.4106/h on-demand / measured 0.37 req/s (sequential)
- `base-q4-cpu`: c7a.2xlarge (8 cores) at $0.4106/h on-demand / measured 0.51 req/s (2 concurrent clients)
- `ft-q4-cpu`: c7a.2xlarge (8 cores) at $0.4106/h on-demand / measured 0.66 req/s (2 concurrent clients)
- `ft-v2-q4-cpu`: c7a.2xlarge (8 cores) at $0.4106/h on-demand / measured 0.67 req/s (2 concurrent clients)
- `teacher-q4-cpu`: c7a.2xlarge (8 cores) at $0.4106/h on-demand / measured 0.56 req/s (2 concurrent clients)
- `base-fp16-vllm-t4`: g4dn.xlarge (T4) at $0.526/h on-demand / measured 8.09 req/s (16 concurrent clients)
- `ft-fp16-vllm-t4`: g4dn.xlarge (T4) at $0.526/h on-demand / measured 9.31 req/s (16 concurrent clients)
- `ft-v2-fp16-vllm-t4`: g4dn.xlarge (T4) at $0.526/h on-demand / measured 9.66 req/s (16 concurrent clients)


## Error breakdown

| System | runs | boundary | wicket | invented detail (e.g. speed) | distinct lines | avg words |
|---|---|---|---|---|---|---|
| base-q4-cpu-teacherprompt | 4.0% | 7.8% | 0.0% | 0.0% | 1.000 | 13.6 |
| base-q4-cpu | 4.8% | 4.5% | 0.5% | 0.0% | 0.993 | 14.6 |
| ft-q4-cpu | 0.3% | 0.0% | 0.2% | 0.0% | 0.985 | 15.2 |
| ft-v2-q4-cpu | 0.3% | 0.0% | 0.0% | 0.0% | 0.990 | 15.1 |
| teacher-q4-cpu | 0.5% | 0.3% | 0.2% | 0.0% | 0.998 | 15.0 |
| base-fp16-vllm-t4 | 7.5% | 3.2% | 0.5% | 0.0% | 0.997 | 15.5 |
| ft-fp16-vllm-t4 | 0.3% | 0.0% | 0.0% | 0.0% | 0.982 | 15.1 |
| ft-v2-fp16-vllm-t4 | 0.3% | 0.5% | 0.0% | 0.0% | 0.978 | 14.9 |


## Fact-error rate by outcome

| System | 1 | 2 | 3 | 4 | 6 | dot | no-ball | wicket | wide |
|---|---|---|---|---|---|---|---|---|---|
| base-q4-cpu-teacherprompt | 30% | 27% | 33% | 2% | 0% | 13% | 0% | 0% | 0% |
| base-q4-cpu | 20% | 19% | 44% | 1% | 2% | 8% | 0% | 4% | 0% |
| ft-q4-cpu | 0% | 0% | 0% | 2% | 0% | 0% | 0% | 1% | 0% |
| ft-v2-q4-cpu | 0% | 0% | 0% | 2% | 0% | 0% | 0% | 0% | 0% |
| teacher-q4-cpu | 0% | 0% | 6% | 2% | 0% | 2% | 0% | 1% | 0% |
| base-fp16-vllm-t4 | 30% | 25% | 17% | 7% | 8% | 1% | 0% | 9% | 0% |
| ft-fp16-vllm-t4 | 0% | 0% | 0% | 2% | 0% | 0% | 0% | 0% | 0% |
| ft-v2-fp16-vllm-t4 | 0% | 6% | 0% | 2% | 0% | 0% | 0% | 0% | 0% |


## Side-by-side examples (first test item per outcome)


**dot**
```
Royal Challengers Bangalore 56/1 (before this ball) v Kolkata Knight Riders, over 4.3
Batter: LA Pomersbach. Bowler: B Lee.
Delivery: 137.7 km/h, yorker, off stump. Shot: dug out.
Outcome: dot ball (no run)
```
- OK  `base-q4-cpu`: Yorker to Pomersbach, off stump – dug out, dot ball. No run.
- OK  `base-q4-cpu-teacherprompt`: Lee's 137.7 yorker, Pomersbach digs out — dot ball, no run!
- OK  `ft-q4-cpu`: Lee delivers a sharp yorker, and Pomersbach manages to dig it out for a solid dot ball.
- OK  `ft-v2-q4-cpu`: Lee delivers a sharp yorker, and Pomersbach manages to dig it out for a solid dot ball.
- OK  `base-fp16-vllm-t4`: Yorker from B Lee, LA Pomersbach digs it out to off stump – dot ball!
- OK  `ft-fp16-vllm-t4`: Lee delivers a sharp yorker at 137.7 km/h, and Pomersbach manages to dig it out for a solid dot ball.
- OK  `ft-v2-fp16-vllm-t4`: Lee delivers a sharp yorker at 137.7 km/h, and Pomersbach manages to dig it out for a solid dot ball.
- OK  `teacher-q4-cpu`: Lee bowls a searing yorker, and Pomersbach manages to dig it out for a solid dot ball.

**1**
```
Germany 120/3 (before this ball) v Malawi, over 9.2
Batter: Sachin Mandy. Bowler: SZ Vayani.
Delivery: 91.2 km/h, good length, middle. Shot: punch.
Outcome: 1 run
```
- OK  `base-q4-cpu`: Punch at good length, Mandy edges it to short third man – 1 run. Germany 121/3.
- OK  `base-q4-cpu-teacherprompt`: Vayani's good-length ball, Mandy punches it for one.
- OK  `ft-q4-cpu`: Mandy punches it through the infield and gets a quick single to finish the over.
- OK  `ft-v2-q4-cpu`: Mandy punches that one through the off side for a single run.
- OK  `base-fp16-vllm-t4`: Mandy punches to deep square for 1 – runs to 121/3.
- OK  `ft-fp16-vllm-t4`: Mandy punches that one through the covers for a single run off Vayani.
- OK  `ft-v2-fp16-vllm-t4`: Mandy punches that one through the off side for a single run.
- OK  `teacher-q4-cpu`: Mandy manages to nudge that delivery for a single run.

**wicket**
```
Deccan Chargers 14/0 (before this ball) v Mumbai Indians, over 1.5
Batter: S Dhawan. Bowler: Harbhajan Singh.
Delivery: 89.3 km/h, yorker, outside off. Shot: nudge to leg.
Outcome: WICKET (run out)
```
- OK  `base-q4-cpu`: S Dhawan nudges a yorker to leg, but run out – wicket!
- OK  `base-q4-cpu-teacherprompt`: Harbhajan's yorker, Dhawan nudges it to leg — but it's run out!
- OK  `ft-q4-cpu`: Harbhajan Singh gets the wicket! Dhawan is run out after nudging the yorker to the leg side.
- OK  `ft-v2-q4-cpu`: Harbhajan Singh delivers a yorker, and Dhawan is run out after nudging it to the leg side.
- OK  `base-fp16-vllm-t4`: S Dhawan nudges a yorker to leg, but run out – wicket!
- OK  `ft-fp16-vllm-t4`: Harbhajan Singh bowls a yorker and Dhawan is run out after nudging it to the leg side.
- OK  `ft-v2-fp16-vllm-t4`: Harbhajan Singh bowls a yorker and Dhawan is run out after nudging it to the leg side.
- OK  `teacher-q4-cpu`: Harbhajan Singh bowls a yorker and Dhawan is run out after nudging it to the leg.

**3**
```
England 11/3 (before this ball) v Australia, over 3.1
Batter: KH Brunt. Bowler: JL Jonassen.
Delivery: 84.1 km/h, good length, leg stump. Shot: punch.
Outcome: 3 runs
```
- ERR `base-q4-cpu`: Brunt punches to mid-wicket for three — a sharp drive on a good length, just over the boundary.
- ERR `base-q4-cpu-teacherprompt`: Jonassen delivers at 84.1, Brunt punches it to the boundary — three runs!
- OK  `ft-q4-cpu`: Brunt punches that one through the off side and manages to sneak three runs from the good length delivery.
- OK  `ft-v2-q4-cpu`: Brunt punches that one through the off side and manages to sneak three runs from the delivery.
- OK  `base-fp16-vllm-t4`: Brunt punches to deep square for three off Jonassen's good-length ball.
- OK  `ft-fp16-vllm-t4`: Brunt punches that one through the off side and manages to squeeze out three runs.
- OK  `ft-v2-fp16-vllm-t4`: Brunt punches that one through the off side and manages to sneak three runs from the delivery.
- OK  `teacher-q4-cpu`: Brunt manages to find the gap with a punch, taking three runs from Jonassen.

**6**
```
Chennai Super Kings 59/1 (before this ball) v Royal Challengers Bangalore, over 8.1
Batter: RD Gaikwad. Bowler: MM Ali.
Delivery: 80.5 km/h, full, middle. Shot: slog sweep.
Outcome: SIX (over the boundary, 6 runs)
```
- OK  `base-q4-cpu`: Gaikwad hits a sharp slog sweep for a six over the boundary! Chennai Super Kings now 59/1, just one run from the target.
- OK  `base-q4-cpu-teacherprompt`: Ali bowls full at 80.5, Gaikwad slogs a sweep — straight over the boundary! Six!
- OK  `ft-q4-cpu`: Ali bowls full and Gaikwad swings hard, sending that slog sweep soaring over the boundary for six.
- OK  `ft-v2-q4-cpu`: Ali bowls full and Gaikwad swings hard with a slog sweep, sending it soaring over the boundary for six.
- OK  `base-fp16-vllm-t4`: Gaikwad pulls a full 80.5 km/h delivery from Ali with a slog sweep – SIX over the boundary! Chennai surge to 65/1!
- OK  `ft-fp16-vllm-t4`: Ali bowls full at 80.5 km/h and Gaikwad absolutely swings, sending that slog sweep soaring over the boundary for six!
- OK  `ft-v2-fp16-vllm-t4`: Ali bowls full at 80.5 km/h and Gaikwad absolutely swings, sending that slog sweep soaring over the boundary for six!
- OK  `teacher-q4-cpu`: Gaikwad swings hard at Ali's delivery and absolutely smashes it over the boundary for a massive six!

**no-ball**
```
Delhi Capitals 142/6 (before this ball) v Sunrisers Hyderabad, over 19.1
Batter: not given. Bowler: B Kumar.
Delivery: 136.1 km/h, yorker, leg stump. Shot: straight drive.
Outcome: no-ball (extra run; the next ball is a free hit)
```
- OK  `base-q4-cpu`: No-ball! Extra run awarded – free hit next ball!
- OK  `base-q4-cpu-teacherprompt`: Kumar's 136 km/h yorker hits leg stump — batter straight drives, it's a no-ball, next ball is a free hit.
- OK  `ft-q4-cpu`: Oh, a no-ball from Kumar! That's an extra run and the next delivery will be a free hit!
- OK  `ft-v2-q4-cpu`: Oh, a no-ball from Kumar! That's an extra run, and the next delivery will be a free hit!
- OK  `base-fp16-vllm-t4`: Yorker straight drive off B Kumar – no-ball! Extra run awarded, next ball is a free hit.
- OK  `ft-fp16-vllm-t4`: Oh, a no-ball from Kumar! That's an extra run and the next ball will be a free hit.
- OK  `ft-v2-fp16-vllm-t4`: Oh, a no-ball from Kumar! That's an extra run, and the next delivery will be a free hit!
- OK  `teacher-q4-cpu`: B Kumar bowls a no-ball at 136.1 km/h, giving the batter an extra run and a free hit.

**wide**
```
Kolkata Knight Riders 45/2 (before this ball) v Kings XI Punjab, over 6.1
Batter: G Gambhir. Bowler: PP Chawla.
Delivery: no ball-tracking data.
Outcome: wide (extra run to the batting side)
```
- OK  `base-q4-cpu`: Wide! Extra run to the batting side – Kolkata Knight Riders now 46/2.
- OK  `base-q4-cpu-teacherprompt`: Chawla bowls a wide – extra run to the batting side!
- OK  `ft-q4-cpu`: Oh, a wide delivery from Chawla, giving Gambhir an extra run to the batting side!
- OK  `ft-v2-q4-cpu`: Oh, a wide delivery from Chawla, giving Gambhir an extra run to the batting side!
- OK  `base-fp16-vllm-t4`: Wide! Extra run to the batting side – Kolkata Knight Riders now 46/2.
- OK  `ft-fp16-vllm-t4`: Chawla bowls a wide delivery, giving the batting side an extra run.
- OK  `ft-v2-fp16-vllm-t4`: Chawla bowls a wide delivery, giving the batting side an extra run.
- OK  `teacher-q4-cpu`: Chawla bowls a wide delivery, giving the batting side an extra run.

**4**
```
Malaysia 12/0 (before this ball) v Nepal, over 3.1
Batter: Siow Tzin Yee. Bowler: not given.
Delivery: 130 km/h, full, middle.
Outcome: FOUR (boundary, 4 runs)
```
- OK  `base-q4-cpu`: Full delivery at 130 km/h — Siow Tzin Yee hits a four!
- OK  `base-q4-cpu-teacherprompt`: 130 km/h full middle – Siow Tzin Yee powers it to the boundary, a sharp four!
- OK  `ft-q4-cpu`: The batter connects beautifully with the full delivery, sending it soaring to the boundary for a crisp four.
- OK  `ft-v2-q4-cpu`: Tzin Yee connects beautifully with that full delivery, sending it soaring to the boundary for a lovely four.
- OK  `base-fp16-vllm-t4`: Full delivery at 130 km/h — Siow Tzin Yee hits a four!
- OK  `ft-fp16-vllm-t4`: The batter connects beautifully with the full delivery, sending it sailing to the boundary for a lovely four.
- OK  `ft-v2-fp16-vllm-t4`: The batter connects beautifully with the 130 km/h delivery, sending it sailing to the boundary for a four.
- OK  `teacher-q4-cpu`: Siow Tzin Yee takes full advantage of the pace, sending that delivery soaring for a lovely boundary.

**2**
```
Royal Challengers Bangalore 135/3 (before this ball) v Delhi Capitals, over 17.2
Batter: KS Bharat. Bowler: Avesh Khan.
Delivery: 125.6 km/h, good length, outside off. Shot: late cut.
Outcome: 2 runs
```
- OK  `base-q4-cpu`: Late cut to deep mid-wicket for 2 runs — Bharat edges it past the keeper.
- OK  `base-q4-cpu-teacherprompt`: Avesh Khan comes in at 125.6, good length outside off, Bharat plays a late cut — two runs!
- OK  `ft-q4-cpu`: Bharat manages to find a gap with that late cut, taking two runs from Avesh Khan.
- OK  `ft-v2-q4-cpu`: Bharat gets a late cut to the outside off, and they manage to sneak two runs from that delivery.
- OK  `base-fp16-vllm-t4`: Avesh Khan delivers a 125.6 km/h good length outside off, KS Bharat plays a late cut for 2 runs.
- OK  `ft-fp16-vllm-t4`: Bharat manages to find a gap with that late cut, taking two runs from Avesh Khan.
- OK  `ft-v2-fp16-vllm-t4`: Bharat manages to find a gap with that late cut, taking two runs from Avesh Khan.
- OK  `teacher-q4-cpu`: Bharat manages to find a gap with that late cut, taking two runs from Avesh Khan.


## Methodology and caveats
- Speed / line / length / shot are synthetic (Cricsheet does not record them); see README "Data". Results measure faithfulness to the event, not to real footage.
- The teacher row is the teacher's first attempt with its full style-guide prompt (~700 tokens); students use a ~60-token prompt.
- Blind spot: the event (contract v1) does not say who was dismissed or whether a 4/6 was all run / overthrows, so the checker cannot catch a line that names the striker when the non-striker was run out. 6 of the 600 test events are such run-outs. Measured consequence and fix: `docs/ITERATION2.md`.
- If the judge model is from the same family as the teacher, it may favour the teacher's style (self-preference bias); this makes 'fine-tuned ≈ teacher' a conservative claim.
- CPU cost uses a cloud instance as a stand-in for the local machine; the local machine's measured throughput is used as a proxy.

