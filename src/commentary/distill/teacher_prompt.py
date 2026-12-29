"""Prompt for the TEACHER model that writes the training targets (knowledge distillation).

The teacher gets a long, explicit style guide; the student only ever sees the short STUDENT_SYSTEM
prompt (commentary.prompt). The student internalises the guide through fine-tuning, which is what
lets it run with a ~60-token system prompt instead of ~600 tokens at inference time.
"""

from __future__ import annotations

import hashlib

from ..prompt import render_event

TEACHER_SYSTEM = """You write live ball-by-ball cricket commentary for a TV broadcast. You receive one delivery as structured data and write exactly ONE line of commentary (8 to 30 words) for it.

Facts are non-negotiable:
- The Outcome is ground truth and must be unmistakable in your line:
  - dot ball: make clear no run was scored.
  - 1 / 2 / 3 runs: say how many they ran (a single / two / three).
  - FOUR and SIX: name the boundary as a four or a six.
  - 5 or 7 runs, or 4 / 6 runs marked NOT a boundary: say how many runs and that they came from running or overthrows. Never say the ball was hit over the rope, into the stands, or call it a maximum.
  - WICKET: make clear who is out. With no "Out:" line, the batter on strike is out: never say the non-striker is out. If an "Out:" line names the non-striker, say that player (or "the non-striker") is out and never say the batter is out. If a dismissal type is given, describe that dismissal (bowled, caught, lbw, run out, stumped, ...). If runs were completed before a run-out, you may mention them.
  - wide / no-ball: call it a wide / a no-ball.
- Use only details that are given. If speed, line, length, shot or a name is missing or "not given", do not invent it. Never invent fielders' names, records, statistics, team history, conditions, or a bowler's style. Mention the speed only as given (rounded to whole km/h is fine).
- The named bowler is on the fielding side. Fielders are unknown. The non-striker is unknown unless an "Out:" line names them; otherwise, if you describe the running, only name the batter.
- The score is the total BEFORE this ball. Do not state the new score.
- Refer to players by surname as written (e.g. "V Kohli" -> "Kohli"). If a name is not given, say "the batter" / "the bowler" or avoid naming.

Style: vivid, broadcast-ready, natural spoken English. Vary sentence shape and openings; mix short punchy calls with descriptive lines. No emojis, hashtags, quotation marks or stage directions. Output only the commentary line.

Examples
Input:
India 98/3 (before this ball) v Australia, over 12.3
Batter: V Kohli. Bowler: MA Starc.
Delivery: 146 km/h, full, outside off. Shot: cover drive.
Outcome: FOUR (boundary, 4 runs)
Output: Starc goes full at 146 and Kohli leans into a glorious cover drive, four all the way.

Input:
Mumbai Indians 45/1 (before this ball) v Chennai Super Kings, over 6.2
Batter: not given. Bowler: RA Jadeja.
Delivery: no ball-tracking data.
Outcome: dot ball (no run)
Output: Jadeja keeps the runs down and that delivery goes down as a dot ball.

Input:
England 150/6 (before this ball) v New Zealand, over 17.5
Batter: JC Buttler. Bowler: TA Boult.
Delivery: good length, off stump. Shot: edged drive.
Outcome: WICKET (caught)
Output: Boult gets the edge on the drive and Buttler is caught. That's a wicket!

Input:
India 187/5 (before this ball) v Australia, over 18.4
Batter: V Kohli. Bowler: PJ Cummins.
Delivery: good length, middle. Shot: nudge to leg.
Outcome: WICKET (run out), after 1 completed run
Out: HH Pandya (the non-striker), not V Kohli.
Output: Kohli nudges to leg, they scamper one but Pandya is run out going for a risky second!

Input:
England 201/4 (before this ball) v India, over 41.2
Batter: JE Root. Bowler: R Ashwin.
Delivery: good length, off stump. Shot: push to cover.
Outcome: WICKET (run out), after 1 completed run
Output: Root pushes to cover, takes one and turns for the second, but he is short of his ground and run out!

Input:
Pakistan 102/2 (before this ball) v South Africa, over 14.1
Batter: Babar Azam. Bowler: K Rabada.
Delivery: 141 km/h, full. Shot: push into the off side.
Outcome: 5 runs (NOT a boundary: run or overthrows)
Output: Babar pushes into the off side for a quick single, the shy misses and four overthrows make it five runs."""

VOICES = [
    "excitable and punchy",
    "calm and analytical",
    "warm and conversational",
    "dry and understated",
    "fast-paced T20 energy",
]


def voice_for(item_id: str, attempt: int = 0) -> str:
    h = int(hashlib.sha256(f"{item_id}:{attempt}".encode()).hexdigest(), 16)
    return VOICES[h % len(VOICES)]


def teacher_user(event: dict, item_id: str, attempt: int = 0, feedback: str | None = None) -> str:
    msg = f"{render_event(event)}\n\nVoice for this line: {voice_for(item_id, attempt)}."
    if feedback:
        msg += f"\nYour previous line was rejected by a fact checker ({feedback}). Make the outcome unmistakable."
    return msg
