# The match writer in the Studio

The Studio has two writers. Choose one under **Written by**.

| | Match writer | Fine-tuned model |
|---|---|---|
| Uses | score, earlier balls, video and sound | the score of this ball |
| Needs | nothing else running | the commentary API and the model server |
| Names the shot, where it went, the length, the intent and whether it went as meant | uploads only, when the video helper runs | no |
| Settings | default in the page | default for scripts that call the Studio directly |

## Start it

```powershell
docker compose -f docker-compose.yml -f docker-compose.loopback.yml up -d --no-build --pull never --no-deps studio
```

```powershell
C:\dev\cricket-vision\.venv\Scripts\python.exe scripts\video_evidence.py
```

Leave the second window open; one helper is enough, and a second refuses to start. Open http://127.0.0.1:8090/, choose a clip, wait a few seconds until the page says "Scoreboard found", and press **Generate commentary**.
For the fine-tuned model, leave out `--no-deps studio` so the API and the model start too.

The optional video helper requires separate research code and weights. Set `PILOT18_HOME` to the directory
containing `runner/run18.py` and `intent/new5.py`, or put its path in the ignored file
`data/broadcast/pilot_18/research-path.txt`. The default is `data/broadcast/pilot_18`.

## What happens to an upload

1. The Studio reads the scoreboard and writes every line from the score. These can be used at once.
2. The helper finds each ball in the picture, runs the video and sound models on it (about 13 seconds a ball) and weighs the result with the score.
3. The Studio writes the lines again with that detail. Captions and downloads change with them; an MP4 exported earlier is kept as `captioned-before-video.mp4`.

The two programs share only `data/studio`. Either can be restarted; the work carries on. If the helper is off, the lines stay as they were in step 1, and it picks the clip up when it starts.

## What the lines may say

- Every line follows the order of a live text feed: length, line, stroke, direction, result. After it, at most the score's own news: fifty, stand, wicket, end of the over. No jokes.
- **No words of doubt** (Ayush, 25 December 2026): no "probably", "perhaps", "maybe", "looked like", "fullish". What the models think is said plainly, even when it turns out wrong. The likeliest stroke that fits the score and the side is named on every ball that was seen, however unsure the model is. Length, line, direction and contact are said when they were right at least 75% of the time when tested; below that they are left out.
- The sentences are in `src/commentary/matchwriter/lines.txt`, about 360 of them, written by hand. Parts in square brackets fall away when that detail is not known. To change the voice, edit that file; the tests check its slots.
- Separate code (`check_line.py`) reads every finished line back and asks of each cricket word whether it is a fact of this ball. A word of doubt counts as a fault. A line that fails becomes a plain one, marked "template".
- Names, runs and who is out come from the scoreboard. The video models are not told any of it.

Measured on 19 matches (6,572 balls), each ball judged by models that never saw its match:

| | Said on | Right |
|---|---|---|
| Stroke | 100% of balls | **80%** (96% where the model was sure, 67% elsewhere) |
| ... by its exact name; the rest are "a defensive shot" | 92% | 79% |
| Cover drive, straight drive, square cut by name | 11% | 78% |
| Length, by the measured distance | 89% | 91 to 97%, to within half a metre (measured on 24 December) |
| Line | 64% | 90% |
| Side or direction | 74% | 95% |
| Exact place (cover, midwicket, point ...) | 30% | 83% |

On the page a solid tag is a fact the model was at least 90% sure of, a dashed one is its best guess.

A stroke or a place counts as right when the written commentary or the official scorer names it. A length is judged by where the ball pitched, in metres from the stumps: full under 6, good length 6 to 7, short of a length 7 to 8, short beyond 8; a spinner's lengths are 1.25 m fuller. A ball that did not bounce before it reached the batter is a full toss: small networks tell by its path (right 74% of the time on held-out matches, 47 of 50 when they were at least 70% sure) and find about half of them.

## Finding the scoreboard

After an upload the Studio looks for the scoreboard by itself (`layout.py`, about 5 seconds for a known design, 15 to 35 for a new one). It tries the layouts it knows, then reads the lower part of the picture as a whole and looks for a pair of numbers that behaves like an innings: runs, wickets and overs that only go up. A bowler's figures beside his name are left alone. The boxes are used only if the normal reader reads such an innings with them; otherwise the page asks for them to be drawn.

Tested on 25 broadcasts from 1997 to 2026, each treated as a board never seen before: the right score and overs were found in all 25 ten-minute clips, and in 24 of 25 whole videos. Names are harder: a box for the batters came with 14 of the 25, one for the bowler with 15. Where one is missing the page says so; draw it if names are wanted in the lines.

Boxes that found balls are kept in `data/studio/layouts.json`, offered in the **Layout** list and tried first on the next clip. Live sharing still needs a layout to be picked or drawn.

## Reading the batters' own scores

Where the board shows runs and balls faced for both batters, draw the **Batters** box around both rows, numbers included. Then the Studio knows who faced each ball (their count went up), what came off the bat, and who is out. Without it, no batter's score is mentioned, and the board's strike mark is believed only if it proves right on that clip.

Boxes ready to pick: New Zealand 2022, West Indies 2022, West Indies 2026, England 2013, World T20 2016, and the three older ones.

## Limits

- **Live:** score and earlier balls only. The live page sends 4 pictures a second and no sound; the models need the full video and its sound. At about 13 seconds a ball they might keep up on this PC, but that is untested.
- A clip of any length gets video detail, down to a single ball. A ball that cannot be found in the picture gets its line from the score.
- About one stroke in five is named wrongly, and the line does not show which. "Cover drive" is right about three times in four. A length is missing on about one ball in ten.
- The moment of contact comes from the sound of the bat, or else from the ball's path. Where the path puts it far too early (about 1 ball in 400) the batter's hands decide. A wrong moment means a wrong shot, because the models then look at a batter still waiting.
- It notices a little over four in ten of the strokes that go wrong, and sometimes calls one of the others controlled.
- A ball that is not clear at first is looked for a second time, back to the scoreboard change before it; that takes about 25 seconds more for each such ball.
- Every ball needs its scoreboard change. A broadcast that shows the score only now and then (1997) cannot be read yet.
- A scoreboard cannot tell byes from leg byes, or a wide from a no-ball. The lines do not pretend to know.
- The video helper needs the research folder with Pilot 18's models (`--research` folder in the script, or `PILOT18_HOME`), and about 2 GB of free memory.

## Files

| | |
|---|---|
| `src/commentary/matchwriter/` | the writer, its memory, its sentences and its checker, as tested in Pilot 18 (version 7) |
| `src/commentary/ballfacts/` | the record of what is known about a ball |
| `src/commentary/studio/matchwriter.py` | scoreboard readings to records; batters, byes and dismissals |
| `src/commentary/studio/videoevidence.py`, `scripts/video_evidence.py` | the two ends of the hand-off |
| `src/commentary/studio/layout.py`, `presets.py` | finds the scoreboard of a clip; known layouts and the ones that worked before |
| `src/commentary/videofacts/timing.py` | finds the stroke of each ball in the picture |
| `tests/test_match_writer.py` | tests |
