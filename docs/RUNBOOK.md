# Runbook: from the SFT data on your PC to a fine-tuned model on your CPU

The data is already built (`data/processed/sft_*.jsonl`). What's left: move it to the GPU, train, export, then evaluate and serve on your PC. You click through the GPU part; everything else is a command.

Never paste a token into a chat or a notebook cell. Tokens go in `.env` on your PC and in the notebook platform's **Secrets** panel.

## 0. Hugging Face token (once, about 2 minutes)

The Hub is the transport between your PC and the GPU notebooks. Training checkpoints are pushed there every 50 steps, so a disconnect never loses more than that.

1. Sign in at <https://huggingface.co>, click your avatar (top right), then **Settings**, then **Access Tokens**, then **+ Create new token**.
2. Token type: **Write**. Name: `cricket-commentary`. Click **Create token** and copy it.
3. On your PC, create `.env` in the repo root, open it in your editor, and fill in two lines:
   ```powershell
   Copy-Item .env.example .env
   notepad .env      # HF_TOKEN=<paste here>   HF_USERNAME=<your HF username>
   ```

## 1. Push the training data (PC, about 1 minute)

```powershell
.venv\Scripts\Activate.ps1
python scripts/push_dataset.py
```

This creates the **private** dataset repo `<HF_USERNAME>/cricket-commentary-sft`. Open the printed link and check that `sft_train.jsonl`, `sft_val.jsonl` and `sft_test.jsonl` are there.

## 2. Train on Kaggle (notebook 01)

Kaggle gives about 30 free GPU hours a week. To get a GPU and internet access, the account must be **phone-verified**: your profile, then **Settings**, then **Phone verification**.

1. Go to <https://www.kaggle.com>, click **+ Create** (left sidebar), then **New Notebook**.
2. In the notebook menu, click **File**, then **Import Notebook**, and upload `notebooks/kaggle/01_train_qlora.ipynb` from this repo.
3. In the right-hand panel, under **Session options** (or the **Settings** menu):
   - **Accelerator:** `GPU T4 x2`. The notebook uses one of the two GPUs on purpose.
   - **Internet:** `On`.
4. Open **Add-ons**, then **Secrets**, then **+ Add Secret**. Set Label = `HF_TOKEN` and Value = your write token, then **Save**. Make sure the **checkbox next to `HF_TOKEN` is ticked**, so the secret is attached to this notebook.
5. Nothing to edit: the notebook reads your username from the token.
6. Run the first three cells one by one (the ▶ on each cell): GPU check, pip install, then login. You should see `Tesla T4` and `logged in as <you>`.
7. Click **Save Version** (top right), choose **Save & Run All (Commit)**, then **Save**. This runs the whole notebook in the background, so you can close the browser. Stop the interactive session afterwards (Active Events, then **⋯**, then **Stop Session**) so it doesn't use GPU hours too. Watch the run under the notebook's **Versions** / **Logs**, or from the PC:
   ```powershell
   python scripts/kaggle_run.py status 01
   python scripts/kaggle_run.py logs 01
   ```
8. **If it stops** (timeout, quota, error), click **Save Version** again. Training resumes from `last-checkpoint/` on the Hub.

**Shortcut for steps 1-3:** `python scripts/kaggle_run.py push 01 --no-run` creates the notebook with GPU T4 x2 and Internet already on. You still attach the secret (step 4) and start the run from the editor (step 7). A run started through the API (`push` without `--no-run`) can't read notebook secrets: it fails in cell 1 with `HTTP Error 400` from `UserSecretsClient`.

**Result:** the private repo `<HF_USERNAME>/qwen3-4b-cricket-commentary-lora` holds the LoRA adapter and `train_metrics.json`. The notebook also plots the loss curves and prints 5 held-out examples for the base model, the fine-tuned model and the teacher.

## 3. Merge, GPU benchmark and GGUF export (notebook 02)

Same clicks as step 2, with `notebooks/kaggle/02_eval_vllm_and_export_gguf.ipynb`: the same accelerator, Internet On, the `HF_TOKEN` secret attached, then **Save & Run All (Commit)**.

It does three things, in this order:
- **Merge:** merges the adapter into the base weights.
- **GGUF export:** builds llama.cpp **b12808**, the same build as the CPU server, and converts **both** the fine-tuned and the base model to GGUF Q4_K_M. Both are uploaded to `<HF_USERNAME>/qwen3-4b-cricket-commentary-gguf`.
- **GPU benchmark:** benchmarks base and fine-tuned with **vLLM** on the T4 and uploads the results to the dataset repo's `results/`. It runs last because installing vLLM replaces torch. If vLLM refuses to start on a T4, the GGUFs are already uploaded and the report marks the GPU rows "not measured".

Shortcut: `python scripts/kaggle_run.py push 02 --no-run` creates the notebook with the right settings. Attach the `HF_TOKEN` secret once, then start it from the editor with **Save & Run All (Commit)**.

## 4. Pull the artifacts to your PC

```powershell
python scripts/fetch_artifacts.py
```

This writes `models/*.gguf`, `reports/train_metrics.json` and `reports/gpu/results/*`.

## 5. Evaluate on your CPU

Run one model server at a time, so the latency numbers don't interfere with each other.

```powershell
# fine-tuned
$env:GGUF_FILE="cricket-commentary-qwen3-4b-Q4_K_M.gguf"; docker compose up -d --wait llm
python -m commentary.eval.generate --label ft-q4-cpu --concurrency 2 --model-file cricket-commentary-qwen3-4b-Q4_K_M.gguf
docker compose stop llm
```

```powershell
# base, quantized by the same pipeline as the fine-tuned model (replaces the preliminary base row)
$env:GGUF_FILE="qwen3-4b-instruct-2507-base-Q4_K_M.gguf"; docker compose up -d --wait llm
python -m commentary.eval.generate --label base-q4-cpu --concurrency 2 --model-file qwen3-4b-instruct-2507-base-Q4_K_M.gguf
docker compose stop llm
```

The teacher row (`teacher-q4-cpu`) is already measured. To redo it:

```powershell
docker compose --profile distill up -d --wait teacher
python -m commentary.eval.generate --label teacher-q4-cpu --prompt teacher --base-url http://127.0.0.1:8082/v1 --concurrency 2 --model-file gemma-4-E4B-it-Q4_0.gguf
docker compose --profile distill stop teacher
```

Optional LLM judge (needs `ANTHROPIC_API_KEY` in `.env` and costs API credits; run `--limit 20` first to see the spend):

```powershell
python -m commentary.eval.judge --systems base-q4-cpu,ft-q4-cpu,teacher-q4-cpu --mode batch
```

Then build the report and the README table:

```powershell
python -m commentary.eval.report
```

## 6. Serve

```powershell
$env:GGUF_FILE="cricket-commentary-qwen3-4b-Q4_K_M.gguf"; docker compose up --build -d
curl.exe -s localhost:8000/health
```

To call the API from PowerShell, write the event to a file first. Inline JSON loses its quotes when passed to `curl.exe`.

```powershell
'{"match_context":{"batting_team":"India","bowling_team":"Australia","over":"12.3","score":"98/3","batter":"V Kohli","bowler":"MA Starc"},"delivery":{"speed_kmh":146,"line":"outside off","length":"full","shot":"cover drive","outcome":"4","wicket_type":null}}' | Set-Content -Encoding ascii event.json
curl.exe -s -X POST localhost:8000/v1/commentary -H "Content-Type: application/json" --data "@event.json"
```

## 7. Vision in the Studio (optional)

The vision server is opt-in. It takes 1–8 GB of RAM, depending on the model, so start it only while you use it.

```powershell
# start: Qwen3-VL 2B by default (fits beside the commentary model); the files go in models/
docker compose --profile vision up -d vision
# a bigger model: the 8B needs the commentary model stopped first on a 7-8 GB Docker VM
$env:VISION_GGUF="Qwen3VL-8B-Instruct-Q4_K_M.gguf"; $env:VISION_MMPROJ="mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"; docker compose --profile vision up -d vision
# stop it when done (frees the memory)
docker compose stop vision
```

By default, the Studio shows what the model saw next to each line but doesn't put it in the line. To let a field into the lines, set `VISION_FIELDS`. Do this only for a model that measured well on that field (see `reports/vision/`):

```powershell
$env:VISION_FIELDS="wicket_type"; docker compose up -d --no-deps studio
```

To measure a model on a clip with hand labels:

```powershell
docker compose run --rm --no-deps -v "C:/path/to/clips:/clips:ro" -v "${PWD}/examples:/examples:ro" -v "${PWD}/reports:/reports" studio python -m commentary.studio.vision_eval "/clips/<clip>.mp4" /examples/aus_sl_2017_t20i_last_two_overs.json --preset channel9-2017 --labels /examples/vision_labels.json --vision-url http://vision:8083 --model-label <name> --out /reports/vision/aus_<name>.json
```

To compare bigger models on a GPU:
1. Export the exact requests with `--export DIR`. That gives cropped frames only, never the clip.
2. Upload them as a private Kaggle dataset.
3. Run `notebooks/kaggle/03_vision_shot_eval.ipynb` on GPU T4 x2. It takes about 30 minutes for six models once it starts; the T4 x2 queue can take hours.
4. Download its output and score it: `python scripts/score_vision_gpu.py results.jsonl examples/vision_labels.json --out reports/vision/gpu_t4.json`.

If Kaggle can't get a GPU, `notebooks/colab/03_vision_shot_eval.ipynb` runs the same models on one Colab T4. Upload `data/studio/colab/vision_eval_colab.zip` to the session's files first. The large models split between the GPU and RAM there, so they're slower.

**Can it see the shot? (hundreds of balls, labelled from text commentary).** Hand labels cover 18 balls. Written ball-by-ball commentary covers every ball, so `commentary.data.shot_labels` reads labels out of it with fixed rules: length, stroke family, contact, in the air, side. `commentary.eval.shot_bench` turns every camera-timed ball of a built match (section 9) into frames and model requests, then scores the answers field by field:

```powershell
# frames and requests -> data\broadcast\shot_bench\ (to upload); labels and text -> data\broadcast\shot_bench.manifest.jsonl (stays here)
docker compose --profile dataset run --rm -v "C:/path/to/videos:/in:ro" --entrypoint python dataset -m commentary.eval.shot_bench build --match t20 /in/t20.mp4 /broadcast/eng_ind_t20_ds /broadcast/eng_ind_t20_ds/text/commentary.tsv --match odi /in/odi.mp4 /broadcast/topley_odi /broadcast/topley_odi/written_deliveries.jsonl --out /broadcast/shot_bench --kaggle-id <you>/cricket-shot-bench
```

Upload `data\broadcast\shot_bench` as a private Kaggle dataset (run the upload from `data\broadcast`), then run `notebooks/kaggle/05_shot_benchmark.ipynb` on GPU T4 x2. It needs no secrets, so it can be started through the API. Score its `results.jsonl`:

```powershell
python -m commentary.eval.shot_bench score data/broadcast/shot_bench.manifest.jsonl outputs/kaggle/05/results.jsonl --out reports/vision/shot_bench.json
```

Against a server of your own instead (llama.cpp or vLLM on a rented GPU, or a hosted API), `scripts/run_shot_bench.py` sends the same requests and writes the same `results.jsonl`. A stopped run picks up where it left off. Sending the frames to a hosted API sends broadcast footage to a third party, so do it only for footage whose rights allow it.

```powershell
python scripts/run_shot_bench.py data/broadcast/shot_bench --url http://<gpu-host>:8083 --model-label qwen3-vl-30b-a3b-q4km --plans A,B --out outputs/shot_bench/results.jsonl
```

## 7b. On an NVIDIA GPU

`docker-compose.gpu.yml` runs the commentary model and the vision model on the CUDA build of the same llama.cpp release, with every layer on the GPU. It needs a current NVIDIA driver, and Docker Desktop with the WSL 2 backend (on Linux, the NVIDIA Container Toolkit).

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile vision up -d
```

## 7c. Time live mode without sharing a screen

`scripts/live_replay.py` plays a video file into the Studio's live socket at real speed, sending what the page sends from a shared screen (a 1920 px JPEG every 250 ms with its time). For each ball the scoreboard calls, it records how long after the new score was on screen the line arrived, and whether vision had read the delivery before the board changed. Run it in the Studio's image, which has OpenCV, beside a running Studio:

```powershell
docker compose run --rm --no-deps -T -v "${PWD}/scripts:/scripts:ro" -v "${PWD}/reports:/reports" -v "C:/path/to/clips:/clips:ro" studio python /scripts/live_replay.py "/clips/<clip>.mp4" --preset channel9-2017 --batting Australia --bowling "Sri Lanka" --url ws://studio:8090/ws/live --out /reports/live/<name>.json
```

The Studio treats it as one more live page, so close any other live session first.

## 8. Line and length in the Studio (optional)

This uses the sibling repo `C:\dev\cricket-vision`, and needs one calibration per camera end of the match. The calibration files hold a frame of the broadcast, so they stay in `cricket-vision\data\real\calib` and are never committed.

```powershell
# once per camera end: click the crease and stump landmarks on a wide frame (cricket-vision venv)
cd C:\dev\cricket-vision; .\.venv\Scripts\python.exe -m cricvision broadcast-calib --help
# start the Studio with it on (--no-deps leaves the running model and API alone)
cd C:\dev\cricket-commentary-llm
$env:LINE_CALIBS="/calib/aus_over18.json,/calib/aus_over19.json"; docker compose -f docker-compose.yml -f docker-compose.linelength.yml up -d --build --no-deps studio
# back to the plain Studio
docker compose up -d --no-deps studio
```

The page's status line says "line & length on (shown only)" when it's working. While it's on, the live page sends about 25 frames a second instead of 4, and each analysis uses `CRICVISION_WORKERS` cores (default 6) for a few seconds.

## 9. A dataset from a broadcast you hold the rights to

Only for footage whose rights you hold; broadcasts you don't are for testing, never training. Put the video and the commentary audio (separate files are fine) in `C:\dev\cricket-commentary-llm\data\broadcast\`. That folder and everything built in it are never committed.

```powershell
cd C:\dev\cricket-commentary-llm
docker compose --profile dataset build dataset   # once
docker compose --profile dataset run --rm dataset /broadcast/match.mp4 /broadcast/match.m4a --preset icc-2019 --batting "India" --bowling "Australia" --out /broadcast/match_ds
```

- **Scoreboard layout:** `--preset` if the Studio knows it (`channel9-2017`, `icc-2019`, `sky-2022`). For another one, draw the boxes in the Studio, save them as JSON (`{"score": [x, y, w, h], "overs": [...], ...}`, fractions of the frame) and pass `--regions /broadcast/boxes.json`.
- **The match's Cricsheet record (recommended):** if the match is on cricsheet.org (most internationals and IPL games are; ours are in `data\raw\cricsheet\`), copy its JSON next to the video and pass `--cricsheet /broadcast/<id>.json`. The video then only says *when* each ball happened; *what* happened (outcome, batter, bowler, wicket type, who was out) comes from the record, matched ball by ball on the score before and after. Balls the record doesn't confirm, and byes or leg-byes, are left out of `sft.jsonl`. `summary.json` says how many balls matched and which split of the Cricsheet training data the match falls in.
- **Names:** with `--cricsheet`, Whisper is told the teams, the ground and the players' surnames (the record gives "SA Yadav"). Add the first names the commentators use with `--hotwords "Suryakumar Yadav, Harshal Patel"`; a full name takes its surname's place. Changing the names re-runs the transcription.
- **Language:** `--language en` skips detection. Whisper also handles Hindi, but the model writes English lines, so Hindi calls need their own decision.
- **Sync:** the files' own start times line them up, checked two ways: where "four", "six" and "out" are said, and how loud the audio gets a few seconds after boundaries and wickets. If a check is sure and disagrees (by more than 1 s for speech, 1.5 s for loudness), its offset is used instead. The first line of `review.md` says which was used; `summary.json` also says how sure each check was. If neither was sure, read a few rows of `review.md` and pass `--offset SECONDS` (added to audio times) if the calls are early or late.
- **Time:** on this PC, a 3 h 26 min match (ENG v IND T20I, 2022) took 28 minutes to transcribe (0.138x real time) and 37 minutes to scan (0.181x), so roughly 20 minutes per hour of broadcast. Long audio is transcribed in 10-minute pieces (all at once needs more memory than the Docker VM has). Both the transcript and the scan (with the raw OCR text) are cached in the output folder, so a second run with other settings or better parsing rules skips both. To save time, run the scan in a second terminal while the audio is transcribed: the same command with `--scan-only`.
- **Output** in `data\broadcast\match_ds\`: `review.md` (read this first), `balls.jsonl` (every ball, with the reason it wasn't kept), `summary.json`, and two training files:
  - `sft.jsonl`: calls that contradict nothing in the record, have at least 3 words and no blocked word, and say the outcome in words (a dot as a dot, a four as a four): the bar the teacher's lines meet.
  - `sft_style.jsonl`: calls that contradict nothing but leave the outcome unsaid. Not for training as is: on the 2022 match most of them were chatter that happened to fall in the window (team balance, the bowler's pace), not the ball.
- **What one match gives:** the 2022 T20I gave 240 balls, 226 of them matched to the record's 255 deliveries, and 19 lines in `sft.jsonl`. Commentators rarely say a single or a dot in words, and often let the picture show the four. So it takes many matches to make a dataset.
- **After a change to the delivery finder** (`views.py`): bump `FINDER_VERSION`, and the next run of the command above re-runs only the finder over the video, not the OCR or the transcription (on this PC: 14 minutes for the 3 h T20 at 4 frames a second, 8 for the 6 h ODI at 2). To measure a change before making it, compare settings over a whole match in one pass, with every ball the board called paired to its delivery:

```powershell
docker compose --profile dataset run --rm -T --entrypoint python -v "${PWD}/scripts:/scripts:ro" dataset /scripts/finder_variants.py /broadcast/match.mp4 --scan /broadcast/match_ds/scan.pkl --fmt runs/wkts --total-balls 120 --out /broadcast/match_ds/finder_variants.json
```

  The settings compared are the `VARIANTS` at the top of the script: finder v3 with its rules taken away one at a time, back to v2. `--truth balls.json` (a list of `{"over", "board", "shot"}`, the shot time read off the frames) adds how many shot times land within 1 s of it, and which miss. Check the shot times that move by looking at the frames, and a few random balls too: a count of balls paired can't tell a delivery from a fielding camera, and balls picked because they went wrong overstate the error.

## Colab instead of Kaggle

Use `notebooks/colab/…`:
1. On <https://colab.research.google.com>, click **File**, then **Upload notebook**.
2. Click **Runtime**, then **Change runtime type**, then **T4 GPU**.
3. Click the **key icon** (left sidebar), then **Add new secret**: Name `HF_TOKEN`, paste the value, and switch **Notebook access** on.
4. **Runtime** → **Run all**.

Free Colab sessions can disconnect. Run all again and training resumes from the Hub checkpoint. Optionally set `USE_DRIVE = True` to mirror checkpoints to Google Drive.
