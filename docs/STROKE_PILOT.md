# Running the pilot on this computer

The project is in `C:\dev\cricket-commentary-llm`. Studio handles uploaded clips and a shared screen. The separate reviewer records visual labels. No cloud account is required for this pilot.

## Restart after a reboot

Run these PowerShell commands from the project root. The local Compose override binds all three services to localhost and disables the optional vision endpoint. The local .env selects the existing Qwen3-4B v2 Q4_K_M file and matching model label. The original model file remains available.

    Set-Location C:\dev\cricket-commentary-llm
    docker desktop start
    docker compose -f docker-compose.yml -f docker-compose.loopback.yml up -d --no-build --pull never --wait studio
    Invoke-RestMethod http://127.0.0.1:8090/api/health
    .\.venv\Scripts\python.exe -X utf8 scripts\review_strokes.py

Open [Studio](http://127.0.0.1:8090/) or [Stroke review](http://127.0.0.1:8093/). Leave the reviewer terminal open while labelling. Ctrl+C stops the reviewer. Running multiple reviewers against one folder can overwrite annotations. Use one server per queue.

## Review a delivery

The queue mixes both matches in a reproducible order. Space toggles playback. Left and right arrows move one frame. Select a shot or press 1–9. Mark an uncertain shot with U. Reject an unusable window with X. Optional contact, broad length and direction labels can be saved with an unclear stroke. Reject removes all observations for that clip. Enter saves. Reveal the text suggestion only after deciding. Timing notes remain free text until a human corrects the extraction time.

Labels live in `data/broadcast/stroke_v1/reviews.json`. Keep a backup before replacing source videos, times or windows. Use a separate folder for a new dataset. Source footage and model caches remain local.

## Recreate the visual experiment

The existing 659-window dataset is ready. The following uses our current local Python environments and a separate data folder for a fresh run. The queue builder requires already aligned records. Raw files in `data/broadcast/incoming` must first go through match identification, broadcast alignment, verification and match-level splitting. Keep final evaluation matches outside this development folder.

    Set-Location C:\dev\cricket-commentary-llm
    $env:PYTHONPATH = "$PWD\src"
    $py = 'C:\dev\cricket-vision\.venv\Scripts\python.exe'
    $folder = 'data/broadcast/stroke_replication'
    .\.venv\Scripts\python.exe scripts\prepare_strokes.py --out "$folder/deliveries.csv"
    & $py scripts\extract_strokes.py --data $folder --source 1276906 "$HOME\Downloads\videoplayback.mp4" --source 1276908 "$HOME\Downloads\Topley-Makes-History-SnapYT.App (1).mp4"
    foreach ($model in @('s3d','r3d_18')) {
        & $py scripts\embed_strokes.py --data $folder --model $model --threads 4
        & $py scripts\train_strokes.py --data $folder --model $model --weak
    }

The vision environment used Torch 2.9.1+cpu, Torchvision 0.24.1+cpu, NumPy 2.5.4 and OpenCV 5.1.0. The encoder caches use the project’s models/torch/hub directory. Re-running embedding checks each input signature before reuse. Inspect failed-*.json after extraction.

When reviewed labels cover at least two matches and each training fold contains at least two classes, run the default verified-label training against the original reviewer queue. Fields lacking coverage are skipped. Inspect each class and the listed training matches in metrics.json. Small samples can satisfy these technical checks without supporting reliable estimates.

    & $py scripts\train_strokes.py --model s3d
    & $py scripts\train_strokes.py --model r3d_18

Results are in `data/broadcast/stroke_v1/experiments/<encoder>/<mode>`. The holdout CSV uses cross-match predictions. The saved research classifiers then use all eligible development examples. Never measure their accuracy on the data they trained on. Studio does not load these classifiers.
