"""Speech to text with a time for every word, on CPU (faster-whisper, an open Whisper model run locally).

    python -m commentary.data.transcribe AUDIO OUT.json [--model large-v3-turbo] [--language en] [--hotwords "A, B"]

AUDIO can be any file ffmpeg reads (m4a, aac, webm/opus, wav, or a video's own sound). The result is cached: run
again with the same audio, model, language and hotwords and the saved transcript is returned.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "large-v3-turbo"
# Whisper's features for a whole match at once need several GB (the Docker VM has 7.3), so long audio goes in pieces
CHUNK_S = 600.0


def load_audio(audio: str | Path, rate: int = 16000):
    """The audio as 16 kHz mono float32, decoded by ffmpeg. (faster-whisper's own decoder, through PyAV, breaks
    with newer PyAV releases: av.open() no longer takes metadata_errors.)"""
    import numpy as np

    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-vn", "-ac", "1", "-ar", str(rate),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float32)
    del pcm
    x /= 32768.0
    return x


def cut_points(samples, rate: int = 16000, chunk_s: float = CHUNK_S, search_s: float = 10.0) -> list[int]:
    """Sample indices that split the audio into pieces of about `chunk_s`, each cut at the quietest 0.2 s in the
    last `search_s` before the boundary, so a word is rarely cut in two. Starts with 0, ends with len(samples)."""
    import numpy as np

    n, win = len(samples), int(0.2 * rate)
    cuts = [0]
    while n - cuts[-1] > chunk_s * rate:
        hi = cuts[-1] + int(chunk_s * rate)
        lo = hi - int(search_s * rate)
        seg = samples[lo:hi]
        k = len(seg) // win
        energy = (seg[: k * win].reshape(k, win) ** 2).mean(1)
        cuts.append(lo + int(np.argmin(energy)) * win + win // 2)
    cuts.append(n)
    return cuts


def _fingerprint(audio: Path) -> dict[str, Any]:
    st = audio.stat()
    return {"name": audio.name, "bytes": st.st_size, "mtime": int(st.st_mtime)}


def transcribe(audio: str | Path, out: str | Path | None = None, model: str = DEFAULT_MODEL, language: str | None = None,
               threads: int | None = None, beam_size: int = 5, vad: bool = True, log=print,
               hotwords: str | None = None) -> dict[str, Any]:
    """{"words": [[start, end, text, probability], ...], "segments": [[start, end, text], ...], "language", ...}.
    Times are seconds from the start of the audio file. hotwords: names to expect ("Suryakumar Yadav, Bishnoi"),
    given to Whisper before every 30 s window so it spells them as written."""
    audio = Path(audio)
    fp = _fingerprint(audio)
    if out is not None and Path(out).exists():
        cached = json.loads(Path(out).read_text(encoding="utf-8"))
        if (cached.get("audio") == fp and cached.get("model") == model and cached.get("language_asked") == language
                and cached.get("hotwords") == hotwords):
            log(f"transcript: cached {out}")
            return cached

    from faster_whisper import WhisperModel

    threads = threads or min(8, os.cpu_count() or 4)
    t0 = time.perf_counter()
    wm = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
    load_s = time.perf_counter() - t0
    samples = load_audio(audio)
    rate = 16000
    duration = len(samples) / rate
    cuts = cut_points(samples, rate)
    words: list[list[Any]] = []
    segs: list[list[Any]] = []
    speech = 0.0
    lang, lang_p = language, None
    t1 = time.perf_counter()
    for a, z in zip(cuts, cuts[1:]):
        off = a / rate
        # condition_on_previous_text=False: on long, noisy audio (crowd, music) Whisper otherwise repeats itself.
        # The language found in the first piece is kept for the rest.
        segments, info = wm.transcribe(samples[a:z], language=lang, word_timestamps=True, vad_filter=vad,
                                       beam_size=beam_size, condition_on_previous_text=False, hotwords=hotwords)
        for s in segments:
            segs.append([round(s.start + off, 2), round(s.end + off, 2), s.text.strip()])
            for w in s.words or []:
                words.append([round(w.start + off, 2), round(w.end + off, 2), w.word.strip(), round(w.probability, 3)])
        if lang is None:
            lang, lang_p = info.language, info.language_probability
        elif lang_p is None:
            lang_p = info.language_probability
        speech += getattr(info, "duration_after_vad", info.duration)
        if len(cuts) > 2:
            log(f"transcript: {z / len(samples):.0%} of {duration / 60:.1f} min of audio, {time.perf_counter() - t1:.0f} s so far")
    del samples
    took = time.perf_counter() - t1
    res = {
        "audio": fp, "model": model, "language_asked": language, "hotwords": hotwords, "language": lang,
        "language_probability": round(lang_p, 3) if lang_p is not None else None, "duration_s": round(duration, 2),
        "speech_s": round(speech, 2), "vad": vad, "beam_size": beam_size, "pieces": len(cuts) - 1,
        "threads": threads, "load_s": round(load_s, 1), "transcribe_s": round(took, 1),
        "realtime_factor": round(took / max(duration, 1e-6), 3), "segments": segs, "words": words,
    }
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    log(f"transcript: {len(words)} words in {took:.0f} s ({res['realtime_factor']}x real time), language {lang}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"faster-whisper model (default {DEFAULT_MODEL})")
    ap.add_argument("--language", default=None, help="e.g. en; default: detected from the first 30 s")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-vad", action="store_true", help="transcribe everything, not only the parts with speech")
    ap.add_argument("--hotwords", default=None, help='names to expect, comma-separated, e.g. "Suryakumar Yadav, Bishnoi"')
    a = ap.parse_args()
    res = transcribe(a.audio, a.out, a.model, a.language, a.threads, vad=not a.no_vad,
                     log=lambda m: print(m, file=sys.stderr), hotwords=a.hotwords)
    print(json.dumps({k: v for k, v in res.items() if k not in ("segments", "words")}))


if __name__ == "__main__":
    main()
