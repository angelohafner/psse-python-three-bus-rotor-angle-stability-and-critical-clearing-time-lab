"""Align visual cues and English captions with a locally recorded voice track."""

import argparse
from dataclasses import asdict
from difflib import SequenceMatcher
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import textwrap

import numpy as np

from destaques_aula import CUES


FPS = 25
RATE = 16_000
WORD = re.compile(r"[a-zA-Z0-9]+(?:[.'’][a-zA-Z0-9]+)*")
SPELLINGS = {
    "P double S E": "PSS/E",
    "P S S P Y": "psspy",
    "M V A": "MVA",
    "P V": "PV",
    "I D": "ID",
    "D Y R": "DYR",
    "C S V": "CSV",
    "J S O N": "JSON",
    "H T M L": "HTML",
    "Python three eleven": "Python 3.11",
    "one oh one": "101",
    "one oh two": "102",
    "two oh one": "201",
    "G one": "G1",
    "G two": "G2",
    "a hundred forty": "140",
    "twenty-five": "25",
    "two hundred thirty": "230",
    "two hundred eighty": "280",
    "five hundred thirty": "530",
    "three hundred eighty": "380",
    "four hundred thirty": "430",
    "four hundred and nine": "409",
    "fifteen seconds": "15 seconds",
    "dot out": ".out",
}


def words(text):
    return [re.sub(r"[^a-z0-9]", "", match.group().lower()) for match in WORD.finditer(text)]


def canonical(words_in):
    """Normalize spoken IDs and acronyms, retaining their original word ranges."""
    aliases = {tuple(words(spoken)): "".join(words(written)) for spoken, written in SPELLINGS.items()}
    aliases.update({
        ("pss", "e"): "psse", ("python", "311"): "python311", ("python", "3", "11"): "python311",
        ("15", "seconds"): "15seconds", ("hundred",): "100", ("one",): "1",
        ("mem", "via"): "mva", ("din", "tools"): "dyntools",
        ("three", "hundred", "eighty", "milliseconds"): "380ms", ("380", "ms"): "380ms",
        ("four", "hundred", "thirty", "milliseconds"): "430ms", ("430", "ms"): "430ms",
    })
    lengths = sorted({len(alias) for alias in aliases}, reverse=True)
    result = []
    start = 0
    while start < len(words_in):
        for length in lengths:
            stop = start + length
            alias = tuple(words_in[start:stop])
            if stop <= len(words_in) and alias in aliases:
                result.append((aliases[alias], start, stop))
                break
        else:
            stop = start + 1
            result.append((words_in[start], start, stop))
        start = stop
    return result


def align(model, pcm, text, onset, tail):
    duration = len(pcm) / RATE
    speech_end = duration - tail
    segments, _ = model.transcribe(pcm, language="en", beam_size=1,
                                  condition_on_previous_text=False, word_timestamps=True)
    recognized = []
    intervals = []
    for segment in segments:
        for heard in segment.words:
            keys = words(heard.word)
            if not keys or heard.start >= speech_end + 0.02:
                continue
            splits = np.linspace(heard.start, heard.end, len(keys) + 1)
            recognized.extend(keys)
            intervals.extend(zip(splits, splits[1:]))
    script = words(text)
    expected, actual = canonical(script), canonical(recognized)
    matcher = SequenceMatcher(None, [entry[0] for entry in expected], [entry[0] for entry in actual], autojunk=False)
    anchors = {0: onset, len(script): speech_end}
    for i, j, n in matcher.get_matching_blocks():
        for offset in range(n):
            _, begin, stop = expected[i + offset]
            _, first, last = actual[j + offset]
            lo, hi = intervals[first][0], intervals[last - 1][1]
            for index, value in zip(range(begin, stop), np.linspace(lo, hi, stop - begin + 1)[:-1]):
                if index and onset < value < speech_end:
                    anchors[index] = float(value)
    positions = sorted(anchors)
    boundaries = np.interp(np.arange(len(script) + 1), positions, [anchors[i] for i in positions])
    return script, np.maximum.accumulate(boundaries), anchors, matcher.ratio()


def cue_rows(cues, script, bounds, anchors, frames):
    rows = []
    cursor = 0
    for cue in cues:
        phrase = words(cue.phrase)
        first = next((i for i in range(cursor, len(script)) if script[i:i + len(phrase)] == phrase), None)
        if first is None:
            raise ValueError(f"Phrase missing or out of order in the narration: {cue.phrase}")
        cursor = first + len(phrase)
        start = int(round(float(bounds[first]) * FPS))
        speech_end = int(round(float(bounds[cursor]) * FPS))
        hold = max(round(0.72 * FPS), min(round(3.5 * FPS), speech_end - start + round(0.44 * FPS)))
        rows.append({**asdict(cue), "start_frame": start, "end_frame": min(frames, start + hold),
                     "spoken_start_s": round(float(bounds[first]), 3),
                     "interpolated_words": min(abs(first - i) for i in anchors)})
    for row, following in zip(rows, rows[1:]):
        row["end_frame"] = min(row["end_frame"], following["start_frame"])
    for row in rows:
        if row["end_frame"] <= row["start_frame"]:
            raise ValueError(f"Overlapping or empty cue: {row['phrase']}")
    return rows


def display(text):
    for spoken, written in SPELLINGS.items():
        text = re.sub(rf"\b{re.escape(spoken)}\b", written, text, flags=re.IGNORECASE)
    return text


def captions(text, times):
    tokens = list(WORD.finditer(text))
    i = 0
    while i < len(tokens):
        start = tokens[i].start()
        split = i
        value = ""
        for end in range(i + 1, len(tokens) + 1):
            if end < len(tokens) and not any(char.isspace() for char in text[tokens[end - 1].end():tokens[end].start()]):
                continue
            stop = tokens[end].start() if end < len(tokens) else len(text)
            trial = display(text[start:stop].strip())
            if split > i and len(textwrap.wrap(trial, width=42)) > 2:
                break
            split, value = end, trial
            seconds = times[end] - times[i]
            if seconds >= 5.1 or (seconds > 1.0 and trial.endswith((".", "!", "?"))):
                break
        if split == i:
            raise ValueError(f"Could not split captions at {text[start:]}")
        yield times[i], times[split], "\n".join(textwrap.wrap(value, width=42))
        i = split


def stamp(seconds):
    seconds, ms = divmod(round(seconds * 1000), 1000)
    minutes, sec = divmod(seconds, 60)
    hours, mins = divmod(minutes, 60)
    return f"{hours:02}:{mins:02}:{sec:02},{ms:03}"


def main(narration, asr_dir):
    from faster_whisper import WhisperModel

    audio = narration / "voz_en.m4a"
    timing = json.loads((narration / "timing.json").read_text(encoding="utf-8"))
    starts = [float(time) for time, _ in timing["scenes"]] + [float(timing["duration"])]
    pcm = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-i", str(audio), "-ar", str(RATE),
        "-ac", "1", "-f", "f32le", "-"
    ]), dtype="<f4")
    asr = WhisperModel(str(asr_dir), local_files_only=True, device="cpu", compute_type="int8", cpu_threads=4)
    schedules, subtitles = [], []
    for number, (entry, cues) in enumerate(zip(timing["alignment"], CUES, strict=True)):
        start, stop = starts[number:number + 2]
        clip = pcm[round(start * RATE):round(stop * RATE)]
        script, times, anchors, ratio = align(asr, clip, entry["text"], entry["onset_seconds"], entry["tail_seconds"])
        if ratio < 0.58:
            raise ValueError(f"Low word alignment for scene {number + 1}: {ratio:.0%}")
        rows = cue_rows(cues, script, times, anchors, round((stop - start) * FPS))
        schedules.append({"title": entry["title"], "word_match": round(ratio, 3), "cues": rows})
        subtitles.extend((start + lo, start + hi, text) for lo, hi, text in captions(entry["text"], times))
        print(f"{number + 1:02} {entry['title']} / {len(rows)} cues / {ratio:.0%} word match", flush=True)
    if any(not 0 <= start < end <= starts[-1] for start, end, _ in subtitles):
        raise ValueError("Invalid caption interval")
    with audio.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    (narration / "destaques.json").write_text(json.dumps({"fps": FPS, "audio_sha256": digest,
        "scenes": schedules}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (narration / "captions.en.srt").write_text("\n\n".join(
        f"{i}\n{stamp(lo)} --> {stamp(hi)}\n{text}" for i, (lo, hi, text) in enumerate(subtitles, 1)
    ) + "\n", encoding="utf-8")
    print(f"{sum(len(row['cues']) for row in schedules)} visual cues, {len(subtitles)} captions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--narracao", type=Path, required=True)
    parser.add_argument("--modelo-asr", type=Path, required=True, help="Local faster-whisper model directory.")
    args = parser.parse_args()
    main(args.narracao, args.modelo_asr)
