"""Render the English narration with local KittenTTS model files."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import subprocess
import wave

import numpy as np


HERE = Path(__file__).resolve().parent
STAGING = HERE / "_construcao" / "narracao_guiada"
MODEL_DIR = HERE / "_construcao" / "voz_neural"
MODEL_NAME = "KittenTTS Mini 0.8"
VOICE = "Jasper"
SPEED = 0.97
FPS = 25
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
WINDOW = SAMPLE_RATE // 100
ONSET_SAMPLES = round(0.080 * SAMPLE_RATE)
TAIL_SAMPLES = round(0.200 * SAMPLE_RATE)
EDGE_GUARD = round(0.030 * SAMPLE_RATE)
RMS_THRESHOLD = 32768 * 10 ** (-48 / 20)

SCRIPT = (
    ("Build a PSS®E study in Python",
     "How long can these two generators stay in step during a three-phase short circuit? We'll build this network in Python, "
     "put a fault on bus one oh two, and see how the clearing time changes the rotor angles. Let's get into it!"),
    ("Select the Python interpreter",
     "Open PowerShell in your project folder and point this variable at Python three eleven. Use the sixty-four-bit "
     "interpreter matched to your version of P double S E. Check the version, then install NumPy and Matplotlib in that "
     "same environment if they're missing."),
    ("Initialize the engine",
     "Import the installed release and P S S P Y. Initialize the bus table. A zero return code means the call succeeded. "
     "Our checked function stops on errors and tells you which operation failed. "
     "The execution log keeps the details."),
    ("Start an empty case and add buses",
     "Create an empty case on a hundred M V A base and loop over three bus records. Bus one oh one holds the P V generator. "
     "The fault will hit one oh two. Bus two oh one is the swing bus. All three operate at two hundred thirty kilovolts."),
    ("Add generation and demand",
     "Plant data sets the regulated voltage. Machine data creates the generators. G one goes on bus one oh one, and G two "
     "goes on bus two oh one. Then load data adds a hundred forty megawatts and twenty-five megavars at bus two oh one."),
    ("Connect the three branches",
     "From bus one oh one to bus one oh two, that's the first branch. From bus one oh two to bus two oh one, that's the second. "
     "The direct line connects the two generator buses. Each row gives Python the circuit I D and the reactance."),
    ("Solve and inspect the power flow",
     "Run Newton power flow and check that it converged. The generators share the active load, and the generator bus voltages "
     "match their setpoints. Save the solved case and export the raw data. Then reopen the exported file to verify it."),
    ("Convert the case for dynamics",
     "Convert the load to constant impedance and convert the generators for dynamics. Order, factor, and solve that network. "
     "Then read the classical machine models from the generated D Y R file. Each machine's inertia and damping shape the "
     "rotor response."),
    ("Choose channels and save a snapshot",
     "Set up channels for rotor angles and speeds, electrical powers, and the voltage at the fault bus. Save them in a snapshot. "
     "Before each trial, restore that snapshot with the converted case. Then start a fresh dot out file for the native results."),
    ("Define the fault-clearing event",
     "At one second into the run, apply a solid three-phase short circuit at bus one oh two. Add the fault duration to get the "
     "clearing time. That's when both lines incident to the fault bus open. The direct route stays energized."),
    ("Run, clear and verify the trips",
     "Run to the fault time and read the actual start time. Apply the solid fault, then advance to the clearing time. "
     "Read the actual clearing time. Clear the fault and trip bus one oh two at that same instant."),
    ("Inspect the post-fault network",
     "Look at the two open sections. The direct line still connects G one and G two, and the load stays connected at bus "
     "two oh one. Check branch status zero for the open lines and one for the direct line. Now finish the run at fifteen seconds."),
    ("Run the complete lab",
     "Run this PowerShell command with a fresh output folder. Python builds the network, solves it, and runs the fault sequence. "
     "Look at these two results. The two hundred eighty millisecond case stays stable. The five hundred thirty millisecond case loses synchronism."),
    ("Read the .out and unwrap the angles",
     "Read the native dot out file with Dyntools. Subtract the two rotor angles and unwrap the difference so you can track "
     "their separation continuously, even through a full turn. Keep both individual angles, then export the arrays to C S V."),
    ("Compare stable and unstable swings",
     "Look at the shaded fault intervals. Clear after two hundred eighty milliseconds, and the relative angle swings and settles. "
     "Wait five hundred thirty milliseconds, and the separation keeps growing. At this dot the rotors have separated by one full electrical turn. "
     "That's the first pole slip!"),
    ("Bracket the critical clearing time",
     "Find one stable fault duration and one unstable duration. Test the midpoint and keep the half that still contains the "
     "transition. When that gap is one fine integration step wide, the midpoint estimate is just over four hundred and nine milliseconds."),
    ("Build the engineering report",
     "Read the stable case C S V. Plot the relative rotor angle against time and save the figure. Open the J S O N summary, "
     "then take the clearing-time estimate from the final sweep entry. Now we have the data for the engineering report."),
    ("Export and open the report",
     "Run the report builder and open the H T M L file. That's where the solved voltages, rotor curves, and clearing-time bracket "
     "come together. Look beside the report for the angle plot and sweep plot. You can use both figures in your write-up."),
    ("Change the duration and predict the result",
     "Let's test your prediction with a fault on bus one oh two. Try three hundred eighty milliseconds, then four hundred thirty "
     "milliseconds. Run both in a new directory. Compare the stable and unstable results. Then choose two durations closer to the boundary "
     "and check the relative rotor angles."),
)


def ffmpeg(*args, capture=False):
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
                            check=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout


def audible_range(pcm):
    """Measure speech edges with 10 ms RMS windows and a -48 dBFS threshold."""
    blocks = np.pad(pcm.astype(np.float64), (0, -pcm.size % WINDOW)).reshape(-1, WINDOW)
    active = np.flatnonzero(np.sqrt(np.mean(blocks * blocks, axis=1)) >= RMS_THRESHOLD)
    if active.size == 0:
        raise ValueError("No speech signal found")
    return int(active[0] * WINDOW), min(int((active[-1] + 1) * WINDOW), pcm.size)


def record_scene(item, model, voice, cache):
    index, (title, text) = item
    key = sha256(text.encode("utf-8")).hexdigest()[:16]
    wav = cache / f"scene_{index + 1:02d}_{key}.wav"
    if not wav.is_file():
        import soundfile

        pending = wav.with_suffix(".new.wav")
        # The SDK's long-text splitter rewrites punctuation, including question marks.
        samples = model.generate_single_chunk(text, voice=voice, speed=SPEED)
        peak = np.max(np.abs(samples))
        if not np.isfinite(peak) or peak < 0.001:
            raise ValueError(f"Invalid neural audio for scene {index + 1}: {title}")
        samples *= min(0.92 / peak, 1.0)
        soundfile.write(pending, samples, 24_000, subtype="PCM_16")
        pending.replace(wav)
    raw = ffmpeg("-i", wav, "-af", "highpass=f=70", "-ar", SAMPLE_RATE, "-ac", 1,
                 "-f", "s16le", "-", capture=True)
    pcm = np.frombuffer(raw, dtype="<i2")
    first, last = audible_range(pcm)
    clean = pcm[max(0, first - EDGE_GUARD): min(pcm.size, last + EDGE_GUARD)]
    frame_count = math.ceil((ONSET_SAMPLES + clean.size + TAIL_SAMPLES) / SAMPLES_PER_FRAME)
    slot = np.zeros(frame_count * SAMPLES_PER_FRAME, dtype=np.int16)
    slot[ONSET_SAMPLES:ONSET_SAMPLES + clean.size] = clean
    words = len(re.findall(r"\b[\w]+(?:[-'’][\w]+)*\b", text))
    speech_seconds = (last - first) / SAMPLE_RATE
    pace = round(words * 60 / speech_seconds, 1)
    print(f"{index + 1:02d}  {slot.size / SAMPLE_RATE:5.2f}s  {pace:5.1f} WPM  {title}", flush=True)
    return slot, {"scene": index + 1, "title": title, "text": text, "words": words,
                  "speech_seconds": speech_seconds, "window_seconds": slot.size / SAMPLE_RATE, "wpm": pace}


def stage(output, model_dir, voice):
    from kittentts.onnx_model import KittenTTS_1_Onnx

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = model_dir / config["model_file"]
    voices = model_dir / config["voices"]
    model_hashes = {}
    for path in (config_path, weights, voices):
        with path.open("rb") as stream:
            model_hashes[path.name] = file_digest(stream, "sha256").hexdigest()
    model = KittenTTS_1_Onnx(model_path=str(weights), voices_path=str(voices),
                            speed_priors=config.get("speed_priors", {}), voice_aliases=config["voice_aliases"])
    if voice not in model.all_voice_names:
        raise ValueError(f"Unknown KittenTTS voice: {voice}. Available voices: {', '.join(model.all_voice_names)}")

    output.mkdir(parents=True, exist_ok=True)
    settings = json.dumps([model_hashes, voice, SPEED, "single_chunk"], sort_keys=True)
    key = sha256(settings.encode("utf-8")).hexdigest()[:16]
    cache = STAGING / ".samples" / key
    cache.mkdir(parents=True, exist_ok=True)
    clips = [record_scene(item, model, voice, cache) for item in enumerate(SCRIPT)]

    # Keep one gain for every scene and leave headroom for the AAC encode.
    pcm = np.concatenate([clip.astype(np.float64) for clip, _ in clips])
    peak = np.max(np.abs(pcm))
    rms = np.sqrt(np.mean(pcm * pcm))
    gain = min(32767 * 10 ** (-2.5 / 20) / peak, 32767 * 10 ** (-18.5 / 20) / rms)
    track = cache / "track.wav"
    with wave.open(str(track), "wb") as recording:
        recording.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        recording.writeframes(np.rint(pcm * gain).astype("<i2").tobytes())
    audio = output / "voz_en.m4a"
    pending = output / ".voz_en.new.m4a"
    ffmpeg("-i", track, "-c:a", "aac", "-b:a", "160k", "-metadata:s:a:0", "language=eng", pending)
    raw = ffmpeg("-xerror", "-i", pending, "-f", "s16le", "-", capture=True)
    decoded = np.frombuffer(raw, dtype="<i2")

    scenes, alignment = [], []
    start = 0
    for clip, metrics in clips:
        end = start + clip.size
        first, last = audible_range(decoded[start:end])
        metrics.update({"onset_seconds": first / SAMPLE_RATE, "tail_seconds": (clip.size - last) / SAMPLE_RATE})
        if not (0.05 <= metrics["onset_seconds"] <= 0.17 and 0.15 <= metrics["tail_seconds"] <= 0.32):
            raise ValueError(f"Unexpected speech edges after encoding: {metrics}")
        scenes.append([start / SAMPLE_RATE, metrics["title"]])
        alignment.append(metrics)
        start = end
    timing = {"voice": voice, "model": MODEL_NAME, "model_sha256": model_hashes, "offline": True, "speech_speed": SPEED,
              "fps": FPS, "duration": pcm.size / SAMPLE_RATE, "gain_db": round(20 * math.log10(gain), 2),
              "scenes": scenes, "alignment": alignment}
    pending_timing = output / ".timing.new.json"
    pending_timing.write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(audio)
    pending_timing.replace(output / "timing.json")
    print(f"{timing['duration']:.3f} s · {len(scenes)} scenes · {audio}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=STAGING,
                        help="Output directory for voz_en.m4a and timing.json (default: %(default)s)")
    parser.add_argument("--modelo", type=Path, default=MODEL_DIR,
                        help="Directory containing the local ONNX model, voice data and config.json")
    parser.add_argument("--voz", default=VOICE, help="KittenTTS voice name (default: %(default)s)")
    args = parser.parse_args()
    stage(args.saida.resolve(), args.modelo.resolve(), args.voz)


if __name__ == "__main__":
    main()
