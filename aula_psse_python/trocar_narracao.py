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
STAGING = HERE / "_construcao" / "narracao_neural"
MODEL_DIR = HERE / "_construcao" / "voz_neural"
MODEL_NAME = "KittenTTS Mini 0.8"
VOICE = "Kiki"
SPEED = 1.0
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
     "How long can a three-phase short circuit last before these two generators fall out of step? We'll build the network "
     "in Python, simulate the fault, and turn the rotor angles into a report anyone can reproduce."),
    ("Select the Python interpreter",
     "Open PowerShell in your project folder and point this variable at Python three eleven. Use the sixty-four-bit "
     "interpreter matched to your version of P double S E. Check the version, then install NumPy and Matplotlib in that "
     "same environment if they're missing."),
    ("Initialize the engine",
     "Start the simulator by importing the installed release and P S S P Y and initializing the bus table. Watch the "
     "return code: zero means the call succeeded. Our checked function stops on errors and tells you which operation failed. "
     "The execution log keeps the details."),
    ("Start an empty case and add buses",
     "Create an empty case on a hundred M V A base and loop over three bus records. Bus one oh one holds the P V generator. "
     "The fault will hit one oh two. Bus two oh one is the swing bus. All three operate at two hundred thirty kilovolts."),
    ("Add generation and demand",
     "Plant data sets the regulated voltage. Machine data adds each generator and sets its own M V A base. Then place our "
     "load at bus two oh one. That's a hundred forty megawatts and twenty-five megavars of demand."),
    ("Connect the three branches",
     "Connect two branches through bus one oh two and a third directly between the generators. The Python "
     "loop gives each branch a circuit I D and its reactance. Keep those I Ds: you'll use them to check the trips."),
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
     "Advance to the scheduled fault time and apply the fault before running to the clearing time. Remove the fault and trip the bus at the same simulation "
     "instant. Check all three branch statuses and run to fifteen seconds. Read back the achieved times from the integration grid."),
    ("Inspect the post-fault network",
     "After clearing, both sections of the faulted route are open. The direct line still connects the "
     "generators, and the load remains at bus two oh one. The branch status checks prove the switching matched this diagram."),
    ("Run the complete lab",
     "Run this PowerShell command with a fresh output folder. Python builds the network from scratch, solves it, sets up "
     "dynamics, and runs the fault sequence. Follow the execution log. The finished run leaves a solved case, native channel "
     "files, and results for both clearing times."),
    ("Read the .out and unwrap the angles",
     "Read the native dot out file with Dyntools. Subtract the two rotor angles and unwrap the difference so you can track "
     "their separation continuously, even through a full turn. Keep both individual angles, then export the arrays to C S V."),
    ("Compare stable and unstable swings",
     "Watch the swing die away after the short fault, while the long fault drives the rotor angles farther apart. The marked "
     "point is their first full electrical turn relative to each other. You've just spotted a pole slip!"),
    ("Bracket the critical clearing time",
     "Find one stable fault duration and one unstable duration. Test the midpoint and keep the half that still contains the "
     "transition. The fine sweep puts the limit at just over four hundred and nine milliseconds for this operating point "
     "and switching sequence."),
    ("Build the engineering report",
     "Plot the rotor angles from the channel C S Vs, and read the clearing-time estimate from the J S O N summary. Include "
     "the power flow, fault settings, and achieved event times. That gives another student everything they need to check your run."),
    ("Export and open the report",
     "Run the report builder and open the H T M L file. Check the solved voltages and power balance first. Then review the rotor "
     "curves and clearing-time bracket. The builder saves both plots next to the report, ready for your write-up."),
    ("Change the duration and predict the result",
     "Predict what happens if you let the fault run for three hundred eighty or four hundred thirty milliseconds. Run both "
     "in a new directory and check the relative angle for pole slip. Then try two durations closer to the boundary. "
     "If a slip appears, record when it happens."),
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
