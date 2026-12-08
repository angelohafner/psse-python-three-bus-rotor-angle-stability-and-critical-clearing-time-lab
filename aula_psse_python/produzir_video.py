"""Render the English PSS/E Python course from its editable lab and native receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pygments import lex
from pygments.lexers import PowerShellLexer, PythonLexer
from pygments.token import Comment, Keyword, Number, String


HERE = Path(__file__).resolve().parent
WORK = HERE / "_construcao"
FPS = 25
BG, INK, MUTED = "#eef4f8", "#172e43", "#415d70"
TEAL, TINT, PANEL = "#00868b", "#94e2dd", "#11293e"
MOVIE = HERE / "psse_with_python_from_scratch_en.mp4"
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl"))
import matplotlib.image  # registers mpl.image for TexManager
from matplotlib.colors import to_rgb
from matplotlib.texmanager import TexManager


@dataclass(frozen=True)
class Scene:
    title: str
    subtitle: str
    narration: str
    label: str = ""
    code: tuple[str, ...] = ()
    note: str = ""
    math: str = ""
    image: Path | None = None
    chapter: str = ""


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def duration_rows(summary):
    states = {"estável": "Stable", "instável": "Unstable", "indeterminado": "Undetermined"}
    return tuple(f"{row['duracao_medida_ms']:8.3f} ms    {states[row['classificacao']]}"
                 for row in summary["ensaios"])


def scenes(summary, source, report, exercise):
    cct = summary["cct"][-1]
    proof = "Recorded run of the from-scratch lab" if source == HERE / "resultados" else "Archived PSS/E reference for the same network"
    names = tuple(f"# {row['barra']}   {row['p_mw']:6.2f}   {row['q_mvar']:6.2f}   {row['v_pu']:.4f}"
                  for row in summary["fluxo_de_potencia"])
    before, during, after = (HERE / "figuras" / f"unifilar_video_{state}.png"
                             for state in ("pre_falta", "durante_falta", "pos_falta"))
    return [
        Scene("Build a PSS®E study in Python", "From an empty network to a transient stability report",
              "Let's build a power system from an empty P S S E case. We'll wire up two generators and a load, put them "
              "through a three phase short circuit, and find out how long the fault can stay on before the rotors slip out of step. "
              "Then we'll turn the results into a report you can reproduce with one command.",
              image=HERE / "figuras/unifilar_pre_falta.png", chapter="The three-bus challenge"),
        Scene("Select the Python interpreter", "PowerShell · open in the project folder",
              "Start with the Python interpreter supported by your P S S E installation. For this lab that's Python three eleven, "
              "sixty-four bit, with P S S E thirty-five point six. Point the variable at your executable, verify its version, "
              "and install NumPy and Matplotlib in that same interpreter if they're missing.",
              "PowerShell", (r'$py311 = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"',
                              "& $py311 --version", "", "& $py311 -m pip install numpy matplotlib"),
              "Adjust the interpreter path for your machine. Running psspy requires a compatible licensed installation.",
              chapter="Set up the psspy environment"),
        Scene("Initialize the engine", "laboratorio_psse.py · simulator and error handling",
              "The lab adds the P S S P Y three eleven directory, imports the installed release, and initializes a small bus table. "
              "Check the integer return code from each call. When a command fails, the action name and error code tell you exactly "
              "where to start debugging.",
              "Python · API calls in the lab", ("import psse3506", "import psspy", "",
                        "checked(psspy.psseinit(100), 'Initialize PSS/E')", "",
                        "# checked(...) raises an error when IERR is nonzero."),
              "PSS/E startup and solver diagnostics are written to the execution log."),
        Scene("Start an empty case and add buses", "laboratorio_psse.py · build the power-flow network",
              "Create an empty case on a one hundred M V A base. Then add bus one oh one as P V, bus one oh two as the intermediate "
              "fault bus, and bus two oh one as the swing reference. The bus type controls which quantities the power flow solves. "
              "All three buses have the same nominal voltage.",
              "Python · the first equipment loop", (
                  'p.newcase_2([-1, -1], 100.0, 60.0,',
                  '            "ROTOR ANGLES", "PYTHON LAB")',
                  "",
                  'BUSES = ((101, "G1",    2, 1.03),',
                  '         (102, "FAULT", 1, 1.00),',
                  '         (201, "G2",    3, 1.02))',
                  "for bus, name, code, v in BUSES:",
                  "    ints = [code, 1, 1, 1]",
                  "    reals = [230.0, v, 0.0, 1.1, 0.9,",
                  "             1.1, 0.9]",
                  "    p.bus_data_4(bus, 0, ints, reals, name)"),
              "Bus types: 1 = PQ, 2 = PV, 3 = swing.",
              r"$S_{\mathrm{base}}=100\,\mathrm{MVA}\qquad f_0=60\,\mathrm{Hz}\qquad V_{\mathrm{base}}=230\,\mathrm{kV}$",
              image=before, chapter="Build the network from scratch"),
        Scene("Add generation and demand", "Voltage setpoints, machine bases and power injections",
              "Use Plant Data for the regulated voltage and Machine Data for the generator. Attach a machine to bus one oh one "
              "and a second one to bus two oh one. Notice that the machine bases are different. Finally, add the real and reactive "
              "demand at bus two oh one with Load Data.",
              "Python · equipment creation calls", (
                    "# For each machine at bus 101 or 201:",
                    "p.plant_data_4(bus, 0, [0, 0],",
                    "               [setpoint, 100.0])",
                    'p.machine_data_4(bus, ident, ints, reals, "")',
                    "",
                    'bus, ident = 201, "1"',
                    "status = [1, 1, 1, 1, 1, 0, 0]",
                    "demand = [140.0, 25.0] + [0.0] * 6",
                    'p.load_data_6(bus, ident, status, demand, "")'),
              "Generator MBASE values are 100 MVA at bus 101 and 200 MVA at bus 201.",
              r"$P_L=140\,\mathrm{MW}\qquad Q_L=25\,\mathrm{MVAr}$", image=before),
        Scene("Connect the three branches", "A direct route and a second path through the fault bus",
              "Add the branch from one oh one to one oh two, and another from one oh two to two oh one. A third branch connects "
              "the generator buses directly. Keep each circuit I D explicit. We need it when checking which lines remain energized "
              "after clearing.",
              "Python · branch identifiers and reactances", (
                  'LINES = ((101, 102, "1", 0.05, "FAULT A"),',
                  '         (102, 201, "1", 0.40, "FAULT B"),',
                  '         (101, 201, "1", 0.45, "DIRECT"))',
                  "",
                  "for first, last, ident, x, name in LINES:",
                  "    p.branch_data_3(",
                  "        first, last, ident, x=x,",
                  "        ratings=[150.0] * 12, namear=name)"),
              "All branch reactances use the system base.", image=before),
        Scene("Solve and inspect the power flow", "A verified operating point is the starting point for dynamics",
              "Run the full Newton power flow and confirm convergence before continuing. Read generator power and bus voltage "
              "back from the simulator. Save the solved case as a S A V and export a R A W for inspection and exchange. "
              "These are the measured values at the generator buses.",
              "Python · solve and export", (
                     "p.fnsl([0, 0, 0, 1, 1, 0, 99, 0])",
                     'checked(p.solved(), "Confirm convergence")',
                     "p.save(str(sav))",
                     "p.rawd_2(0, 1, [1, 1, 1, 0, 0, 0, 0],",
                     "         0, str(raw))",
                     "",
                     "# Bus      MW     MVAr     V (pu)", *names),
              "Solved generator outputs and bus voltages from the lab run.",
              image=before, chapter="Solve and validate the power flow"),
        Scene("Convert the case for dynamics", "Static load and generator data become dynamic network inputs",
              "Now prepare the network for a time-domain run. Convert the load to constant impedance, convert the generators, "
              "then order, factor, and solve the converted network. Load the two classical machine models from the D Y R "
              "written by the script. The model rows specify inertia and damping for each machine.",
              "Python · dynamic setup", (
                    "for stage in (1, 2, 3):",
                    "    p.conl(0, 1, stage, [0, 0],",
                    "           [0.0, 100.0, 0.0, 100.0])",
                    "p.cong(0)",
                    "p.ordr(0)", "p.fact()", "p.tysl(0)", "",
                    'p.dyre_new([1, 1, 1, 1], str(dyr),',
                    '           "", "", "")'),
              "Use the same converted case and parameters for every trial.",
              r"$H_1=4\,\mathrm{s},\quad H_2=5\,\mathrm{s}\qquad D_1=8,\quad D_2=10$",
              image=before, chapter="Configure dynamics and output channels"),
        Scene("Choose channels and save a snapshot", "Rotor angles, speeds, electrical powers and fault-bus voltage",
              "Select machine channels for both rotors, then add the voltage at the fault bus. Save a snapshot once. Each run "
              "restores that same snapshot and the converted S A V. That's what makes the stable and unstable trials comparable.",
              "Python · channels and snapshot", (
                  "# ANGLE, SPEED and PELEC for G1 and G2",
                  "p.machine_array_channel(",
                  "    [channel, quantity, bus], ident, label)",
                  "",
                  'p.voltage_channel([7, -1, -1, 102], "V102")',
                  "p.snap([-1, -1, -1, -1, -1], str(snapshot))",
                  "",
                  "p.case(str(converted))",
                  "p.rstr(str(snapshot))",
                  "p.strt_2([0, 0], str(outfile))"),
              "Restore the converted case and snapshot before opening a fresh .out file.",
              image=before),
        Scene("Define the fault-clearing event", "Apply the fault at one second, then open the faulted route",
              "The event starts at one second. Add the requested duration to get the clearing time. At clearing, isolate bus "
              "one oh two by opening both lines incident to it. The direct line remains in service. We'll use this same sequence "
              "for the short and long faults.",
              "Python · select the location and duration", (
                  'fault_bus = cfg["barra_em_falta"]  # 102',
                  't_fault = cfg["aplicacao_s"]       # 1.000 s',
                  "",
                  "# Nominal clearing targets",
                  "for duration_ms in (280, 530):",
                  "    duration = duration_ms / 1000",
                  "    t_clear = t_fault + duration"),
              "Nominal clearing times are 1.280 s and 1.530 s. PSS®E records the achieved event times.",
              math=r"$t_c=t_f+\Delta t_{\mathrm{fault}}\qquad t_f=1.000\,\mathrm{s}$",
              image=during, chapter="Simulate the short circuit"),
        Scene("Run, clear and verify the trips", "The same call sequence is used for every duration",
              "Run to the fault time and apply a solid three phase fault. Advance to the clearing time, remove the fault, "
              "and trip the bus at the same simulation instant. Read branch status to confirm the intended topology, then finish "
              "the run at fifteen seconds. The script records the achieved times on the integration grid.",
              "Python · integration and switching", (
                 "pause_margin = dt / 4",
                 "p.run(0, t_fault - pause_margin, 0, 1, 0)",
                 '_, t_apply = p.dsrval("TIME", 0)',
                 "p.dist_bus_fault(fault_bus, 1, 0.0,",
                 "                 [0.0, -2e11])",
                 "",
                 "t_pause = t_apply + duration - pause_margin",
                 "p.run(0, t_pause, 0, 1, 0)",
                 '_, t_clear = p.dsrval("TIME", 0)',
                 "p.dist_clear_fault(1)",
                 "p.dist_bus_trip(fault_bus)"),
              "Clear the short and trip bus 102 at the same simulation time.",
              image=during),
        Scene("Inspect the post-fault network", "The bus trip removes both lines on the faulted route",
              "Here's the network after the trip. The route through bus one oh two is open at both sections. "
              "The direct line still links the generators and the load remains connected. The code checks these states "
              "before it advances the simulation.",
              "Python · read the branch status", (
                  'for branch in cfg["trechos_a_isolar"]:',
                  '    ierr, status = p.brnint(*branch, "STATUS")',
                  '    if ierr or status != 0:',
                  '        raise RuntimeError(f"Trip failed: {branch}")',
                  "",
                  'direct = cfg["circuito_remanescente"]',
                  'ierr, status = p.brnint(*direct, "STATUS")',
                  'if ierr or status != 1:',
                  '    raise RuntimeError("Direct line opened")',
                  "p.run(0, 15.0, 0, 1, 0)"),
              "PSS®E reports 0 for out of service and 1 for in service.", image=after),
        Scene("Run the complete lab", "Build the network, execute the cases and sweep the clearing duration",
              "Now run the complete lab from PowerShell. The Python script assembles the case, solves it, sets up dynamics, "
              "and runs the disturbance sequence. Watch the progress log while the engine initializes. After it finishes, look "
              "for the solved case, channel files, summary and trial table in the output directory.",
              "PowerShell · choose a fresh output directory", (r"& $py311 -X utf8 -B -u .\aula_psse_python\laboratorio_psse.py --saida .\aula_psse_python\minha_simulacao", "",
                   "Native batch results [achieved fault duration]", *duration_rows(summary)),
              "The requested durations are rounded to the time grid of the simulator.", chapter="Execute and compare the trials"),
        Scene("Read the .out and unwrap the angles", "Read rotor channels once and export reusable CSV tables",
              "Dyntools reads the native channels. Preserve both rotor angles and subtract them to get the relative angle. "
              "Unwrap the result before measuring a complete electrical turn. The short fault settles. In the long fault, "
              "the relative angle keeps advancing and the machines lose synchronism.",
              "Python · from a native channel file to analysis arrays", ("from dyntools import CHNF", "_, labels, data = CHNF(str(path), outvrsn=0).get_data()", "",
                    "theta = samples['angle_g1_deg'] - samples['angle_g2_deg']",
                    "delta = np.unwrap(theta, period=360.0)"),
              "A full relative electrical turn is the pole-slip criterion used in this case.",
              r"$\Delta\delta=\mathrm{unwrap}(\delta_1-\delta_2)$"),
        Scene("Compare stable and unstable swings", proof,
              "Look at the yellow fault intervals and the relative angle below the individual angles. For the shorter fault, "
              "the rotors swing and resynchronize. With a longer clearing time, the separation reaches a full electrical turn. "
              "This signal makes the difference between a large stable swing and a pole slip visible.", image=report / "angulos.png"),
        Scene("Bracket the critical clearing time", "Sweep the duration, then bisect the stable-to-unstable interval",
              "Use the same operating point and switching sequence for every sweep. Find a stable trial and an unstable trial, "
              "then test the midpoint. Repeat until the remaining interval is one fine integration step wide. The reported estimate "
              "is the midpoint of that final bracket.",
              "PSS®E sweep · achieved durations", (
                  f"Last stable duration       {cct['limite_estavel_ms']:.3f} ms",
                  f"First unstable duration    {cct['limite_instavel_ms']:.3f} ms",
                  f"Midpoint estimate          {cct['estimativa_ms']:.3f} ms",
                  f"Fine integration step      {cct['passo_ms']:.3f} ms"),
              "The estimate applies to this operating point, fault and clearing sequence.",
              r"$t_{\mathrm{crit}}\approx\frac{t_{\mathrm{stable}}+t_{\mathrm{unstable}}}{2}$",
              chapter="Estimate the critical clearing time"),
        Scene("Build the engineering report", "Combine time series, sweep results and metadata",
              "The report builder reads the exported C S V series and the J S O N summary. The time series produces the angle plots. "
              "The sweep table tells you how the critical interval was found. Keep the fault settings, applied times, final outcome "
              "and diagnostics together so another student can review your run.",
              "Python · minimal example using the exported data", (
                  'data = np.genfromtxt(out_dir / "estavel.csv", delimiter=",", names=True)',
                  'ax.plot(data["t_s"], data["delta_g1_g2_deg"])', 'fig.savefig(out_dir / "relative_angle.png")', "",
                  'summary = json.loads((out_dir / "resumo.json").read_text(encoding="utf-8"))',
                  'cct = summary["cct"][-1]["estimativa_ms"]'),
              "The provided builder checks the inputs and generates a fuller HTML report.",
              chapter="Generate plots, CSV data and a report"),
        Scene("Export and open the report", "Use the batch output folder as the input for reporting",
              "Run the report builder, then open report dot H T M L. Start with the solved voltages and power balance, then compare "
              "the fault timings, rotor angles and the clearing-time bracket. The angle plots and sweep plot are saved beside the "
              "report for reuse in your own lab write-up.",
              "PowerShell · generate the HTML report", (
                 r"& $py311 -B .\aula_psse_python\gerar_relatorio.py --resultados .\aula_psse_python\minha_simulacao", "",
                 r"# Open minha_simulacao\relatorio\relatorio.html", "# Graphs: angulos.png and varredura.png"),
              "The plots and report can be regenerated from the exported tables."),
        Scene("Change the duration and predict the result", "Hands-on exercise · keep the circuit and clearing sequence fixed",
              "Your turn! Predict the outcome for three hundred eighty and four hundred thirty milliseconds. Run both durations "
              "in a new output directory, build a second report, and verify your prediction against the relative angle. "
              "Then use Python to try two durations closer to the boundary and explain the difference.",
              "PowerShell · start the student exercise", (
                  r"$folder = '.\aula_psse_python'",
                  '$lab = Join-Path $folder laboratorio_psse.py',
                  '$out = Join-Path $folder meu_exercicio',
                  "",
                  "$options = '--duracoes-ms', 380, 430,",
                  "           '--saida', $out",
                  "& $py311 -B $lab @options", "",
                  *(f"# {row.strip()}" for row in
                    (duration_rows(exercise) if exercise else ("380 ms    Predict the response", "430 ms    Predict the response")))),
              "Keep the CSVs, plots and reported timing bracket with your conclusions.",
              image=during, chapter="Exercise - vary the fault duration"),
    ]


def font(size, face="segoeui.ttf"):
    return ImageFont.truetype(str(FONT / face), size)


def code_panel(draw, scene, box, shared):
    left, top, right, bottom = box
    inset = 36
    draw.rounded_rectangle(box, 28, fill=PANEL)
    draw.text((left + inset, top + 30), scene.label, font=font(30, "segoeuib.ttf"), fill=TINT)
    face = "consola.ttf"
    size = 32 if shared else 31
    limit = right - left - 2 * inset
    monospace = font(size, face)
    while max(monospace.getlength(line) for line in scene.code) > limit:
        size -= 1
        monospace = font(size, face)
    lexer = PowerShellLexer() if scene.label.startswith("PowerShell") else PythonLexer()
    stride = 47 if shared else 57
    # Center the snippet in the space below the heading, including short examples.
    row_units = sum(1 if line else 0.52 for line in scene.code)
    first_row = top + 102
    if shared:
        first_row += max(0, (bottom - first_row - row_units * stride - 28) / 2)
    y = first_row
    for line in scene.code:
        x = left + inset
        for token, value in lex(line, lexer):
            color = "#eef5fa"
            if token in Comment:
                color = "#9ec7d4"
            elif token in Keyword:
                color = "#c2b3fa"
            elif token in Number or token in String:
                color = "#f3cf86"
            value = value.rstrip("\n")
            draw.text((x, round(y)), value, font=monospace, fill=color)
            x += monospace.getlength(value)
        y += stride if line or not shared else stride * 0.52


def place_figure(canvas, path, box):
    left, top, right, bottom = box
    with Image.open(path) as source:
        figure = source.convert("RGBA")
    figure.thumbnail((right - left, bottom - top), Image.Resampling.LANCZOS)
    x = left + (right - left - figure.width) // 2
    y = top + (bottom - top - figure.height) // 2
    canvas.paste(figure, (x, y), figure)


def main_frame(scene):
    canvas = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, 1920, 14), fill=TEAL)
    title_font = font(57, "segoeuib.ttf")
    d.text((78, 48), scene.title, font=title_font, fill=INK)
    d.text((82, 133), scene.subtitle, font=font(29), fill=MUTED)
    shared = bool(scene.image and scene.code)
    if shared:
        bottom = 879 if scene.math else 917
        code_panel(d, scene, (78, 213, 932, bottom), shared=True)
        d.rounded_rectangle((958, 213, 1842, bottom), 28, fill="white")
        place_figure(canvas, scene.image, (969, 229, 1831, bottom - 16))
    elif scene.image:
        place_figure(canvas, scene.image, (80, 185, 1840, 1035))
    else:
        bottom = 835 if scene.math else 892
        code_panel(d, scene, (78, 222, 1842, bottom), shared=False)
    if scene.math:
        rgba = TexManager.get_rgba(scene.math, fontsize=33, dpi=110, rgb=to_rgb(INK))
        formula = Image.fromarray(np.round(rgba * 255).astype(np.uint8))
        canvas.paste(formula, ((1920 - formula.width) // 2, 909 if shared else 863), formula)
    if scene.note:
        d.text((82, 1010 if scene.math else 962), scene.note, font=font(27), fill=MUTED)
    return canvas


def run(*args):
    subprocess.run([str(p) for p in args], check=True)


def ffmpeg(*args):
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args)


def render(frame, part, frame_count):
    ffmpeg("-loop", "1", "-framerate", FPS, "-i", frame, "-frames:v", frame_count, "-an",
           "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", part)


def assemble(narration, movie):
    WORK.mkdir(exist_ok=True)
    source = HERE / "resultados"
    report = source / "relatorio"
    if not (source / "resumo.json").exists():
        source = HERE.parent / "resultados_nativos"
        report = HERE / "relatorio_exemplo"
    exercise = HERE / "exercicio/resumo.json"
    plan = scenes(read(source / "resumo.json"), source, report, read(exercise) if exercise.exists() else None)
    timing = read(narration / "timing.json")
    if [title for _, title in timing["scenes"]] != [scene.title for scene in plan]:
        raise ValueError("The recorded narration must match the scene order.")
    times = np.array([t for t, _ in timing["scenes"]] + [timing["duration"]])
    frames_at_cut = np.rint(times * FPS).astype(int)
    frame_counts = np.diff(frames_at_cut)
    if times[0] != 0 or not np.allclose(times * FPS, frames_at_cut, rtol=0, atol=1e-7) or np.any(frame_counts <= 0):
        raise ValueError(f"Scene cuts must start at zero and align to the {FPS} fps frame grid.")
    with TemporaryDirectory(prefix="video_", dir=WORK) as folder:
        tmp = Path(folder)
        frames = [tmp / f"scene_{n:02d}.png" for n in range(len(plan))]
        clips = [frame.with_suffix(".mkv") for frame in frames]
        for scene, frame in zip(plan, frames, strict=True):
            main_frame(scene).save(frame)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(render, frames, clips, frame_counts))
        chapters = [(times[i], scene.chapter) for i, scene in enumerate(plan) if scene.chapter]
        chapter_file = tmp / "chapters.txt"
        metadata = [";FFMETADATA1", "title=PSS/E with Python - From an empty case to a transient stability report"]
        for (begin, title), (end, _) in zip(chapters, [*chapters[1:], (times[-1], "")], strict=True):
            metadata.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(begin * 1000)}",
                             f"END={round(end * 1000)}", f"title={title}"])
            print(f"{begin:7.2f} s  {title}", flush=True)
        chapter_file.write_text("\n".join(metadata) + "\n", encoding="utf-8")
        playlist = tmp / "video.ffconcat"
        playlist.write_text("".join(f"file '{clip.as_posix()}'\n" for clip in clips), encoding="utf-8")
        ffmpeg("-f", "concat", "-safe", "0", "-i", playlist, "-i", narration / "voz_en.m4a",
               "-f", "ffmetadata", "-i", chapter_file, "-map", "0:v:0", "-map", "1:a:0",
               "-map_metadata", "2", "-map_chapters", "2", "-c", "copy",
               "-metadata:s:a:0", "language=eng", "-movflags", "+faststart", movie)
        (WORK / "timing.json").write_text(json.dumps({"source": str(source), "duration": times[-1],
                             "scenes": [(float(t), s.title) for t, s in zip(times, plan)], "chapters": chapters}, indent=2),
                             encoding="utf-8")
    print(movie, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--narracao", type=Path, default=HERE / "narracao")
    parser.add_argument("--saida", type=Path, default=MOVIE)
    args = parser.parse_args()
    assemble(args.narracao, args.saida)
