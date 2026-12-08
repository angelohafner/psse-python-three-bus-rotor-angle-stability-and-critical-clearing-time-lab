"""Generate an English report from the PSS/E lab's CSV and JSON exports."""

import argparse
import base64
import csv
from html import escape
from io import BytesIO
import json
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import numpy as np


HERE = Path(__file__).resolve().parent
ink, muted, grid = "#172f45", "#485f73", "#dce5ec"
blue, orange, purple, green = "#08718f", "#a33f1b", "#583886", "#0b7160"
status_labels = {"estável": "Stable", "instável": "Unstable", "indeterminado": "Inconclusive"}
channels = ("t_s", "angle_g1_deg", "angle_g2_deg", "delta_g1_g2_deg", "v_falta_pu")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_trace(path, trial):
    trace = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
    if not trace.dtype.names or set(channels) - set(trace.dtype.names):
        raise ValueError(f"The angle and voltage channels are missing from {path.name}.")
    if trace.size != trial["amostras"] or any(not np.isfinite(trace[key]).all() for key in channels):
        raise ValueError(f"The channel samples in {path.name} disagree with the summary.")
    time = trace["t_s"]
    if np.any(np.diff(time) < 0) or not isclose(time[-1], trial["fim_s"], abs_tol=1e-6):
        raise ValueError(f"Invalid time axis in {path.name}.")
    achieved_ms = 1000 * (trial["eliminacao_s"] - trial["aplicacao_s"])
    if not isclose(achieved_ms, trial["duracao_medida_ms"], abs_tol=1e-6):
        raise ValueError(f"Inconsistent fault times in {path.name}.")
    return trace


def load_sweep(path, brackets):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [(float(row["passo_ms"]), float(row["duracao_medida_ms"]), row["classificacao"])
                for row in csv.DictReader(file)]
    for bracket in brackets:
        for key, label in (("limite_estavel_ms", "estável"), ("limite_instavel_ms", "instável")):
            if not any(isclose(step, bracket["passo_ms"], abs_tol=1e-8)
                       and isclose(ms, bracket[key], abs_tol=1e-6) and state == label
                       for step, ms, state in rows):
                raise ValueError(f"The {key} endpoint is missing from {path.name}.")
    return rows


def plot_channels(path, records):
    fig, axes = plt.subplots(2, 2, figsize=(13.1, 6.5), sharex="col", layout="constrained")
    for col, (trace, trial) in enumerate(records):
        t = trace["t_s"]
        start, clear = trial["aplicacao_s"], trial["eliminacao_s"]
        slip = trial["escorregamento_s"]
        left, right = max(0, start - 0.35), min(t[-1], max(start + 2, clear + 0.6, (slip or 0) + 0.35))
        window = (t >= left) & (t <= right)
        top, bottom = axes[:, col]
        title = status_labels[trial["classificacao"]]
        top.set_title(f"{title} · {trial['duracao_medida_ms']:.1f} ms fault",
                      loc="left", weight="bold", color=ink)
        for key, color, label in (("angle_g1_deg", blue, r"$\delta_1$ · G1"),
                                  ("angle_g2_deg", orange, r"$\delta_2$ · G2")):
            top.plot(t[window], np.unwrap(trace[key], period=360)[window], color=color, lw=2, label=label)
        top.legend(loc="upper left", frameon=False, ncols=2)
        top.set_ylabel(r"Rotor angle $\delta$ [electrical °]")
        bottom.plot(t[window], trace["delta_g1_g2_deg"][window], color=purple, lw=2.2)
        bottom.set_ylabel(r"Relative angle $\Delta\delta$ [electrical °]")
        bottom.set_xlabel(r"Simulation time $t$ [s]")
        if slip is not None:
            slip_angle = np.interp(slip, t, trace["delta_g1_g2_deg"])
            bottom.scatter(slip, slip_angle, s=33, color=purple, zorder=3)
            bottom.annotate(f"First pole slip\n{slip:.3f} s", (slip, slip_angle), xytext=(-10, 22),
                            textcoords="offset points", ha="right", va="bottom", color=purple,
                            arrowprops={"arrowstyle": "-", "color": purple})
        for axis in (top, bottom):
            axis.axvspan(start, clear, color="#f8d88a", alpha=0.55, lw=0, zorder=0)
            axis.axvline(clear, color="#8f6731", ls="--", lw=1.1, zorder=1)
            axis.grid(axis="y", color=grid, lw=0.8)
            axis.set_xlim(left, right)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot_sweep(path, rows, brackets):
    fig, (overview, zoom) = plt.subplots(2, 1, figsize=(12.8, 5.5), layout="constrained")
    levels = list(enumerate(brackets, 1))
    for i, bracket in levels:
        step = bracket["passo_ms"]
        for state, color, marker in (("estável", green, "o"), ("instável", orange, "x"),
                                     ("indeterminado", muted, "s")):
            values = [ms for candidate, ms, label in rows if isclose(step, candidate) and label == state]
            if values:
                overview.scatter(values, [i] * len(values), color=color, marker=marker, s=25,
                                 label=status_labels[state])
        lo, hi = bracket["limite_estavel_ms"], bracket["limite_instavel_ms"]
        zoom.hlines(i, lo, hi, color=grid, lw=7, zorder=1)
        zoom.scatter(lo, i, color=green, s=48, zorder=3)
        zoom.scatter(hi, i, color=orange, marker="x", s=48, zorder=3)
        zoom.scatter(bracket["estimativa_ms"], i, color=purple, marker="|", s=120, zorder=3)
    for axis, title in ((overview, "Measured trials"), (zoom, "Final bracketing intervals")):
        axis.set_yticks([i for i, _ in levels], [f"{b['passo_ms']:.3f} ms step" for _, b in levels])
        axis.set_ylim(0.5, len(levels) + 0.55)
        axis.grid(axis="x", color=grid, lw=0.8)
        axis.set_xlabel(r"Measured fault duration $\Delta t_{\mathrm{fault}}$ [ms]")
        axis.set_title(title, loc="left", weight="bold", color=ink)
    handles, labels = overview.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    overview.legend(unique.values(), unique.keys(), loc="upper right", frameon=False, ncols=len(unique))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def equation(tex, description):
    buffer = BytesIO()
    math_to_image(tex, buffer, prop=FontProperties(size=16), format="svg", color=ink)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img class="equation" src="data:image/svg+xml;base64,{data}" alt="{escape(description)}">'


def one_line_figure():
    figure = HERE / "figuras" / "unifilar_comparacao.svg"
    if not figure.is_file():
        return ""
    data = base64.b64encode(figure.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/svg+xml;base64,{data}" '
            'alt="The three-bus network before the fault and after opening the two faulted branches.">'
            '<figcaption>Schemdraw one-line showing the intact network and the topology after clearing.</figcaption></figure>')


def table(headers, rows):
    cells = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    values = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
                     for row in rows)
    return f'<div class="table"><table><thead><tr>{cells}</tr></thead><tbody>{values}</tbody></table></div>'


def number(value, spec=".3f"):
    return format(value, spec) if value is not None else "—"


def power_flow_detail(summary):
    if "validacao_fluxo" not in summary:
        return ""
    validation = summary["validacao_fluxo"]
    status = "Converged" if validation["convergiu"] else "Convergence failed"
    check = "RAW export reopened and solved" if validation["raw_reaberto"] else "RAW reopen pending"
    bus_type = {1: "PQ", 2: "PV", 3: "Reference"}
    buses = table(("Bus", "Name", "Type", "V [pu]", "Voltage angle [°]"),
                  [(r["barra"], r["nome"], bus_type[r["tipo"]], number(r["v_pu"], ".4f"), number(r["angulo_deg"]))
                   for r in summary["fluxo_barras"]])
    lines = table(("Sending bus", "Receiving bus", "Circuit", "P [MW]", "Q [MVAr]"),
                  [(r["de"], r["para"], r["id"], number(r["p_mw"]), number(r["q_mvar"]))
                   for r in summary["fluxo_ramos"]])
    return (f'<p><strong>{status}.</strong> Mismatch {number(validation["desbalanco_mva"], ".3g")} MVA. '
            f'Active power balance residual {number(validation["residuo_ativo_mw"], ".3g")} MW. {check}.</p>'
            '<details><summary>Bus voltages and branch flows</summary>' + buses + lines
            + '<p class="fine">Power is positive into the branch at its listed sending bus. '
              'Each physical branch has a row for each end.</p></details>')


def export_html(output, summary, config, source):
    examples = summary["ensaios"]
    brackets = sorted(summary["cct"], key=lambda b: b["passo_ms"], reverse=True)
    fine = brackets[-1]
    version = summary.get("versao_psse")
    engine = f"{version[0].strip()} {'.'.join(map(str, version[1:4]))}" if version else "PSS®E"
    engine = engine.replace("PSS(R)E", "PSS®E")
    requested = dict(enumerate(config.get("exemplos_ms", [])))
    event_rows = [(i + 1, number(r.get("duracao_solicitada_ms", requested.get(i))), number(r["duracao_nominal_ms"]),
                   number(r["aplicacao_s"], ".6f"), number(r["eliminacao_s"], ".6f"),
                   number(r["duracao_medida_ms"]), status_labels[r["classificacao"]],
                   number(r["escorregamento_s"], ".6f")) for i, r in enumerate(examples)]
    event_table = table(("Trial", "Requested [ms]", "Grid target [ms]", "Applied [s]", "Cleared [s]",
                         "Measured [ms]", "Response", "First pole slip [s]"), event_rows)
    power_flow = table(("Bus", "Machine ID", "P [MW]", "Q [MVAr]", "V [pu]"),
                       [(r["barra"], r["id"], number(r["p_mw"]), number(r["q_mvar"]), number(r["v_pu"], ".4f"))
                        for r in summary["fluxo_de_potencia"]])
    bracket_table = table(("Integration step [ms]", "Last stable [ms]", "First unstable [ms]", "Midpoint [ms]"),
                          [(number(b["passo_ms"], ".6f"), number(b["limite_estavel_ms"]),
                            number(b["limite_instavel_ms"]), number(b["estimativa_ms"])) for b in brackets])
    check_table = table(("Trial", "Samples", "Pre-fault swing [° p-p]", "Final swing [° p-p]",
                         "Max final |Δf| [Hz]", "Max fault voltage [pu]", "Kinematic RMS [° per step]"),
                        [(name, f"{r['amostras']:,}", number(r["amplitude_pre_falta_pp_deg"], ".6f"),
                          number(r["amplitude_final_pp_deg"], ".6f"), number(r["velocidade_relativa_final_max_hz"], ".6f"),
                          number(r["v_max_sob_falta_pu"], ".3g"), number(r["erro_cinematico_rms_deg_por_amostra"], ".3g"))
                         for name, r in zip(("No-fault control", "Trial 1", "Trial 2"),
                                            (summary["controle_sem_falta"], *examples), strict=True)])
    timing_math = equation(r"$\Delta t_{\mathrm{fault}}=t_{\mathrm{clear}}-t_{\mathrm{apply}}$",
                           "Fault duration equals clearing time minus application time.")
    angle_math = equation(r"$\Delta\delta=\operatorname{unwrap}(\delta_1-\delta_2)$",
                          "Relative rotor angle is the continuous difference of the two rotor angles.")
    bracket_math = equation(r"$t_{\mathrm{CCT}}\approx\frac{\Delta t_{\mathrm{stable}}+\Delta t_{\mathrm{unstable}}}{2}$",
                             "Estimated critical clearing duration is the midpoint of the stable and unstable bracket.")
    branch_list = ", ".join(f"{a}–{b} (ID {ident})" for a, b, ident in config.get("trechos_a_isolar", []))
    direct = config.get("circuito_remanescente")
    active_branch = f"{direct[0]}–{direct[1]} (ID {direct[2]})" if direct is not None else "—"
    config_text = escape(json.dumps(config, ensure_ascii=False, indent=2))
    output.write_text(f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Three-bus rotor-angle stability | PSS®E lab report</title>
<style>
:root {{color-scheme: light; --ink:#172f45; --muted:#485f73; --line:#dce5ec; --teal:#08718f}}
* {{box-sizing:border-box}} body {{margin:0;background:#f2f6f9;color:var(--ink);font:1rem/1.55 system-ui,sans-serif}}
main {{width:min(1140px,calc(100% - 2rem));margin:1.25rem auto 3rem}}
header {{background:#102c43;color:white;padding:clamp(1.3rem,4vw,3rem);border-radius:18px}}
h1 {{font-size:clamp(1.75rem,4.8vw,3.2rem);letter-spacing:-.04em;line-height:1.12;margin:.15em 0 .45em}}
h2 {{font-size:1.5rem;margin:.1em 0 .45em}} a {{color:#086886}} a:focus-visible {{outline:3px solid #e79d36;outline-offset:4px}}
nav {{display:flex;flex-wrap:wrap;gap:.4rem 1.2rem;margin:1.1rem 0}} nav a {{font-weight:650}}
section {{background:white;margin:.95rem 0;padding:clamp(1rem,3vw,2.2rem);border:1px solid var(--line);border-radius:14px}}
.facts {{display:flex;flex-wrap:wrap;gap:.7rem 2.5rem;margin:1.25rem 0 0}} .facts div {{min-width:9rem}}
.facts dt {{color:#b8daea;font-size:.88rem}} .facts dd {{margin:0;font-size:1.3rem;font-weight:680}}
.table {{overflow:auto}} table {{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}}
th,td {{padding:.62rem .7rem;white-space:nowrap;border-bottom:1px solid var(--line)}} th {{background:#edf5f8;font-weight:650}}
figure {{margin:1rem 0}} figure img {{display:block;width:100%;height:auto}} figcaption,.fine {{color:var(--muted);font-size:.91rem}}
.equation {{display:block;height:auto;min-height:1.5rem;max-width:100%;margin:.85rem 0}}
pre {{overflow:auto;padding:1rem;border-radius:8px;background:#eaf3f7;color:#102c43}} code {{overflow-wrap:anywhere}}
@media print {{body {{background:white}} main {{width:100%;margin:0}} header {{background:white;color:var(--ink);padding:0}}
  .facts dt {{color:var(--muted)}} nav {{display:none}} section {{border:0;padding:0;break-inside:avoid}}}}
</style></head>
<body><main>
<header>
<h1>Three-bus rotor-angle stability</h1>
<p>{escape(source)} · {escape(engine)}</p>
<dl class="facts"><div><dt>Critical clearing estimate</dt><dd>{fine['estimativa_ms']:.1f} ms</dd></div>
<div><dt>Finest-step bracket</dt><dd>{fine['limite_estavel_ms']:.3f}–{fine['limite_instavel_ms']:.3f} ms</dd></div>
<div><dt>Finest integration step</dt><dd>{fine['passo_ms']:.3f} ms</dd></div></dl>
</header>
<nav aria-label="Report sections"><a href="#network">Operating point</a><a href="#events">Fault sequence</a>
<a href="#response">Rotor response</a><a href="#cct">Clearing-time limit</a><a href="#checks">Checks</a>
<a href="#practice">Practice</a></nav>
<section id="network"><h2>Operating point</h2>
<p>Generator injections and terminal voltages after the pre-fault power flow converged.</p>{power_flow}
{power_flow_detail(summary)}
{one_line_figure()}
</section>
<section id="events"><h2>Apply and clear the three-phase fault</h2>
<p>Apply a solid fault at bus {escape(str(config.get('barra_em_falta', '—')))}. At clearing, remove the fault and
open {escape(branch_list or 'the faulted branches')}. Keep the direct path {escape(active_branch)} in service.</p>
{timing_math}{event_table}
<p class="fine">Application and clearing are absolute simulation times. The grid target aligns the requested duration
to the integration step. The measured duration comes from the timestamps returned by PSS®E.</p>
</section>
<section id="response"><h2>Compare the rotor angles</h2>{angle_math}
<figure><img src="angulos.png" width="2227" height="1105" alt="Individual and relative rotor angles for both fault durations.">
<figcaption>Amber shading marks the fault interval. The dashed line marks clearing. The figure zooms into the first
swings with separate vertical scales in the two columns. The CSVs contain the full time series.</figcaption></figure>
<p>Both individual angles can increase together in the simulator's reference frame. The relative angle shows
their separation. A relative-angle span of at least 360 electrical degrees since fault application indicates a pole slip. For a trial with no slip,
the final two seconds must have less than 1° peak-to-peak relative swing and less than 0.02 Hz maximum relative
frequency deviation to classify the response as stable. The script labels the remaining responses inconclusive.</p>
</section>
<section id="cct"><h2>Bracket the critical clearing duration</h2>{bracket_math}{bracket_table}
<figure><img src="varredura.png" width="2176" height="935" alt="Stable and unstable simulation trials and the final bracket at each integration step.">
<figcaption>Green circles mark stable durations. Orange crosses mark unstable durations. Purple ticks are bracket
midpoints. This estimate applies to the operating point, dynamics and switching sequence in this report.</figcaption></figure>
</section>
<section id="checks"><h2>Check the exported data</h2>{check_table}
<p class="fine">The kinematic residual compares the observed change in relative angle against the integral of relative
speed. The no-fault control checks initialization. The fault voltage channel checks the solid fault.</p>
<p>This report uses <code>resumo.json</code>, <code>varredura_cct.csv</code> and two channel CSVs from the native batch.
The run log and native <code>.out</code> files retain the simulator evidence.</p>
<details><summary>Scenario configuration</summary><pre>{config_text}</pre></details></section>
<section id="practice"><h2>Practice with two new durations</h2>
<p>Predict the outcomes at 380 ms and 430 ms. Keep the application bus, clock and switching events fixed, run both
durations in a fresh output folder, and regenerate the report. Submit the angle plots, the clearing-time bracket
and the timestamp of any first pole slip.</p></section>
</main></body></html>
''', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, default=HERE / "resultados", help="Native lab result directory.")
    parser.add_argument("--saida", type=Path, help="Report directory. Defaults to a relatorio folder in the results.")
    parser.add_argument("--cenario", type=Path, help="Scenario JSON override for an archived run.")
    parser.add_argument("--origem", default="Native PSS®E batch study", help="Source label shown in the report.")
    args = parser.parse_args()
    data_dir = args.resultados
    summary = load_json(data_dir / "resumo.json")
    scenario_snapshot = data_dir / "cenario.json"
    if args.cenario is not None:
        config = load_json(args.cenario)
    elif scenario_snapshot.exists():
        config = load_json(scenario_snapshot)
    else:
        config = summary.get("cenario", {})
    filenames = ("estavel.csv", "instavel.csv")
    if not all((data_dir / name).is_file() for name in filenames):
        filenames = ("caso_1.csv", "caso_2.csv")
    traces = [(load_trace(data_dir / trial.get("csv", name), trial), trial)
              for name, trial in zip(filenames, summary["ensaios"], strict=True)]
    sweep = load_sweep(data_dir / "varredura_cct.csv", summary["cct"])
    output = args.saida or data_dir / "relatorio"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": ink, "text.color": ink, "xtick.color": muted, "ytick.color": muted})
    plot_channels(output / "angulos.png", traces)
    plot_sweep(output / "varredura.png", sweep, summary["cct"])
    export_html(output / "relatorio.html", summary, config, args.origem)
    print(f"Report written to {output / 'relatorio.html'}")


if __name__ == "__main__":
    main()
