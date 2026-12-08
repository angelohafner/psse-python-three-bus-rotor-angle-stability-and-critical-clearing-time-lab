"""Estabilidade angular de duas máquinas síncronas no PSS®E 35.6."""

import argparse
from contextlib import redirect_stdout
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "modelo"
BASE = MODEL / "duas_maquinas.sav"
RAW = MODEL / "duas_maquinas.raw"
DYR = MODEL / "duas_maquinas.dyr"
PSSE_HOME = Path(r"C:\Program Files\PTI\PSSE35\35.6")
CHANNELS = ("angle_g1_deg", "angle_g2_deg", "speed_g1_pu", "speed_g2_pu",
            "pelec_g1_pu_sbase", "pelec_g2_pu_sbase", "v_falta_pu")


def checked(result, action):
    """Trata chamadas de mutação e de leitura com a mesma verificação de IERR."""
    ierr, value = result if isinstance(result, tuple) else (result, None)
    if ierr:
        raise RuntimeError(f"PSS®E {action}: IERR={ierr}")
    return value


def open_psse(home):
    sys.path.insert(0, str(home / "PSSPY311"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    print("Carregando a API do PSS/E", flush=True)
    import psse3506  # inicializa os caminhos oficiais de bibliotecas
    import psspy
    import redirect

    print("Solicitando inicialização do PSS/E", flush=True)
    checked(psspy.psseinit(0), "inicializar")
    redirect.psse2py()
    print(f"PSS/E inicializado, versão {psspy.psseversion()}", flush=True)
    return psspy


def solve(p):
    checked(p.fnsl([0, 0, 0, 1, 1, 0, 99, 0]), "resolver fluxo Newton")
    checked(p.solved(), "confirmar convergência do fluxo")


def build_base(p):
    """Importa a rede didática e salva o fluxo de potência resolvido."""
    checked(p.read(0, str(RAW)), "importar a rede RAW")
    solve(p)
    checked(p.save(str(BASE)), "salvar caso de fluxo de potência")


def prepare(p, cfg, output):
    checked(p.case(str(BASE)), "abrir caso SAV editável")
    solve(p)
    static = [{"barra": bus, "id": ident,
               "p_mw": checked(p.macdat(bus, ident, "P"), f"ler PG de {bus}"),
               "q_mvar": checked(p.macdat(bus, ident, "Q"), f"ler QG de {bus}"),
               "v_pu": checked(p.busdat(bus, "PU"), f"ler tensão de {bus}")}
              for bus, ident in cfg["geradores"]]
    paths = [*cfg["trechos_a_isolar"], cfg["circuito_remanescente"]]
    if any(checked(p.brnint(*branch, "STATUS"), f"ler estado de {branch}") != 1
           for branch in paths):
        raise ValueError("O caso pré-falta deve conter os três trechos em serviço.")
    for stage in (1, 2, 3):
        checked(p.conl(0, 1, stage, [0, 0], [0.0, 100.0, 0.0, 100.0]),
                f"converter a carga em impedância, etapa {stage}")
    checked(p.cong(0), "converter geradores")
    checked(p.ordr(0), "ordenar rede")
    checked(p.fact(), "fatorar rede")
    checked(p.tysl(0), "resolver rede convertida")
    converted = output / "rede_convertida.sav"
    snapshot = output / "canais.snp"
    checked(p.save(str(converted)), "salvar rede convertida")
    checked(p.dyre_new([1, 1, 1, 1], str(DYR), "", "", ""), "carregar GENCLS")
    for offset, code in [(0, 1), (2, 7), (4, 2)]:
        for index, (bus, ident) in enumerate(cfg["geradores"]):
            j = offset + index
            checked(p.machine_array_channel([j + 1, code, bus], ident, CHANNELS[j]),
                    f"configurar canal {CHANNELS[j]}")
    checked(p.voltage_channel([7, -1, -1, cfg["barra_em_falta"]], CHANNELS[6]),
            "configurar canal de tensão no ponto da falta")
    checked(p.snap([-1, -1, -1, -1, -1], str(snapshot)), "gravar snapshot dos canais")
    return converted, snapshot, static


def read_out(path):
    from dyntools import CHNF

    _, labels, data = CHNF(str(path), outvrsn=0).get_data()
    if any(labels.get(i, "").strip().casefold() != name for i, name in enumerate(CHANNELS, 1)):
        raise ValueError(f"Identificação de canais inesperada no arquivo {path.name}: {labels}")
    samples = {"t_s": np.asarray(data["time"], dtype=float)}
    for i, name in enumerate(CHANNELS, 1):
        samples[name] = np.asarray(data[i], dtype=float)
    t = samples["t_s"]
    if len(t) < 10 or np.any(np.diff(t) < -1e-7) or not all(
        len(series) == len(t) and np.isfinite(series).all() for series in samples.values()
    ):
        raise ValueError(f"Amostras inválidas no arquivo {path.name}.")
    # Conserva os canais ANGLE originais e reconstrói a diferença angular contínua.
    theta = samples["angle_g1_deg"] - samples["angle_g2_deg"]
    samples["delta_g1_g2_deg"] = np.unwrap(theta, period=360.0)
    samples["speed_g1_g2_pu"] = samples["speed_g1_pu"] - samples["speed_g2_pu"]
    return samples


def simulate(p, cfg, converted, snapshot, dt, duration, outfile):
    if outfile.exists():
        outfile.unlink()
    checked(p.case(str(converted)), "restaurar rede pré-falta")
    checked(p.rstr(str(snapshot)), "restaurar modelos e canais")
    default_i, default_r = p.getdefaultint(), p.getdefaultreal()
    checked(p.dynamics_solution_param_2([100] + [default_i] * 7,
                                       [default_r, 1e-6, dt] + [default_r] * 5),
            "configurar passo de integração e tolerância")
    checked(p.set_chnfil_type(0), "selecionar formato OUT")
    checked(p.strt_2([0, 0], str(outfile)), f"inicializar {outfile.name}")
    t_apply = t_clear = None
    fault_bus = cfg["barra_em_falta"]
    if duration is not None:
        # RUN avança até o passo seguinte quando TPAUSE fica acima da malha
        # de tempo interna. A margem evita um passo extra por arredondamento.
        pause_margin = dt / 4
        checked(p.run(0, cfg["aplicacao_s"] - pause_margin, 0, 1, 0), "simular pré-falta")
        t_apply = checked(p.dsrval("TIME", 0), "ler instante de aplicação")
        checked(p.dist_bus_fault(fault_bus, 1, 0.0, [0.0, -2e11]), "aplicar curto trifásico")
        checked(p.run(0, t_apply + duration - pause_margin, 0, 1, 0), "simular sob falta")
        t_clear = checked(p.dsrval("TIME", 0), "ler instante de eliminação")
        checked(p.dist_clear_fault(1), "eliminar a falta")
        checked(p.dist_bus_trip(fault_bus), "isolar os dois trechos do circuito em falta")
        for branch in cfg["trechos_a_isolar"]:
            if checked(p.brnint(*branch, "STATUS"), f"ler abertura de {branch}") != 0:
                raise RuntimeError(f"Trecho permanece ligado: {branch}")
        healthy = cfg["circuito_remanescente"]
        if checked(p.brnint(*healthy, "STATUS"), "confirmar circuito remanescente") != 1:
            raise RuntimeError("O circuito saudável foi aberto.")
    checked(p.run(0, cfg["fim_s"], 0, 1, 0), f"simular até {cfg['fim_s']} s")
    checked(p.change_channel_out_file(""), "fechar saída de canais")
    samples = read_out(outfile)
    t = samples["t_s"]
    if abs(t[-1] - cfg["fim_s"]) > 1.5 * dt:
        raise RuntimeError(f"O arquivo {outfile.name} termina antes do horizonte de simulação.")
    return samples, t_apply, t_clear


def analyze(samples, cfg, dt, duration, t_apply, t_clear):
    t, delta = (samples[key] for key in ("t_s", "delta_g1_g2_deg"))
    speed = samples["speed_g1_g2_pu"]
    freq = cfg["frequencia_hz"]
    tail = t >= t[-1] - 2.0
    tail_swing = float(np.ptp(delta[tail]))
    tail_speed = float(freq * np.max(np.abs(speed[tail])))
    omega = 360.0 * freq * speed
    residual = np.diff(delta) - (omega[:-1] + omega[1:]) * np.diff(t) / 2
    rms = float(np.sqrt(np.mean(residual**2)))
    prefault = (t >= 0.0) & (t < cfg["aplicacao_s"] - 2 * dt)
    prefault_swing = float(np.ptp(delta[prefault]))
    prefault_speed = float(freq * np.max(np.abs(speed[prefault])))
    if rms > 0.05 or prefault_swing > 0.01 or prefault_speed > 0.001:
        raise RuntimeError("Os canais não passam na validação cinemática ou de regime inicial.")

    slip = v_fault = None
    if duration is not None:
        if abs(t_apply - cfg["aplicacao_s"]) > 0.51 * dt or abs(t_clear - t_apply - duration) > 0.51 * dt:
            raise RuntimeError(f"Instantes de falta fora da malha esperada: início={t_apply:.7f} s, "
                               f"duração={(t_clear - t_apply) * 1000:.6f} ms, "
                               f"alvo={duration * 1000:.6f} ms.")
        during = (t > t_apply + dt) & (t < t_clear - dt)
        v_fault = float(np.max(np.abs(samples["v_falta_pu"][during])))
        if v_fault > 1e-3:
            raise RuntimeError("O canal de tensão não confirmou o curto franco.")
        after = t >= t_apply
        angle = delta[after]
        span = np.maximum.accumulate(angle) - np.minimum.accumulate(angle)
        winding = np.flatnonzero(span >= 360.0)
        if winding.size:
            slip = float(t[after][winding[0]])

    status = "estável" if tail_swing < 1.0 and tail_speed < 0.02 else "indeterminado"
    if slip is not None:
        status = "instável"
    return {
        "passo_ms": 1000 * dt,
        "duracao_nominal_ms": None if duration is None else 1000 * duration,
        "duracao_medida_ms": None if duration is None else 1000 * (t_clear - t_apply),
        "aplicacao_s": t_apply, "eliminacao_s": t_clear, "fim_s": float(t[-1]),
        "classificacao": status, "escorregamento_s": slip,
        "angulo_max_deg": float(np.max(delta)), "angulo_min_deg": float(np.min(delta)),
        "angulo_final_deg": float(delta[-1]),
        "amplitude_final_pp_deg": tail_swing, "velocidade_relativa_final_max_hz": tail_speed,
        "v_max_sob_falta_pu": v_fault, "erro_cinematico_rms_deg_por_amostra": rms,
        "amplitude_pre_falta_pp_deg": prefault_swing, "amostras": len(t),
    }


def search_cct(run, rate, durations_ms):
    results = {}

    def measure(ticks):
        if ticks not in results:
            results[ticks] = run(rate, ticks)[1]
        row = results[ticks]
        if row["classificacao"] == "indeterminado":
            raise RuntimeError(f"Resposta inconclusiva para {row['duracao_nominal_ms']:.3f} ms.")
        return row["classificacao"]

    ticks_grid = sorted({round(ms * rate / 1000) for ms in durations_ms})
    labels = [measure(ticks) for ticks in ticks_grid]
    if "estável" not in labels or "instável" not in labels:
        raise RuntimeError("A varredura não encontrou os dois lados do limite.")
    first_loss = labels.index("instável")
    if first_loss == 0 or "estável" in labels[first_loss:]:
        raise RuntimeError("A varredura não delimitou uma transição estável–instável única.")
    lo, hi = ticks_grid[first_loss - 1:first_loss + 1]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if measure(mid) == "estável":
            lo = mid
        else:
            hi = mid
    lower = results[lo]["duracao_medida_ms"]
    upper = results[hi]["duracao_medida_ms"]
    return {
        "passo_ms": 1000 / rate,
        "limite_estavel_ms": lower,
        "limite_instavel_ms": upper,
        "estimativa_ms": (lower + upper) / 2,
    }, [results[ticks] for ticks in sorted(results)]


def save_trace(path, samples):
    np.savetxt(path, np.column_stack(tuple(samples.values())), delimiter=",",
               header=",".join(samples), comments="", fmt="%.9g")


def plot_angles(output, cases, cct, source="PSS®E 35.6"):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#20364a", "text.color": "#20364a",
                         "xtick.color": "#344f63", "ytick.color": "#344f63"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), sharex="col")
    fig.subplots_adjust(left=0.083, right=0.97, bottom=0.105, top=0.81, wspace=0.25, hspace=0.24)
    fig.text(0.083, 0.94, "Ângulos dos rotores após um curto trifásico", fontsize=19, weight="bold")
    fig.text(0.083, 0.89, f"{source}  •  Curto na barra intermediária  •  "
                           f"Tempo crítico ≈ {cct['estimativa_ms']:.0f} ms", fontsize=11)
    colors = ["#147aa0", "#ad4a22"]

    for col, (samples, data) in enumerate(cases):
        t = samples["t_s"]
        t_start, t_clear = data["aplicacao_s"], data["eliminacao_s"]
        time_limit = min(t[-1], max(t_start + 4.0, (data["escorregamento_s"] or 0) + 0.35))
        shown = (t >= t_start - 0.5) & (t <= time_limit)
        top, bottom = axes[:, col]
        top.set_title(f"{data['classificacao'].capitalize()}  ·  "
                      f"falta de {data['duracao_medida_ms']:.0f} ms", loc="left", weight="bold")
        for idx, color in enumerate(colors, 1):
            theta = np.unwrap(samples[f"angle_g{idx}_deg"], period=360.0)
            top.plot(t[shown], theta[shown], color=color, lw=2, label=f"G{idx}")
        top.legend(loc="upper left", frameon=False, ncols=2)
        bottom.plot(t[shown], samples["delta_g1_g2_deg"][shown], color="#583a83", lw=2)
        for ax in (top, bottom):
            ax.axvspan(t_start, t_clear, color="#f3c058", alpha=0.35, lw=0)
            ax.axvline(t_clear, color="#87651e", linestyle=":", lw=1.1)
            ax.grid(axis="y", color="#d6e0e6", lw=0.7)
            ax.set_xlim(t_start - 0.5, time_limit)
        if data["escorregamento_s"] is not None:
            slip = data["escorregamento_s"]
            angle = np.interp(slip, t, samples["delta_g1_g2_deg"])
            bottom.scatter([slip], [angle], s=36, color="#583a83", zorder=5)
            bottom.annotate("1 volta relativa", (slip, angle), xytext=(-7, 22),
                            textcoords="offset points", ha="right", color="#583a83")
        top.set_ylabel("Ângulo do rotor [° elétricos]")
        bottom.set_ylabel("Diferença G1 − G2 [° elétricos]")
        bottom.set_xlabel("Tempo [s]")

    fig.text(0.083, 0.028, "Faixa amarela = falta  ·  Linha vertical = eliminação", fontsize=9.5)
    fig.savefig(output / "angulos_dos_rotores.png", dpi=190, facecolor="white")
    plt.close(fig)


def run_study(p, cfg, output, prepared=None):
    converted, snapshot, static = prepare(p, cfg, output) if prepared is None else prepared
    rate_coarse, rate_fine = [round(cfg["frequencia_hz"] * n) for n in cfg["passos_por_ciclo"]]
    trials = []

    def experiment(rate, ticks, path=None):
        dt = 1.0 / rate
        duration = ticks / rate if ticks is not None else None
        if path is None:
            path = output / f"varredura_{rate}_{ticks}.out"
            trials.append(path)
        data, t_on, t_off = simulate(p, cfg, converted, snapshot, dt, duration, path)
        record = analyze(data, cfg, dt, duration, t_on, t_off)
        print("RESULTADO", json.dumps(record, ensure_ascii=True), flush=True)
        return data, record

    _, control = experiment(rate_fine, None, output / "controle_sem_falta.out")
    if control["classificacao"] != "estável" or control["amplitude_final_pp_deg"] > 0.01:
        raise RuntimeError("A simulação de referência sem falta não manteve o equilíbrio.")
    cct_coarse, rows_coarse = search_cct(experiment, rate_coarse, cfg["duracoes_ms"])
    cct_fine, rows_fine = search_cct(experiment, rate_fine, cfg["duracoes_ms"])
    if abs(cct_coarse["estimativa_ms"] - cct_fine["estimativa_ms"]) > 2 * cct_coarse["passo_ms"]:
        raise RuntimeError("A estimativa de tempo crítico é sensível ao passo escolhido.")

    cases = []
    for (name, label), duration_ms in zip(
        [("estavel", "estável"), ("instavel", "instável")], cfg["exemplos_ms"], strict=True
    ):
        ticks = round(duration_ms * rate_fine / 1000)
        data, record = experiment(rate_fine, ticks, output / f"{name}.out")
        if record["classificacao"] != label:
            raise RuntimeError(f"A classificação do caso {name} não foi confirmada.")
        save_trace(output / f"{name}.csv", data)
        cases.append((data, record))

    for trial in trials:
        trial.unlink()
    with (output / "varredura_cct.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows_coarse[0])
        writer.writeheader()
        writer.writerows(rows_coarse + rows_fine)
    result = {"fluxo_de_potencia": static, "controle_sem_falta": control,
              "cct": [cct_coarse, cct_fine], "ensaios": [row for _, row in cases]}
    plot_angles(output, cases, cct_fine)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psse-home", type=Path, default=PSSE_HOME)
    parser.add_argument("--cenario", type=Path, default=ROOT / "cenario.json")
    parser.add_argument("--saida", type=Path, default=ROOT / "resultados")
    parser.add_argument("--criar-base", action="store_true", help="Gera o SAV se ele ainda não existe.")
    args = parser.parse_args()
    cfg = json.loads(args.cenario.read_text(encoding="utf-8-sig"))
    output = args.saida.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = output / "execucao_psse.log"
    with log.open("w", encoding="utf-8", buffering=1) as log_file, redirect_stdout(log_file):
        p = open_psse(args.psse_home)
        try:
            if args.criar_base and not BASE.exists():
                build_base(p)
            if not BASE.is_file():
                raise FileNotFoundError(f"{BASE} deve existir. Use --criar-base para montar a rede.")
            version = p.psseversion()
            result = run_study(p, cfg, output)
        finally:
            p.pssehalt_2()
    content = log.read_text(encoding="utf-8").casefold()
    for issue in ("initial conditions suspect", "network not converged", "network failed to converge"):
        if issue in content:
            raise RuntimeError(f"O log de execução contém aviso do PSS®E: {issue}")
    result["versao_psse"] = version
    (output / "resumo.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
