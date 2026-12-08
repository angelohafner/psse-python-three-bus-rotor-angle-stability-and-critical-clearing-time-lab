"""Verificação independente do caso RAW/DYR pelo modelo clássico (SciPy)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from estudo_psse import MODEL, ROOT, analyze, plot_angles, save_trace


def load_model():
    lines = (MODEL / "duas_maquinas.raw").read_text(encoding="ascii").splitlines()
    header = next(csv.reader([lines[0]]))
    base, freq = float(header[1]), float(header[5])
    sections = {}
    section = None
    for line in lines[3:]:
        if line.startswith("0 /"):
            _, sep, section = line.partition("BEGIN ")
            section = section if sep else None
        elif section and line != "Q":
            row = next(csv.reader([line], quotechar="'", skipinitialspace=True))
            sections.setdefault(section, []).append(row)
    buses = sections["BUS DATA"]
    indices = {int(row[0]): j for j, row in enumerate(buses)}
    volts = np.array([float(row[7]) * np.exp(1j * np.deg2rad(float(row[8]))) for row in buses])
    gens = sections["GENERATOR DATA"]
    gen_nodes = [indices[int(row[0])] for row in gens]
    injections = np.array([complex(float(row[2]), float(row[3])) for row in gens]) / base
    mbase = np.array([float(row[9]) for row in gens])
    zx = np.array([float(row[11]) for row in gens]) * base / mbase
    mach_adm = np.diag(1.0 / (1j * zx))
    volt_source = volts[gen_nodes] + 1j * zx * np.conj(injections / volts[gen_nodes])
    inertia = {}
    for line in (MODEL / "duas_maquinas.dyr").read_text(encoding="ascii").splitlines():
        bus, model, _, h, damping, _ = line.split()
        if model != "'GENCLS'":
            raise ValueError("A referência usa máquinas GENCLS.")
        inertia[int(bus)] = (float(h), float(damping))
    h, damping = np.array([inertia[int(row[0])] for row in gens]).T
    mass = 2 * h * mbase / base

    cfg = json.loads((ROOT / "cenario.json").read_text(encoding="utf-8"))
    fault_node = indices[cfg["barra_em_falta"]]
    if len(buses) != 3 or len(gens) != 2 or fault_node in gen_nodes or freq != cfg["frequencia_hz"]:
        raise ValueError("A referência requer uma barra intermediária e duas máquinas.")

    def reduce_network(state):
        admittance = np.zeros((len(buses), len(buses)), dtype=complex)
        for row in sections["BRANCH DATA"]:
            i, j = indices[int(row[0])], indices[int(row[1])]
            if state == "post" and fault_node in (i, j):
                continue
            y = 1 / complex(float(row[3]), float(row[4]))
            admittance[i, i] += y
            admittance[j, j] += y
            admittance[i, j] -= y
            admittance[j, i] -= y
        for row in sections["LOAD DATA"]:
            i = indices[int(row[0])]
            admittance[i, i] += complex(float(row[5]), -float(row[6])) / (base * abs(volts[i])**2)
        if state == "pre":
            # Elimina a barra intermediária passiva antes de ligar as fontes internas.
            yg = admittance[np.ix_(gen_nodes, gen_nodes)]
            yg -= (admittance[gen_nodes, fault_node, None] * admittance[fault_node, gen_nodes]
                   / admittance[fault_node, fault_node])
        else:
            # Durante a falta, V102 = 0. Após a eliminação, os trechos incidentes estão abertos.
            yg = admittance[np.ix_(gen_nodes, gen_nodes)]
        return mach_adm - mach_adm @ np.linalg.solve(yg + mach_adm, mach_adm)

    init_power = volts[gen_nodes] * np.conj(reduce_network("pre") @ volt_source)
    if not np.allclose(init_power, injections, rtol=0, atol=2e-7):
        raise ValueError("O fluxo declarado no RAW não fecha para o ponto de operação.")

    matrices = {state: reduce_network(state) for state in ("fault", "post")}

    def rhs(y_matrix, state):
        angles, speeds = state[:2], state[2:]
        phasors = abs(volt_source) * np.exp(1j * angles)
        power = (phasors * np.conj(y_matrix @ phasors)).real
        return np.r_[2 * np.pi * freq * speeds,
                     (injections.real - power) / mass - damping * speeds / (2 * h)]

    initial = np.r_[np.angle(volt_source), 0., 0.]
    return cfg, initial, matrices, rhs, injections.real, abs(volts[fault_node])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=ROOT / "referencia",
                        help="Pasta para as séries, o gráfico e o resumo do estudo.")
    parser.add_argument("--duracoes-ms", type=float, nargs=2, metavar=("MS_1", "MS_2"),
                        help="Duas durações de curto em ms para comparar. O padrão é 280 e 530.")
    args = parser.parse_args()

    cfg, initial, matrices, rhs, power, v_fault_pre = load_model()
    apply = cfg["aplicacao_s"]
    end = cfg["fim_s"]
    if args.duracoes_ms is None:
        trials = [("estavel", "estável", 0.280), ("instavel", "instável", 0.530)]
    else:
        durations = [ms / 1000 for ms in args.duracoes_ms]
        if not all(np.isfinite(seconds) and apply < apply + seconds / 2 < apply + seconds < end
                   for seconds in durations):
            parser.error("--duracoes-ms requer duas durações positivas e finitas que permitam "
                         "aplicar e eliminar a falta antes do fim da simulação.")
        trials = [(f"caso_{i}", None, seconds) for i, seconds in enumerate(durations, 1)]

    output = args.saida
    output.mkdir(parents=True, exist_ok=True)

    def trajectories(duration, max_step):
        clear = apply + duration
        fault = solve_ivp(lambda _, y: rhs(matrices["fault"], y), (apply, clear), initial,
                          rtol=1e-9, atol=1e-11, max_step=max_step, dense_output=True)
        post = solve_ivp(lambda _, y: rhs(matrices["post"], y), (clear, end), fault.y[:, -1],
                         rtol=1e-9, atol=1e-11, max_step=max_step, dense_output=True)
        if not fault.success or not post.success:
            raise RuntimeError("A integração independente falhou.")
        return fault, post

    bounds = []
    for step in (0.012, 0.006):
        lo, hi = 0.200, 0.700

        def slip(duration):
            fault, post = trajectories(duration, step)
            states = np.concatenate([fault.y, post.y], axis=1)
            return np.ptp(states[0] - states[1]) >= 2 * np.pi

        if slip(lo) or not slip(hi):
            raise RuntimeError("A referência não delimitou a transição.")
        while hi - lo > 0.0001:
            mid = (lo + hi) / 2
            if slip(mid):
                hi = mid
            else:
                lo = mid
        bounds.append({"passo_maximo_ms": 1000 * step, "limite_estavel_ms": 1000 * lo,
                       "limite_instavel_ms": 1000 * hi, "estimativa_ms": 500 * (lo + hi)})
    if abs(bounds[0]["estimativa_ms"] - bounds[1]["estimativa_ms"]) > 0.1:
        raise RuntimeError("A referência é sensível ao passo de integração.")

    cases = []
    for name, label, duration in trials:
        dt = 0.001
        t = np.linspace(0, end, round(end / dt) + 1)
        clear = apply + duration
        check_dt = dt
        if not np.any((t > apply + dt) & (t < clear - dt)):
            # Inclui o ponto médio quando a janela de validação está vazia.
            t = np.unique(np.append(t, apply + duration / 2))
            check_dt = min(dt, (clear - apply) / 4)
        has_fault = (t >= apply) & (t < clear)
        cleared = t >= clear
        fault, post = trajectories(duration, 0.006)
        states = np.broadcast_to(initial[:, None], (4, t.size)).copy()
        states[:, has_fault] = fault.sol(t[has_fault])
        states[:, cleared] = post.sol(t[cleared])
        theta = np.rad2deg(states[:2])
        data = {"t_s": t, "angle_g1_deg": theta[0], "angle_g2_deg": theta[1],
                "speed_g1_pu": states[2], "speed_g2_pu": states[3],
                "v_falta_pu": np.where(t < apply, v_fault_pre, 0.0),
                "delta_g1_g2_deg": theta[0] - theta[1], "speed_g1_g2_pu": states[2] - states[3]}
        result = analyze(data, cfg, check_dt, clear - apply, apply, clear)
        result["duracao_nominal_ms"] = 1000 * duration
        result["passo_ms"] = 1000 * dt  # Passo nominal do CSV, com amostra extra em faltas curtas.
        if label is not None and result["classificacao"] != label:
            raise RuntimeError(f"A classificação esperada para {name} não foi confirmada.")
        cases.append((data, result))
        save_trace(output / f"{name}_referencia.csv", data)

    summary = {"metodo": "Modelo clássico reduzido; integração independente em SciPy",
               "potencia_inicial_pu_base_rede": power.tolist(), "cct": bounds,
               "ensaios": [result for _, result in cases]}
    (output / "resumo_referencia.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    plot_angles(output, cases, bounds[-1], source="Referência numérica em SciPy")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
