"""Build and simulate the three-bus teaching case using only the PSS/E API."""

import argparse
from contextlib import redirect_stdout
import csv
import json
import math
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import estudo_psse as dynamics


SYSTEM_MVA = 100.0
BASE_KV = 230.0
BUSES = ((101, "G1", 2, 1.03), (102, "FAULT", 1, 1.00), (201, "G2", 3, 1.02))
# Bus, ID, P (MW), |Q limit| (MVAr), Pmax (MW), MBASE, X (machine pu), H (s), D.
MACHINES = ((101, "1", 70.0, 70.0, 100.0, 100.0, 0.25, 4.0, 8.0),
            (201, "1", 70.0, 120.0, 200.0, 200.0, 0.25, 5.0, 10.0))
# From bus, to bus, ID, X (system pu), name.
LINES = ((101, 102, "1", 0.05, "FAULT A"), (102, 201, "1", 0.40, "FAULT B"),
         (101, 201, "1", 0.45, "DIRECT"))
LOAD = (201, "1", 140.0, 25.0)
checked = dynamics.checked


def initialize(psse_home):
    sys.path.insert(0, str(psse_home / "PSSPY311"))
    import psse3506  # Initializes the vendor's library search paths.
    import psspy
    import redirect

    checked(psspy.psseinit(100), "inicializar o simulador")
    redirect.psse2py()
    return psspy


def build_network(p, cfg):
    """Create the working case and its equipment before loading any disk data."""
    checked(p.newcase_2([-1, -1], SYSTEM_MVA, cfg["frequencia_hz"],
                        "3-BUS ROTOR ANGLE STABILITY", "BUILT FROM AN EMPTY CASE VIA PSSPY"),
            "criar caso vazio")
    for bus, name, code, voltage in BUSES:
        checked(p.bus_data_4(bus, 0, [code, 1, 1, 1],
                             [BASE_KV, voltage, 0.0, 1.1, 0.9, 1.1, 0.9], name),
                f"cadastrar barra {bus}")

    voltage_setpoints = {bus: voltage for bus, _, _, voltage in BUSES}
    for bus, ident, pg, qlimit, pmax, mbase, x, _, _ in MACHINES:
        checked(p.plant_data_4(bus, 0, [0, 0], [voltage_setpoints[bus], 100.0]),
                f"definir regulacao de tensao local em {bus}")
        integers = [1, 1, 0, 0, 0, 0, 0]
        reals = [pg, 0.0, qlimit, -qlimit, pmax, 0.0, mbase, 0.0, x,
                 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        checked(p.machine_data_4(bus, ident, integers, reals, ""),
                f"cadastrar maquina {bus}/{ident}")

    bus, ident, demand_p, demand_q = LOAD
    checked(p.load_data_6(bus, ident, [1, 1, 1, 1, 1, 0, 0],
                          [demand_p, demand_q, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ""),
            f"cadastrar carga {bus}/{ident}")
    for first, last, ident, reactance, name in LINES:
        checked(p.branch_data_3(first, last, ident, x=reactance, ratings=[150.0] * 12,
                                namear=name),
                f"cadastrar ramo {first}-{last}/{ident}")


def solve_and_export(p, output):
    dynamics.solve(p)
    mismatch = p.sysmsm()
    if not math.isfinite(mismatch) or mismatch > 0.01:
        raise RuntimeError(f"Desbalanco do fluxo acima de 0,01 MVA: {mismatch:.6f} MVA")
    machines = [
        {"barra": bus, "id": ident,
         "p_mw": checked(p.macdat(bus, ident, "P"), f"P da maquina {bus}/{ident}"),
         "q_mvar": checked(p.macdat(bus, ident, "Q"), f"Q da maquina {bus}/{ident}"),
         "v_pu": checked(p.busdat(bus, "PU"), f"tensao da barra {bus}")}
        for bus, ident, *_ in MACHINES
    ]
    buses = [
        {"barra": bus, "nome": name, "tipo": kind,
         "v_pu": checked(p.busdat(bus, "PU"), f"tensao da barra {bus}"),
         "angulo_deg": checked(p.busdat(bus, "ANGLED"), f"angulo da barra {bus}")}
        for bus, name, kind, _ in BUSES
    ]
    flows = []
    for first, last, ident, *_ in LINES:
        for source, sink in ((first, last), (last, first)):
            flow = checked(p.brnflo(source, sink, ident), f"fluxo {source} para {sink}")
            flows.append({"de": source, "para": sink, "id": ident,
                          "p_mw": flow.real, "q_mvar": flow.imag})
        if checked(p.brnint(first, last, ident, "STATUS"), "validar ramo inicial") != 1:
            raise RuntimeError(f"O ramo inicial {first}-{last}/{ident} esta desligado.")
    balance = sum(row["p_mw"] for row in machines) - LOAD[2] - sum(row["p_mw"] for row in flows)
    if abs(balance) > 0.01:
        raise RuntimeError(f"Balanco de potencia ativa fora da tolerancia: {balance:.6f} MW")

    sav = output / "rede_3barras.sav"
    raw = output / "rede_3barras.raw"
    checked(p.save(str(sav)), "salvar o fluxo resolvido")
    checked(p.rawd_2(0, 1, [1, 1, 1, 0, 0, 0, 0], 0, str(raw)), "exportar RAW")
    checked(p.read(0, str(raw)), "reabrir RAW exportado")
    dynamics.solve(p)
    for row in buses:
        bus = row["barra"]
        voltage = checked(p.busdat(bus, "PU"), f"conferir tensao do RAW em {bus}")
        if abs(voltage - row["v_pu"]) > 1e-5:
            raise RuntimeError(f"A tensao do RAW nao confere na barra {bus}.")
    checked(p.case(str(sav)), "restaurar SAV da rede resolvida")
    return {"fluxo_de_potencia": machines, "fluxo_barras": buses, "fluxo_ramos": flows,
            "validacao_fluxo": {"convergiu": True, "desbalanco_mva": mismatch,
                                 "residuo_ativo_mw": balance, "raw_reaberto": True}}


def prepare_dynamics(p, cfg, output):
    """Convert load and machine records, generate GENCLS, select channels."""
    dyr = output / "gencls.dyr"
    dyr.write_text("".join(f"{bus} 'GENCLS' '{ident}' {h} {d} /\n"
                           for bus, ident, _, _, _, _, _, h, d in MACHINES), encoding="ascii")
    for stage in (1, 2, 3):
        checked(p.conl(0, 1, stage, [0, 0], [0.0, 100.0, 0.0, 100.0]),
                f"converter carga em impedancia constante, etapa {stage}")
    checked(p.cong(0), "converter geradores")
    checked(p.ordr(0), "ordenar rede")
    checked(p.fact(), "fatorar rede")
    checked(p.tysl(0), "resolver rede convertida")

    converted = output / "rede_convertida.sav"
    snapshot = output / "canais.snp"
    checked(p.save(str(converted)), "salvar a rede convertida")
    checked(p.dyre_new([1, 1, 1, 1], str(dyr), "", "", ""), "carregar modelos GENCLS")
    for offset, quantity in ((0, 1), (2, 7), (4, 2)):
        for index, (bus, ident) in enumerate(cfg["geradores"]):
            j = offset + index
            checked(p.machine_array_channel([j + 1, quantity, bus], ident, dynamics.CHANNELS[j]),
                    f"registrar canal {dynamics.CHANNELS[j]}")
    checked(p.voltage_channel([7, -1, -1, cfg["barra_em_falta"]], dynamics.CHANNELS[6]),
            "registrar tensao na barra de falta")
    checked(p.snap([-1, -1, -1, -1, -1], str(snapshot)), "salvar snapshot dos canais")
    return converted, snapshot


def run_dynamics(p, cfg, output, converted, snapshot, baseline):
    coarse, fine = (round(cfg["frequencia_hz"] * n) for n in cfg["passos_por_ciclo"])

    def trial(rate, ticks, outfile):
        step = 1 / rate
        duration = ticks / rate if ticks is not None else None
        trace, start, clear = dynamics.simulate(p, cfg, converted, snapshot, step, duration, outfile)
        record = dynamics.analyze(trace, cfg, step, duration, start, clear)
        print("RESULTADO", json.dumps(record, ensure_ascii=True), flush=True)
        return trace, record

    def sweep_trial(rate, ticks):
        outfile = output / f"sweep_{rate}_{ticks}.out"
        result = trial(rate, ticks, outfile)
        outfile.unlink()
        return result

    _, control = trial(fine, None, output / "controle_sem_falta.out")
    if control["classificacao"] != "estável" or control["amplitude_final_pp_deg"] > 0.01:
        raise RuntimeError("O controle sem falta nao permaneceu em equilibrio.")

    limits, sweep = [], []
    for rate in (coarse, fine):
        bracket, rows = dynamics.search_cct(sweep_trial, rate, cfg["duracoes_ms"])
        limits.append(bracket)
        sweep.extend(rows)
    if abs(limits[0]["estimativa_ms"] - limits[1]["estimativa_ms"]) > 2 * limits[0]["passo_ms"]:
        raise RuntimeError("A estimativa de tempo critico e sensivel ao passo escolhido.")

    cases = []
    for i, requested_ms in enumerate(cfg["exemplos_ms"], 1):
        name = ("estavel", "instavel")[i - 1] if baseline else f"caso_{i}"
        trace, record = trial(fine, round(requested_ms * fine / 1000), output / f"{name}.out")
        if baseline and record["classificacao"] != ("estável", "instável")[i - 1]:
            raise RuntimeError(f"A classificacao do caso de {requested_ms:g} ms mudou.")
        record.update({"duracao_solicitada_ms": requested_ms, "csv": f"{name}.csv",
                       "out": f"{name}.out"})
        dynamics.save_trace(output / record["csv"], trace)
        cases.append((trace, record))
    with (output / "varredura_cct.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=sweep[0])
        writer.writeheader()
        writer.writerows(sweep)
    dynamics.plot_angles(output, cases, limits[-1], source="PSS®E · rede criada via psspy")
    return {"controle_sem_falta": control, "cct": limits, "ensaios": [record for _, record in cases]}


def main(argv=None, *, api=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psse-home", type=Path, default=dynamics.PSSE_HOME)
    parser.add_argument("--saida", type=Path, default=HERE / "resultados")
    parser.add_argument("--duracoes-ms", type=float, nargs=2, metavar=("MS1", "MS2"))
    args = parser.parse_args(argv)
    cfg = json.loads((HERE / "cenario.json").read_text(encoding="utf-8-sig"))
    baseline = args.duracoes_ms is None and cfg["exemplos_ms"] == [280, 530]
    if args.duracoes_ms is not None:
        cfg["exemplos_ms"] = args.duracoes_ms
    if len(cfg["exemplos_ms"]) != 2 or not all(
        math.isfinite(ms) and 5 <= ms < (cfg["fim_s"] - cfg["aplicacao_s"] - 0.01) * 1000
        for ms in cfg["exemplos_ms"]
    ):
        parser.error("Informe duas duracoes de pelo menos 5 ms que terminem antes do fim do ensaio.")
    output = args.saida.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"A pasta de saida precisa estar vazia: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "cenario.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.environ.setdefault("MPLBACKEND", "Agg")
    log = output / "execucao_psse.log"
    console = sys.stdout
    version = None

    def stage(message):
        print(message, flush=True)
        print(message, file=console, flush=True)

    with log.open("w", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        stage("Inicializando PSS/E 35.6")
        p = initialize(args.psse_home) if api is None else api
        try:
            version = p.psseversion()
            stage("1/3 | Criando rede vazia, resolvendo fluxo e exportando SAV e RAW")
            build_network(p, cfg)
            flow = solve_and_export(p, output)
            stage("2/3 | Convertendo a rede, carregando GENCLS e preparando os canais")
            converted, snapshot = prepare_dynamics(p, cfg, output)
            stage("3/3 | Executando controle, faltas trifasicas e varredura do tempo critico")
            summary = run_dynamics(p, cfg, output, converted, snapshot, baseline)
        finally:
            if api is None:
                p.pssehalt_2()
    if any(issue in log.read_text(encoding="utf-8").casefold()
           for issue in ("initial conditions suspect", "network not converged", "network failed to converge")):
        raise RuntimeError("O log contem um aviso de condicao inicial ou convergencia.")
    result = {"origem": "PSS/E psspy, criado a partir de caso vazio", "versao_psse": version,
              "base_mva": SYSTEM_MVA, "tensao_nominal_kv": BASE_KV, "cenario": cfg, **flow, **summary}
    (output / "resumo.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
