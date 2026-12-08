# Rotor-Angle Stability and Critical Clearing Time with PSS®E and Python

Build a three-bus power system from an empty PSS®E case. Automate the power flow, initialize two synchronous machines, run a three-phase short circuit, and turn the rotor-angle channels into an engineering report. A separate SciPy implementation lets students reproduce the classical-model exercise directly in Python.

## The three-bus case

![Three-bus single-line diagram with the short circuit at bus 102](aula_psse_python/figuras/unifilar_video_durante_falta.png)

The 230 kV, 60 Hz system has a 100 MVA network base. Generator G1 is at bus 101. G2 and a 140 MW, 25 MVAr load are at bus 201. The solid three-phase fault starts at bus 102 at a nominal 1.000 s. Clearing opens branches 101–102 and 102–201 while the direct 101–201 branch stays in service.

| Requested fault duration | PSS®E achieved duration | Rotor response |
| --- | ---: | --- |
| 280 ms | 280.204 ms | Stable. The relative rotor angle settles. |
| 530 ms | 530.200 ms | Unstable. The relative rotor angle advances through a full electrical turn. |

The fine PSS®E sweep brackets the critical clearing time between **408.848 ms** and **409.369 ms**, with a midpoint estimate of **409.108 ms**. These values apply to the stated operating point, fault and switching sequence.

![Individual and relative rotor angles for the stable and unstable PSS/E runs](aula_psse_python/resultados/relatorio/angulos.png)

## Run the lab

Use Python 3.11 x64 with a licensed PSS®E 35.6 installation and its `PSSPY311` API for the native runs. Open PowerShell at the repository root and select that interpreter. The reporting and SciPy workflows can also use the included data on a machine without PSS®E.

```powershell
python -m pip install -r requirements.txt
python -B -u .\aula_psse_python\laboratorio_psse.py --saida .\runs\psse
python -B .\aula_psse_python\gerar_relatorio.py --resultados .\runs\psse
```

Open `runs/psse/relatorio/relatorio.html`. The lab writes the solved RAW and SAV, the GENCLS model data, the converted case and snapshot, native channel files, CSV exports, and the clearing-time sweep.

| Start here | What you can do |
| --- | --- |
| [Step-by-step PSS®E lab](aula_psse_python/README.md) | Inspect the network, run with `psspy`, and try the 380 ms and 430 ms exercise. |
| [Editable equipment and fault settings](aula_psse_python/cenario.json) | Choose generators, fault bus, switching branches, trial durations and integration steps. |
| [Native result summary](aula_psse_python/resultados/resumo.json) and [sweep CSV](aula_psse_python/resultados/varredura_cct.csv) | Check achieved event times, control run and CCT bracket. |
| [Saved HTML report](aula_psse_python/resultados/relatorio/relatorio.html) | Open locally after cloning to view the plots and numerical results. |

## Run the independent SciPy model

```powershell
python -B .\referencia_classica.py --saida .\runs\scipy
```

This path reads the included RAW and DYR, reduces the network and integrates the classical swing equations with `solve_ivp`. Its CCT estimate is **407.428 ms**. Compare the independent trajectory and stability classifications against the native PSS®E outputs. The [SciPy result summary](referencia/resumo_referencia.json) records the solver settings and the fine bracket.

## Video lesson

The English lesson walks through building the case, applying and clearing the short circuit, and reading the plots. The circuit, the code and the rotor-angle curves are highlighted as the narrator names them. [Watch the 4-minute 34-second lesson on YouTube](https://www.youtube.com/watch?v=tsWwNZzuw4A).

- [Download the revised MP4](https://github.com/angelohafner/psse-python-three-bus-rotor-angle-stability-and-critical-clearing-time-lab/releases/download/v1.0.0/psse_with_python_from_scratch_en.mp4)
- [Download the editable kit](https://github.com/angelohafner/psse-python-three-bus-rotor-angle-stability-and-critical-clearing-time-lab/releases/download/v1.0.0/kit_editavel_psse_python.zip)

The [chapter list](media/chapters.txt) and [English captions](media/captions.en.srt) are included.
