# Automate PSS®E with Python

Build a 230 kV, 60 Hz, three-bus system on a 100 MVA base. Run a three-phase fault and use the exported channels to explain when the generators remain in synchronism.

## 1. Select your interpreter

This lab targets PSS®E 35.6 with its licensed `PSSPY311` API and 64-bit Python 3.11. Open PowerShell in the project root, the directory containing `aula_psse_python`. Adjust the Python path to your installation and install NumPy and Matplotlib into that interpreter if needed.

```powershell
$py311 = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
& $py311 --version
& $py311 -m pip install numpy matplotlib
```

The script uses the standard PSS®E 35.6 installation directory. Pass `--psse-home` with the installed version directory if yours is elsewhere. During startup and the sweep, follow `execucao_psse.log` in the chosen output directory.

## 2. Build and solve the network

Open [`laboratorio_psse.py`](laboratorio_psse.py). The script starts an empty case with `newcase_2`. It adds three buses, two generators, one load and three branches through `bus_data_4`, `plant_data_4`, `machine_data_4`, `load_data_6` and `branch_data_3`. The model values are grouped in the source so you can trace them to the API arguments.

| Element | Setting |
| --- | --- |
| Bus 101 | PV bus with generator G1 |
| Bus 102 | Intermediate bus selected for the fault |
| Bus 201 | Reference bus with generator G2 and a 140 MW, 25 MVAr load |
| Paths | Direct 101–201 line and a second path through bus 102 |
| Dynamics | Two `GENCLS` machines. G2 has finite inertia during dynamics |

The script solves the power flow with `fnsl`, checks convergence, and saves the native case. It also writes a `GENCLS` DYR file, prepares the converted network, and saves a snapshot with the channel definitions.

## 3. Run the transient study

```powershell
& $py311 -X utf8 -B -u .\aula_psse_python\laboratorio_psse.py --saida .\aula_psse_python\minha_simulacao
```

Use a new output directory for each run. The supplied `resultados` directory contains the verified run that appears in the video. Each trial starts from the same prepared case and snapshot. The fault begins at **1.000 s** at bus 102. For a nominal **280 ms** fault, target **1.280 s** for clearing. For **530 ms**, target **1.530 s**. Clear the fault and disconnect bus 102 at the same simulation time. This opens both branches through bus 102 and leaves the direct 101–201 line in service.

The program writes the two achieved event times, checks the post-fault branch statuses, and advances to 15 s. `dyntools.CHNF` reads the `.out` channels. The relative rotor angle is $\Delta\delta(t)=\operatorname{unwrap}(\delta_1(t)-\delta_2(t))$. The numerical sweep closes the CCT bracket by shortening the gap between the last stable fault duration and the first unstable one.

## 4. Turn the simulator outputs into a report

```powershell
& $py311 -B .\aula_psse_python\gerar_relatorio.py --resultados .\aula_psse_python\minha_simulacao
```

Open `aula_psse_python/minha_simulacao/relatorio/relatorio.html`. The generator reads the two channel CSVs, `varredura_cct.csv`, and `resumo.json`. It checks channel sample counts, achieved fault durations and sweep endpoints before drawing the graphs. It creates `angulos.png`, `varredura.png` and the HTML report. Keep the three files together for offline viewing. The supplied report is at `aula_psse_python/resultados/relatorio/relatorio.html`.

| Output | Use |
| --- | --- |
| `rede_3barras.sav`, `rede_3barras.raw`, `gencls.dyr` | Reopen or inspect the model created by Python |
| `rede_convertida.sav`, `canais.snp` | Restore the same dynamic initial conditions and channels |
| `estavel.out`, `instavel.out`, matching `.csv` files | Plot individual and relative rotor angles |
| `resumo.json`, `varredura_cct.csv`, `execucao_psse.log` | Check the operating point, event times, stability, integration steps and clearing-time bracket |

## 5. Practice without rebuilding the topology

Predict the outcomes at **380 ms** and **430 ms**. Re-run with the same fault bus and switching sequence in a separate output folder.

```powershell
& $py311 -X utf8 -B -u .\aula_psse_python\laboratorio_psse.py --duracoes-ms 380 430 --saida .\aula_psse_python\meu_exercicio
& $py311 -B .\aula_psse_python\gerar_relatorio.py --resultados .\aula_psse_python\meu_exercicio
```

Compare the achieved durations with the CCT bracket. Include both $\Delta\delta(t)$ traces and the first pole-slip time where it occurs. Explain why the direct path remains in service after clearing.

## Rebuild the video

`produzir_video.py` uses the recorded English narration, cue timings and captions bundled in `narracao/`. It requires FFmpeg, LaTeX with `dvipng`, Pillow, Pygments, NumPy, Matplotlib and Schemdraw. The slides pair code excerpts with the circuit. The lines, buses, switches, formulas and plotted results are highlighted when the corresponding words are spoken. Open the lab source for the complete argument lists and return-code checks.

`desenhar_unifilar.py --video-only` regenerates the compact figures with Schemdraw. The English voice is Jasper from KittenTTS Mini 0.8. To revise the narration, edit `SCRIPT` in `trocar_narracao.py` and the matching phrases in `destaques_aula.py`. To prepare an isolated voice environment, run the following from the project root.

```powershell
& $py311 -m venv .venv-voice
$voicePython = '.\.venv-voice\Scripts\python.exe'
& $voicePython -m pip install https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl
```

Save `config.json`, `kitten_tts_mini_v0_8.onnx` and `voices.npz` from the model repository in a local folder such as `.\kitten-tts-mini`. [KittenTTS Mini 0.8 model files](https://huggingface.co/KittenML/kitten-tts-mini-0.8/tree/main)

```powershell
& $voicePython -B .\aula_psse_python\trocar_narracao.py --modelo .\kitten-tts-mini --saida .\aula_psse_python\narracao
```

After re-recording, regenerate the cue times and subtitles with `sincronizar_destaques.py`. Set `$asrPython` to an interpreter with `faster-whisper` installed and point `--modelo-asr` at a downloaded English model directory.

```powershell
& $asrPython -B .\aula_psse_python\sincronizar_destaques.py --narracao .\aula_psse_python\narracao --modelo-asr .\whisper-base-en
& $py311 -B .\aula_psse_python\produzir_video.py
```

Run only `produzir_video.py` to rebuild the MP4 from the bundled recording.
