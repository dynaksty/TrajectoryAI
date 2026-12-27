# TrajectoryAI

A local highway trajectory forecasting lab built with Python 3.11, PyTorch and Streamlit. Watch the same scene with three predictors, inspect where the forecasts diverge and reproduce the results from the included checkpoint.

**Version 0.2 · Stages 1–4 · Synthetic data only**
[Руководство на русском](docs/GUIDE_RU.md) · [Walk through one example](notebooks/first_prediction.ipynb) · [Test metrics](demo/metrics.csv)

![A lane change at 5.6 seconds with observed and predicted paths](docs/forecast.svg)

*Lane change, vehicle 1, seed 42, frame 28. Blue shows the observed path, green the simulated future and orange the LSTM prediction. The lower strip expands the lateral axis.*

## What you can run

- Eight seeded scenarios cover cruising, acceleration and deceleration, following, lane changes, overtaking, dense traffic, emergency braking and a queue forming.
- Constant velocity (CV), constant acceleration (CA) and a two-layer LSTM forecast 25 positions from 15 observations at 5 Hz. The LSTM uses the selected vehicle's history and road features.
- Two independent random forests predict lane transitions and speed changes over the selected horizon. Each returns a three-class probability distribution. The dashboard compares the forecasts with recorded outcomes when the **Факт** layer is on.
- The Russian-language dashboard shows a metric close-up, the full horizon, six neighbor slots, live errors, inference time and simulation-only proximity indicators. Pause to scrub frame by frame.
- The included [checkpoint](demo/lstm.pt) runs on CPU or CUDA. No highD account, external API or training step is needed for the demo.

## Quick start

Extract the archive or clone the repository. Open its root directory. Install Python 3.11 first. The launchers create a local virtual environment and install dependencies on first use. They default to CPU if PyTorch is missing.

| Platform | Start |
| --- | --- |
| Windows | Double-click `start_windows.cmd` or run `.\start_windows.cmd` in PowerShell |
| Linux | Run `bash start_linux.sh` |

Open [localhost:8501](http://127.0.0.1:8501) if the browser does not open automatically. Stop the local server with Ctrl+C. Internet access is needed for package installation. The app runs locally afterwards.

### Manual setup on Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

These commands also work when PowerShell blocks activation scripts. Use `.\.venv\Scripts\python.exe` in place of `python` below.

### Manual setup on Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

### CUDA

For a GPU environment, replace the CPU installation line with the matching pip command for your driver and operating system from [PyTorch's installation selector](https://pytorch.org/get-started/locally/). Install the requirements afterwards. Check the active environment with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. The default device is `auto`. An explicit `--device cuda` fails clearly when CUDA is unavailable.

## Reproduce the experiment

Run from the root using the virtual environment's interpreter.

```bash
python -m pytest -q
python -m src.training.evaluate --device cpu
python -m src.simulation.generator --scenario all --seed 42
python -m src.training.train --device cpu
```

The evaluator reconstructs the eight held-out scenes from [the saved run](demo/run.json) and writes to `reports/replay/`. The generator exports optional CSVs to `data/synthetic/`. Training generates independent records in memory. It writes the validation-selected model to `checkpoints/lstm.pt` and results to `reports/`. Reload the dashboard after training. Local weights take precedence over the bundled demo. Move the local checkpoint aside to return to the demo.

For a quick pipeline check without replacing your local weights, run the following command.

```bash
python -m src.training.train --epochs 2 --scenes-per-kind 3 --max-cars 2 --device cpu --output reports/smoke
```

To evaluate your own run, use `python -m src.training.evaluate --run reports/run.json --weights checkpoints/lstm.pt --output reports/recheck`. The [YAML configuration](configs/config.yaml) controls timing, sampling, scene count, model and optimizer settings. Changing sampling rate, history or maximum forecast length requires retraining. The horizon selector displays a prefix of the forecast.

## Trajectory results

The demo used 48 training, 8 validation and 8 test recordings, with 6,912 / 1,152 / 1,152 windows. Seed 42. The best validation loss occurred at epoch 17 of 18. Each split contains independent recordings of the same eight scenario families. Windows overlap within each recording.

| Predictor | ADE (m) | FDE at 5 s (m) | Radial RMSE (m) | 1 s (m) | 3 s (m) | Median CPU time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | 1.566 | 4.266 | 4.639 | 0.190 | 1.634 | 0.007 |
| Constant acceleration | 0.893 | 3.063 | 3.887 | **0.033** | 0.774 | 0.014 |
| LSTM | **0.382** | **1.185** | **2.182** | 0.045 | **0.356** | 0.713 |

![Displacement errors by horizon on the synthetic test split](demo/errors.png)

[Full precision](demo/metrics.csv) · [Per recording](demo/by_scene.csv) · [Learning curve](demo/training.csv) · [Environment](demo/environment.txt)

CA wins at 1 s. The LSTM has the lowest aggregate ADE and FDE. In the perfectly uniform scene CV is essentially exact while the LSTM adds a small correction. There is only one held-out recording per family. These results establish a reproducible synthetic baseline. Generalization to measured traffic remains an open question.

Timing is the median of 100 single-window calls after warm-up with prebuilt local features. Neural timing includes normalization and tensor transfers. Dashboard timing also includes feature construction. Hardware and runtime load affect latency.

## Maneuver classification

The lateral target is the **first** lane boundary crossed by the vehicle center within the selected horizon. Higher lane indices are to the left. The longitudinal target uses the **net** change in forward speed. A gain of at least 1.5 m/s means acceleration, a loss of at least 1.5 m/s means deceleration. Both events can occur together. Change the threshold in `configs/config.yaml` and retrain for a different definition.

Each forest reads 55 features, including the requested horizon, the vehicle's observed motion and the six current neighbor slots with presence masks. Class weights are balanced per bootstrap sample. A separate multinomial logistic calibrator fits each forest's log probabilities on validation records. The trajectory LSTM remains unchanged.

### Measured 5-second results

The classification experiment extends the original split with three further independent sets of scenes. Of 256 recordings, 192 trained the forests, 32 calibrated them and 32 were held out. The 5-second test contains 4,608 overlapping windows. Each row represents an observation window, so multiple rows can describe one physical event.

| Task | Accuracy | Macro precision | Macro recall | Macro F1 | Always keep / steady |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lane transition | 99.44% | 0.998 | 0.774 | 0.854 | 98.37% |
| Speed change | 93.14% | 0.917 | 0.836 | 0.872 | 75.04% |

The lane model identified 30 of 36 left transitions and 19 of 39 right transitions. This asymmetry matters more than the high aggregate accuracy. In 49 positive windows the observed lateral speed stayed below 0.1 m/s in magnitude. The model got the direction right in 31 of those windows. Scripted traffic gaps can reveal the upcoming maneuver. Real-world early prediction remains unverified.

![Confusion matrices and one-vs-rest precision-recall curves](demo/maneuvers/performance.png)

[Scores by horizon](demo/maneuvers/metrics.csv) · [Per-class PR-AUC and AP](demo/maneuvers/classes.csv) · [Confusion matrices](demo/maneuvers/confusion.csv) · [Lateral motion breakdown](demo/maneuvers/motion.csv) · [Russian tutorial](docs/MANEUVERS_RU.md)

### Replay or retrain both classifiers

The bundled [numeric checkpoint](demo/maneuvers.npz) is ready to use. The first command below replays the saved test split. The second trains new classifiers on CPU. The third reproduces the new run.

```bash
python -m src.training.evaluate_maneuvers
python -m src.training.train_maneuvers
python -m src.training.evaluate_maneuvers --run reports/maneuvers/run.json --weights checkpoints/maneuvers.npz --output reports/maneuvers_recheck
```

Local classifiers in `checkpoints/maneuvers.npz` take priority over the demo. Run `python -m src.training.train_maneuvers --split-repeats 1 --output reports/quick` for a smaller experiment without replacing the active weights. For reproducibility, each run includes a recording manifest, model checksum and configuration. Training exports numeric arrays and compares their predictions to scikit-learn on the validation split. The loader disables pickle.

## Design

1. `src/simulation` integrates bounded IDM-like car following and scripted smooth lane changes. It exports SI-valued vehicle-centered samples.
2. `src/data` splits by recording, translates each track to its last observed position and fits a standardizer on training histories only.
3. `src/models` contains the analytical baselines and a 212,274-parameter LSTM. Its linear head corrects the observed velocity separately for each future step. Summing those increments yields positions in meters.
4. `src/training` uses weighted Smooth L1, AdamW, gradient clipping and validation-based early stopping. The test set is evaluated after model selection.
5. `src/inference`, `src/metrics`, `src/visualization` and `app/main.py` separate prediction, comparison, rendering and playback.

## Scope and next experiments

This is a research simulator. It has no connection to a vehicle control system. Its proximity indicators use simplified geometry and sampled times. They cannot establish real-world safety.

Future work includes a controlled comparison with an interaction-aware LSTM, and a real-data adapter for [highD](https://levelxdata.com/highd-dataset/). The current CSV reader accepts the project's own schema. No highD data or access credentials are included. Argoverse 2 is a later extension.

Longitudinal dynamics follow the [Intelligent Driver Model](https://traffic-simulation.de/info/info_IDM.html) with bounded accelerations and scripted events. Lane-change timing is scenario-driven. No MOBIL implementation is claimed.
