# TrajectoryAI

[Русский](README.md) · **English**

A local highway trajectory forecasting lab built with Python 3.11, PyTorch and Streamlit. Watch the same scene with four predictors, inspect where the forecasts diverge and reproduce the results from the included checkpoints.

**Version 0.3 · Stages 1–5 · Synthetic data only**
[Руководство на русском](docs/GUIDE_RU.md) · [Walk through one example](notebooks/first_prediction.ipynb) · [Test metrics](demo/interaction/metrics.csv)

![A lane change at 5.6 seconds with observed and predicted paths](docs/forecast.svg)

*Lane change, vehicle 1, seed 42, frame 28. Blue shows the observed path, green the simulated future and orange the LSTM prediction. The lower strip expands the lateral axis.*

## What you can run

- Eight seeded scenarios cover cruising, acceleration and deceleration, following, lane changes, overtaking, dense traffic, emergency braking and a queue forming.
- Constant velocity (CV), constant acceleration (CA) and two LSTM variants forecast 25 positions from 15 observations at 5 Hz. The baseline LSTM reads the selected vehicle's motion and road features. Interaction LSTM also reads six masked neighbor slots at every observation. Choose **LSTM + соседи** to see its path. The error plot compares both networks on the same frame.
- Two independent random forests predict lane transitions and speed changes over the selected horizon. Each returns a three-class probability distribution. The dashboard compares the forecasts with recorded outcomes when the **Факт** layer is on.
- The Russian-language dashboard shows a metric close-up, the full horizon, six neighbor slots, live errors, inference time and simulation-only proximity indicators. Pause to scrub frame by frame.
- The bundled [baseline](demo/lstm.pt) and [interaction](demo/interaction_lstm.pt) models run on CPU or CUDA. No highD account, external API or training step is needed for the demo.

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
python -m src.training.evaluate_interaction --device cpu
python -m src.simulation.generator --scenario all --seed 42
python -m src.training.train_interaction --device cpu
```

The evaluator verifies both checkpoint hashes and rebuilds the eight held-out recordings from the [manifest](demo/interaction/run.json). Its output goes to `reports/interaction_replay/`. The generator exports optional CSVs to `data/synthetic/`. Paired training generates the data in memory, writes two weights files to `checkpoints/` and saves the results to `reports/interaction/`. Reload the dashboard to pick up local weights. Move them aside to restore the demo.

For a small run without replacing active weights, execute the first command below. The second command replays that run.

```bash
python -m src.training.train_interaction --epochs 2 --scenes-per-kind 3 --max-cars 2 --device cpu --output reports/smoke
python -m src.training.evaluate_interaction --run reports/smoke/reports/interaction/run.json --weights reports/smoke/checkpoints --output reports/recheck
```

The [configuration](configs/config.yaml) controls sampling, scene count, model and optimizer settings. Changing sampling rate, history or maximum forecast length requires retraining both networks and the classifiers. The horizon selector displays a prefix of each trajectory forecast. The original ego-only experiment is still available through `python -m src.training.train` and `python -m src.training.evaluate`.

## Trajectory results

The demo used 48 training, 8 validation and 8 test recordings, with 6,912 / 1,152 / 1,152 windows. Seed 42. Both networks reached their lowest validation loss at epoch 17 of 18. They started with identical shared weights and used the same batch order on CPU. Each split contains independent recordings of the same eight scenario families. Windows overlap within each recording.

| Predictor | ADE (m) | FDE at 5 s (m) | Radial RMSE (m) | 1 s (m) | 3 s (m) | Median CPU time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | 1.566 | 4.266 | 4.639 | 0.190 | 1.634 | 0.005 |
| Constant acceleration | 0.893 | 3.063 | 3.887 | **0.033** | 0.774 | 0.008 |
| LSTM | 0.382 | 1.185 | 2.182 | 0.045 | 0.356 | 0.427 |
| Interaction LSTM | **0.364** | **1.089** | **2.086** | 0.051 | **0.349** | 0.508 |

The interaction model reduced mean ADE by 4.7% and FDE by 8.1% on this split. It improved ADE on four of the eight recordings and 450 of the 1,152 windows. A few large corrections in the overtaking scene strongly influence the mean. Excluding that recording in a sensitivity check changes mean ADE from 0.377 m for the baseline to 0.388 m for the interaction model. CA wins at one second. There is only one held-out recording per family. Generalization to measured traffic remains an open question.

![Change in ADE per held-out recording](demo/interaction/ade_difference.png)

[Full precision](demo/interaction/metrics.csv) · [Per recording](demo/interaction/by_scene.csv) · [Per window](demo/interaction/windows.csv) · [Errors by horizon](demo/interaction/errors.png) · [Environment](demo/environment.txt)

Timing is the median of 100 single-window calls after warm-up with prebuilt local features. Neural timing includes normalization and tensor transfers. Dashboard timing includes ego feature extraction from the table and excludes neighbor lookup and the second model. Hardware and runtime load affect latency.

## Maneuver classification

The lateral target is the **first** lane boundary crossed by the vehicle center within the selected horizon. Higher lane indices are to the left. The longitudinal target uses the **net** change in forward speed. A gain of at least 1.5 m/s means acceleration, a loss of at least 1.5 m/s means deceleration. Both events can occur together. Change the threshold in `configs/config.yaml` and retrain for a different definition.

Each forest reads 55 features, including the requested horizon, the vehicle's observed motion and the six current neighbor slots with presence masks. Class weights are balanced per bootstrap sample. A separate multinomial logistic calibrator fits each forest's log probabilities on validation records. These classifiers are independent of both trajectory models.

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
3. `src/models` contains the analytical baselines and a 212,274-parameter LSTM. Its linear head corrects the observed velocity separately for each future step. Summing those increments yields positions in meters. Interaction LSTM adds a zero-initialized projection from 36 neighbor values to 14 channels. It adds 504 parameters. See the [Russian walkthrough](docs/INTERACTION_RU.md).
4. `src/training` uses weighted Smooth L1, AdamW, gradient clipping and validation-based early stopping. The test set is evaluated after model selection.
5. `src/inference`, `src/metrics`, `src/visualization` and `app/main.py` separate prediction, comparison, rendering and playback.

## Scope and next experiments

This is a research simulator. It has no connection to a vehicle control system. Its proximity indicators use simplified geometry and sampled times. They cannot establish real-world safety.

Future work includes multi-seed comparisons, uncertainty intervals across independent recordings and a real-data adapter for [highD](https://levelxdata.com/highd-dataset/). The current CSV reader accepts the project's own schema. No highD data or access credentials are included. Argoverse 2 is a later extension.

Longitudinal dynamics follow the [Intelligent Driver Model](https://traffic-simulation.de/info/info_IDM.html) with bounded accelerations and scripted events. Lane-change timing is scenario-driven. No MOBIL implementation is claimed.
