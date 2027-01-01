# TrajectoryAI

[Русский](README.md) · **English**

TrajectoryAI predicts vehicle trajectories and maneuvers on multilane highways. The default configuration uses 3 seconds of motion history to forecast the next 5 seconds. At 5 Hz, each sample contains 15 observations and 25 future positions.

![Lane change forecast](docs/forecast.svg)

The Streamlit dashboard displays observed motion in blue, the observed future in green and the predicted path in orange. It compares both neural networks on the same frame and displays maneuver probabilities and vehicle proximity metrics.

## Methods

A simulator based on a simplified Intelligent Driver Model generates eight traffic scenarios, including overtaking, lane changes, emergency braking and queue formation. Longitudinal acceleration depends on speed and the gap to the lead vehicle. Each scenario specifies lane-change timing.

Four models predict trajectories.

- **CV** extrapolates the last observed velocity.
- **CA** assumes constant acceleration throughout the forecast.
- **LSTM** processes 14 vehicle and road features per observation. The network predicts velocity corrections that are integrated into displacements from the last observed position.
- **Interaction LSTM** also uses relative positions and velocities of up to six vehicles ahead and behind in the current and adjacent lanes. Presence masks identify missing neighbors.

Two independent random forests classify lane transitions and changes in longitudinal speed. This allows the system to predict simultaneous braking and lane changes. Class probabilities are calibrated on validation recordings.

## Evaluation on recorded traffic

Two one-minute NGSIM I-80 clips were used for training and a third for checkpoint selection and probability calibration. Both test roads were held out. The same test windows were also evaluated with the networks trained in simulation.

| Test road | Windows | CV, m | CA, m | LSTM trained on I-80, m | Interaction LSTM trained on I-80, m |
| --- | ---: | ---: | ---: | ---: | ---: |
| NGSIM US-101 | 19,117 | 2.778 | 3.297 | 3.102 | **2.462** |
| I-24 MOTION | 1,246 | **3.161** | 3.219 | 5.075 | 6.307 |

The table shows average displacement error over five seconds. Neighbor context reduced ADE by 20.7% relative to the ego-only LSTM on US-101. Constant velocity performed best on the I-24 sample. That sample covers one minute of westbound traffic from a public third-party conversion with incomplete vehicle coverage. Windows overlap.

![Comparing transfer from simulation and I-80](demo/highway/transfer.png)

The **Дорожные данные** view includes error curves, confusion matrices and live inference on 20 local examples per road. It supports switching between simulation and I-80 weights. The dashboard runs without downloading the raw recordings.

[Data sources and usage terms](demo/highway/DATA.md) · [Protocol and CLI commands in Russian](docs/HIGHWAY_RU.md) · [Trajectory errors](demo/highway/metrics.csv) · [Maneuver scores](demo/highway/maneuvers/metrics.csv)

## Simulation benchmark

The trajectory networks used 48 synthetic recordings for training and 8 for validation. The test set contains 96 new recordings, 12 per scenario type. Recordings were split before window extraction. Normalization statistics were fitted on training data only.

The evaluation covers 13,824 test windows and five paired training runs. All errors are in meters. The table pools individual prediction errors across runs.

| Model | ADE | FDE at 5 s | RMSE | At 1 s | At 3 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CV | 1.530 | 4.137 | 4.601 | 0.188 | 1.607 |
| CA | 0.874 | 2.969 | 3.895 | **0.035** | 0.765 |
| LSTM | 0.380 | 1.165 | 2.161 | 0.043 | 0.358 |
| Interaction LSTM | **0.336** | **0.999** | **1.934** | 0.047 | **0.323** |

Including neighbors reduced aggregate ADE by 11.7% and FDE by 14.2%. Mean ADE improved on 63 of 96 recordings. Overtaking showed the largest gain. The baseline LSTM was more accurate in dense traffic.

![Error by forecast horizon and paired ADE differences by scenario](demo/study/comparison.png)

At five seconds, macro F1 reached 0.926 for lane transitions and 0.864 for speed changes. The model comparison view includes scenario filters, confusion matrices, precision–recall curves and replay of the largest prediction errors.

[Study report in Russian](docs/STUDY_RU.md) · [Trajectory metrics](demo/study/metrics.csv) · [Uncertainty estimates](demo/study/intervals.csv) · [Maneuver scores](demo/study/maneuvers/metrics.csv)

## Local setup

Python 3.11 is required. The commands below run from the root of the extracted [ZIP archive](https://github.com/dynaksty/TrajectoryAI/archive/refs/heads/main.zip) or cloned repository. Trained models are included.

### Windows PowerShell

```powershell
.\start_windows.cmd
```

The launcher also supports a double-click in File Explorer.

### Linux

```bash
bash start_linux.sh
```

On first launch, the scripts create a virtual environment and download dependencies. The app runs at [http://127.0.0.1:8501](http://127.0.0.1:8501). Ctrl+C stops the server.

### CPU and CUDA

The launchers install CPU PyTorch if the package is missing. GPU execution requires a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) in `.venv`. The default `auto` setting selects the available device. Sampling rate, time horizons and training parameters are defined in [config.yaml](configs/config.yaml).
