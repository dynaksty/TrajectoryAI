# TrajectoryAI

[Русский](README.md) · **English**

TrajectoryAI predicts vehicle trajectories and maneuvers on a three-lane highway. The default configuration uses 3 seconds of motion history to forecast the next 5 seconds. At 5 Hz, each sample contains 15 observations and 25 future positions.

![Lane change forecast](docs/forecast.svg)

The Streamlit dashboard displays observed motion in blue, the simulated future in green and the predicted path in orange. It compares both neural networks on the same frame and displays maneuver probabilities and vehicle proximity metrics.

## Methods

A simulator based on a simplified Intelligent Driver Model generates eight traffic scenarios, including overtaking, lane changes, emergency braking and queue formation. Longitudinal acceleration depends on speed and the gap to the lead vehicle. Each scenario specifies lane-change timing.

Four models predict trajectories.

- **CV** extrapolates the last observed velocity.
- **CA** assumes constant acceleration throughout the forecast.
- **LSTM** processes 14 vehicle and road features per observation. The network predicts velocity corrections that are integrated into displacements from the last observed position.
- **Interaction LSTM** also uses relative positions and velocities of up to six vehicles ahead and behind in the current and adjacent lanes. Presence masks identify missing neighbors.

Two independent random forests classify lane transitions and changes in longitudinal speed. This allows the system to predict simultaneous braking and lane changes. Class probabilities are calibrated on validation recordings.

## Results

All data are synthetic. The trajectory experiment uses 48 training, 8 validation and 8 test recordings. Recordings were split before window extraction. Normalization statistics were fitted on training data only.

| Model | ADE (m) | FDE at 5 s (m) | RMSE (m) |
| --- | ---: | ---: | ---: |
| CV | 1.566 | 4.266 | 4.639 |
| CA | 0.893 | 3.063 | 3.887 |
| LSTM | 0.382 | 1.185 | 2.182 |
| Interaction LSTM | **0.364** | **1.089** | **2.086** |

Including neighbors reduced aggregate ADE by 4.7% across 1,152 test windows. Four of eight recordings showed an improvement, with the largest gain in the overtaking scene. Performance on real traffic data remains unverified.

[Trajectory metrics](demo/interaction/metrics.csv) · [Per-recording results](demo/interaction/by_scene.csv) · [Maneuver classification](demo/maneuvers/metrics.csv)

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
