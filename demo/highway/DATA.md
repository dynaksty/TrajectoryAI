# Measured traffic samples and evaluation artifacts

The two NPZ examples at the root of this folder contain **derived observations**. Each file holds 20 randomly selected test windows with ego history, masked relative neighbor states and observed future displacement. Coordinates are local. Absolute times, absolute locations and vehicle identifiers are excluded. The neural networks and forests in this directory were fitted on NGSIM I-80. This folder contains no original archives.

## NGSIM

U.S. Department of Transportation, Federal Highway Administration. [Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data](https://data.transportation.gov/d/8ect-6jqj). I-80 and US-101 freeway observations. [Field descriptions and source](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj).

## I-24 MOTION

The I-24 samples come from the public [fatlonder/i24 conversion](https://huggingface.co/datasets/fatlonder/i24/tree/6ff3188975ebcb11aaeee5ab6a0643def05a4c3e). The conversion is maintained by a third party. See the [official project](https://i24motion.org/data) and [full I-24 MOTION Data Use Agreement](https://github.com/I24-MOTION/I24M_documentation#data-use-agreement). Those terms continue to apply to the derived data. Academic and commercial use is permitted. Re-identification or activities that could harm any person in the data are prohibited. Retain the terms when sharing data or derivative products. Data are provided as is, without warranties. Academic publications using the data must cite the following work.

Gloudemans, D., Wang, Y., Ji, J., Zachar, G., Barbour, W., Hall, E., Cebelak, M., Smith, L. and Work, D.B. (2023). [I-24 MOTION: An instrument for freeway traffic science](https://doi.org/10.1016/j.trc.2023.104311). Transportation Research Part C: Emerging Technologies, 155, 104311.

[Protocol and limitations in Russian](../../docs/HIGHWAY_RU.md) · [Input checksums](../../configs/highway_sample.json)
