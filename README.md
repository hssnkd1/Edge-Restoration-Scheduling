# Deadline-Aware Adaptive Scheduling of Iterative Image Restoration and Neural Inference on Embedded Edge Devices

Supplementary material S1  
Hassan K. Al-Mahdawi · Electronic and Computer Center, University of Diyala, Diyala, Iraq

This directory contains the C++17 worker, the trained weights, the Python experiment, two sets of host measurements, the statistical analysis and the five manuscript figures. The primary measurements are in `results/`. The second series is in `repeat/results/`. The same images and releases occur in both series. They do not count as independent test images.

Timing was measured inside a virtualized x86-64 Linux environment. The AArch64 logs establish agreement on a small functional test in QEMU. Physical embedded timing, energy and camera acquisition have yet to be measured.

[Board timing and energy measurement guide](MEASUREMENT.md) · [Numerical checks](results/verification.json) · [Primary results](results/main_total.csv) · [Second timing series](repeat/results/main_total.csv)

![Paired change in on-time correct classification across five loads](figures/Fig4_load.png)

The primary replay included 300,000 arrivals per policy. The adaptive rule exceeded two fixed iterations by 1.85 percentage points at load 0.25 and trailed by 1.69 points at load 0.95. Across the full design the difference was −0.14 points, with a paired 95% bootstrap interval of [−0.51, 0.24].

## Reproduce the reported comparisons offline

Use a Linux shell or Windows Subsystem for Linux, with Python 3.12, a compiler supporting C++17, and GNU Make. Run commands from this directory. Package installation may require network access. Once these dependencies are installed, neither the images nor PyTorch are needed for replay. The supplied Python scripts create new output directories and leave the archived results intact.

```bash
python3 -m venv ../edge-env
source ../edge-env/bin/activate
python3 -m pip install -r requirements-replay.txt
python3 reproduce.py ../primary-replay
python3 reproduce.py ../second-replay --repeat
```

The replay script compiles the worker, fits the calibration table again from measured data, generates the main arrivals, and runs the four trace experiments. It compares the resulting policy, streams, block records, statistical summaries and 500-request diagnostic with their archived counterparts. It also checks the timed predictions, recomputes deadline success directly from the archived job logs and regenerates all five figures. The direct clock measurements are inputs to this check. Replaying them cannot reproduce a particular sequence of operating system interruptions.

The primary check should return 162,560 on-time correct outputs for Adaptive, 162,980 for EDF2 and 156,234 for EDF6 out of 300,000 arrivals per policy. The direct clock experiment covers 360,000 requests across six policies. Its first series records 32,733, 32,743 and 31,145 successes for these same three policies out of 60,000 each. For a quick integrity check using the existing tables, run `python3 verify.py`.

## Run the complete experiment again

Create a separate destination for every measurement series. Use a little-endian Linux system with curl. Allocate at least 2 GB of working storage in addition to the software environment. Input preparation uses the original data providers or mirrors listed in `sources.json`. The seven files contain about 457 MB in total. Existing files are accepted only when their sizes and SHA-256 digests match. If an endpoint changes, an identical copy of the file can be placed under its listed name in the new `data/` folder.

```bash
python3 -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 new_run.py ../new-measurements
cd ../new-measurements
python3 fetch.py
python3 train.py
python3 external.py
CORE=5 bash profile_device.sh
```

Choose a permitted logical CPU on your machine for CORE. Omit the assignment to leave affinity unrestricted. The original runs used logical CPU 5. The worker runs one job at a time and polls a monotonic clock during the online experiment. Run this test on a machine where sustained CPU use is acceptable.

The default preparation step loads the supplied checkpoint, exports the folded network, reconstructs the input files, and evaluates the clean test set. To train from the original split in another new directory, use `TRAIN_THREADS=4 python3 train.py --train` in place of `python3 train.py`. The script saves per-epoch training accuracy. Independent builds can differ in floating-point behavior. The bundled weights define the network evaluated in the manuscript.

The measurement script compiles both programs, profiles the calibration and main sets, estimates new budgets, replays the four conditions, executes the six online policies and checks the logs. The reference for synthetic arrivals is the median of the new calibration inference times. New measurements can change this median and therefore the absolute deadlines and decisions. The figures generated in a new directory show the new run. The text in the manuscript describes the archived runs only.

## Measuring on a physical board

Input preparation can be completed on an x86 workstation. After running `external.py`, copy the newly prepared experiment folder to a little-endian Linux board. The seven downloaded source files need not be transferred. Keep the five files matching `data/*.bin`, `models/cnn.bin`, the results from input preparation, the source code and the scripts. The board needs a C++17 compiler, GNU Make, Python, NumPy, pandas, SciPy and Matplotlib. Compatible distribution packages can be used when exact wheels are unavailable. PyTorch and Arrow are used only during input preparation.

From the new folder on the board, run `CORE=0 bash profile_device.sh` with an available core. The script rebuilds the binaries, writes a platform record and recalibrates the timing table locally. Retain the entire results directory with the model and compiler flags. For a hardware study also record board revision, operating system, power mode, clock governor, cooling, temperature and background load. Repeating the streams in independent sessions will help quantify run-to-run timing variation. The [measurement guide](MEASUREMENT.md) describes timed policy windows, synchronized external power traces and Linux hwmon sampling. The scripts omit energy estimates when power readings are unavailable.

## AArch64 functional check

Run these optional commands from a newly measured directory where the input files and native check already exist. The archived reference used Zig 0.13.0 and QEMU user-mode 10.0.13. Set ZIG to the available executable. No emulator timing is used in any performance comparison.

```bash
make arm ZIG=zig
qemu-aarch64 ./profile.arm gaussian results/arm_profile.csv 64
qemu-aarch64 ./schedule.arm check gaussian results/arm_check.csv
python3 verify.py --images
```

The first check compares the predictions and residuals for 64 images at five checkpoints. The second checks two blocks of 250 requests using the same input timings on both instruction sets. The image check also recomputes the projected iteration in double precision using SciPy.

## Data and experimental design

| Input | Source and use |
|---|---|
| CIFAR-10 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html). The [Parquet mirror](https://huggingface.co/datasets/uoft-cs/cifar10) supplies 50,000 training and 10,000 test images. |
| CIFAR-10-C | [Zenodo record](https://doi.org/10.5281/zenodo.2535967). The [array mirror](https://huggingface.co/datasets/YashP54/cifar10-c) supplies Gaussian blur, defocus blur and labels. The program checks the complete label order. |
| CIFAR-10.1 | [Version 6 data](https://github.com/modestyachts/CIFAR-10.1/tree/master/datasets). A separate set of 2,000 images is used for transfer. |

Raw images remain with the dataset providers. Each test identity recurs across the three main conditions, loads and arrival processes. For a given condition, the nominal load is the median inference time divided by the intended mean interarrival time. The relative deadline is either four or eight times this median. The 250-request streams use independent block clocks. All policies receive the same releases in a given block.

| Seed | Use |
|---:|---|
| 27491 | CIFAR-10 train and calibration split, network initialization and training |
| 3456 | Three mixed corruptions for each calibration image |
| 872 | Balanced assignment of CIFAR-10-C severities |
| 874 | Mixed test corruption |
| 8127 | Transfer blur orientation, noise and identity order |
| 73291 | Main identity order, release processes and relative deadlines |
| 92391 | 10,000 paired bootstrap resamples at the block level |

## Reading the files

| File or group | Content |
|---|---|
| `kernels.hpp`, `profile.cpp`, `schedule.cpp` | Projection, blur, prediction, timing, queue management, stopping rule and logging |
| `models/cnn.pt`, `models/cnn.bin` | PyTorch state dictionary and folded float32 weights in the order used by the C++ worker |
| `models/policy.txt` | Median inference time, budget estimates, residual boundaries and conditional accuracies in the order read by Policy::load |
| `results/cal.csv`, `gaussian.csv`, `defocus.csv`, `noisy.csv`, `external.csv` | One row per observation. Indices 0–4 refer to 0, 2, 6, 14 and 30 iterations. Prefixes r, b, c, m and p give RMS residual, incremental restoration time, inference time, mean squared error and predicted class. Block b0 is the initial residual. |
| `results/cells.csv` | Frequencies and class accuracy by initial octile and residual ratio. At checkpoint zero the four copies are identical. Only ratio bin zero is queried at that checkpoint. |
| `results/*arrivals.txt` | Image index, dimensionless Poisson release time, dimensionless burst release time and relative deadline multiplier |
| `results/replay_*.csv`, `wall_*.csv` | Per-block outcomes for replay and direct timed execution. The field success gives on-time correct classifications. |
| `results/wall_*.csv.jobs` | Timed job records in the same order as the summary, 250 per block. A depth of −1 denotes rejection. The deadline column gives the allowed delay from arrival. |
| `results/main_*`, `host_*`, `shift_*` | Main replay, timed host and transfer replay summaries. Files ending in ci report Adaptive minus the comparator in percentage points. |
| `results/verification.json` | Clean logit differences, prediction agreement, numerical tests and job counts. Emulator checks appear in the primary series only. |
| `figures/` | Editable plotting logic is in figures.py. Vector PDF and high-resolution PNG copies plus captions are provided. |
| `References.txt` | Full bibliography in manuscript order, with source links |

Times in the raw files are microseconds. The paper converts selected latencies to milliseconds. The denominator of on-time correctness is all arrivals. Accuracy and average iterations among served requests use completed requests, including late completions. Each block percentile is calculated on the completed jobs, then averaged across blocks. Neither timing series is a worst-case execution-time analysis.

## Manuscript crosswalk

| Item | Reproducible source |
|---|---|
| Figure 1 and Tables 1 and 3 | Implementation and experimental design in train.py, external.py, kernels.hpp and schedule.cpp |
| Figure 2 and Table 2 | cells.csv and timings.csv using calibration rows |
| Figure 3 and Table 4 | restoration.csv and changes.csv |
| Tables 5–7 and Figure 4 | main_total.csv, main_load.csv and main_ci.csv |
| Transfer comparison | shift_total.csv, shift_load.csv and shift_ci.csv |
| Figure 5 and Table 8 | main_design.csv restricted to bursts, host_load.csv and host_ci.csv |
| Second timing series | repeat/results with its own calibration, profiles, streams, replay and wall-clock logs |

The fixed baselines are EDF0, EDF2, EDF6, EDF14 and EDF30. The guarded versions are Cap2, Cap6, Cap14 and Cap30. Head tests only the active deadline. Initial fixes a target at the first checkpoint. Free removes the time penalty. PriceLow and PriceHigh vary the coefficient, ReserveLow and ReserveHigh scale kernel budgets, Overhead5 varies dispatch cost, and StageTime uses an inference measurement specific to the selected depth.
