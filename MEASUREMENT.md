# Measuring the scheduling worker on a Linux board

## What has been tested

The two timing checks in [checks](checks) ran on a virtualized x86 host. Each processed 10,000 Gaussian-blurred inputs under each of six policies. These are software checks at loads 0.50 and 0.95. They are separate from the paper’s two host series and contain no power readings. The AArch64 executable completed a 250-request block under each policy in QEMU. Emulated durations have no role in the analysis.

The nine unit tests check unit conversion, interpolation, counts, error handling and the absence of energy columns in timing-only summaries. Both the external import and polling code were also tested with controlled software inputs. **No physical embedded board or meter has been evaluated.** Results from constant-power test inputs are excluded from the data.

## 1. Prepare inputs and calibrate locally

Use [the input preparation instructions](README.md#run-the-complete-experiment-again) through `python3 external.py` in a clean directory created by `new_run.py`. Transfer the prepared directory to a little-endian Linux board. A Python 3.10 or newer interpreter, C++17, Make, NumPy and pandas suffice for the steps below. If calibration has already been completed on that board by `profile_device.sh`, skip the first three commands.

```bash
make -B profile
CORE=0 bash measure.sh
python3 calibrate.py
make -B meter_run
python3 -m unittest -v test_meter.py
```

Select a permitted worker core in place of 0. The optional affinity control requires taskset. Use the same core for calibration and measurement. Record the board model and revision, OS, compiler flags, power mode, clock governor, cooling, background load, sensor or meter model, rail, calibration date, units, update interval and uncertainty. Allow the board to reach thermal equilibrium. Retain the calibration files and raw logs. Avoid mixing measurements from different boards.

## 2. Check the timing path

```bash
python3 meter.py run local_measurements/timing --device "board model and revision" \
  --dataset gaussian --load 0.50 --blocks 40 --rounds 1 --cpu 0
```

Without a sensor the summary contains timing and classification counts only. Each directory is created once. The benchmark reuses the worker from schedule.cpp. It loads the model and images, performs 32 warm-up passes and precomputes the release schedule. Each timed window covers one policy for all requested blocks. This includes waiting for releases and excludes model loading, scoring and writing logs. The worker has an independent clock origin in each 250-request block. Six rounds rotate each policy through all six execution positions. These grouped windows differ from the interleaved order used to construct the manuscript’s Table 8.

## 3. Choose one power measurement path

**A. Linux hwmon.** Check the board documentation, sensor name, rail label and units before use. The Linux [hwmon ABI](https://docs.kernel.org/hwmon/sysfs-interface.html#power) specifies instantaneous power inputs in microwatts. An individual component rail measures only that rail. The following path is illustrative. Replace it with the verified input for the instrument.

```bash
python3 meter.py run local_measurements/sensor --device "board model and revision" \
  --dataset gaussian --load 0.50 --cpu 0 --blocks 40 --rounds 6 \
  --power-input /sys/class/hwmon/hwmon0/power1_input \
  --rail "instrument and verified rail" --period-ms 5 --max-gap-ms 100 \
  --notes "cooling, governor, acquisition settings and meter calibration"
```

The collector timestamps each read at its midpoint on CLOCK_MONOTONIC. The sensor can update more slowly than the polling loop. Select the interval and maximum acceptable gap for the instrument. Compare with a timing-only run to check interference. Document the sensor’s own power draw and any scheduling overhead. Do not sum overlapping rails.

**B. External instrument.** Start logging before the timing command and finish after the last window. Export a CSV with the two columns `monotonic_ns,power_W`. The timestamp must be in nanoseconds on the same Linux CLOCK_MONOTONIC time base as the worker. Synchronize instruments with common markers or a calibrated time conversion and quantify drift. Wall-clock timestamps, relative seconds or the instrument’s own tick counter cannot be used directly.

```bash
python3 meter.py integrate local_measurements/timing/r00.csv synchronized.csv \
  local_measurements/timing/energy.csv --rail "meter model and input rail" --max-gap-ms 100
```

Repeat the import for each round. Keep the raw instrument file, its calibration and the clock conversion. Use a trace spanning each entire window. The integrator checks finite, nonnegative power, strictly increasing timestamps, at least two interior readings and the configured maximum gap. It interpolates at window boundaries and integrates the clipped samples by the trapezoidal rule. It refuses extrapolation and nonpositive integrated energy.

## 4. Evaluate and retain the evidence

Run both loads (0.50 and 0.95) for gaussian, defocus and noisy using separate output directories. Repeat in independent sessions. Check temperatures and clock throttling. Preserve metadata.json, the per-round window and block CSVs, the original sample series, and summary.csv. The sensor mode also saves read durations. Round order is part of the raw record.

| Quantity | Calculation |
|---|---|
| On-time correct (%) | 100 × correct responses within deadline / all arrivals |
| p95_ms | Nearest-rank 95th percentile of completed request latencies pooled within a window |
| energy_J | Gross integral of measured rail power over the window, including idle waiting |
| mean_W | Energy in joules / duration in seconds |
| mJ_per_arrival | 1,000 × energy in joules / all arrivals |
| mJ_per_success | 1,000 × energy in joules / on-time correct responses, blank when none succeed |

Pooled window latency differs from the manuscript’s mean of block percentiles. Use ratios of summed energies and counts across matched windows. Compare policies on matched image order, releases, calibration and sensor boundary. Quantify uncertainty across independent sessions. No idle baseline is subtracted. Board-wide claims require a verified whole-board input measurement.
