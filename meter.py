"""Time each policy in a separate window. Integrate a validated, same-clock power trace."""
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time

POLICIES = {"EDF0", "EDF2", "EDF6", "Cap6", "Initial", "Adaptive"}
TIMING = ["duration_s", "on_time_correct_pct", "drop_pct", "late_pct"]
ENERGY = ["energy_J", "mean_W", "mJ_per_arrival", "mJ_per_success",
          "interior_samples", "longest_gap_ms"]


def clock():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def write_rows(path, rows):
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_trace(t, w):
    if len(t) != len(w) or len(t) < 2:
        raise ValueError("Power trace needs at least two timestamped readings")
    if any(a >= b for a, b in zip(t, t[1:])):
        raise ValueError("Timestamps must be strictly increasing")
    if any(not math.isfinite(v) or v < 0 for v in w):
        raise ValueError("Power must be finite and nonnegative")


def integrate(t, w, start, end, max_gap_ms):
    """Trapezoidal rule with boundary interpolation. Inputs are ns and W."""
    if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError("Invalid sample gap bound")
    if not t[0] <= start < end <= t[-1]:
        raise ValueError("Power readings must bracket the entire window")
    first = bisect.bisect_right(t, start) - 1
    last = bisect.bisect_left(t, end)
    pieces = []
    widest = 0
    for j in range(first, last):
        gap = t[j+1] - t[j]
        widest = max(widest, gap)
        a, b = max(start, t[j]), min(end, t[j+1])
        slope = (w[j+1] - w[j]) / gap
        left = w[j] + slope * (a - t[j])
        right = w[j] + slope * (b - t[j])
        pieces.append((left + right) * .5 * ((b - a) * 1e-9))
    if widest > 1e6 * max_gap_ms:
        raise ValueError("Gap between measured samples exceeds the declared limit")
    return math.fsum(pieces), last - first - 1, widest / 1e6


def validate_windows(rows):
    if len(rows) != 6 or {r["policy"] for r in rows} != POLICIES:
        raise ValueError("Expected one timing window per live policy")
    if len({(r["dataset"], r["rho"], r["round"], r["arrivals"]) for r in rows}) != 1:
        raise ValueError("Mixed workloads in one series")
    prev = -1
    for r in rows:
        begin, end = int(r["start_ns"]), int(r["end_ns"])
        n, s, t, c, g = [int(r[x]) for x in ("arrivals", "served", "timely", "correct", "success")]
        if not (prev <= begin < end and n > 0 and 0 <= g <= t <= s <= n
                and g <= c <= s and g >= t + c - s):
            raise ValueError("Invalid time window or count")
        prev = end


def summarize(rows, samples=None, max_gap_ms=100):
    validate_windows(rows)
    if samples is not None:
        times, watts = samples
        check_trace(times, watts)
    result = []
    for r in rows:
        start, end = int(r["start_ns"]), int(r["end_ns"])
        n, served, timely, good = [int(r[k]) for k in ("arrivals","served","timely","success")]
        duration = (end - start) / 1e9
        a = dict(r)
        a.update(zip(TIMING, [duration, 100*good/n, 100*(n-served)/n, 100*(served-timely)/n]))
        if samples is not None:
            joules, inside, gap = integrate(times, watts, start, end, max_gap_ms)
            if inside < 2 or joules <= 0 or not math.isfinite(joules):
                raise ValueError("Insufficient sensor coverage or nonpositive energy")
            a.update(zip(ENERGY, [joules, joules/duration, joules*1000/n,
                                   joules*1000/good if good else "", inside, gap]))
        result.append(a)
    return result


def sample(sensor):
    a = clock()
    raw = int(sensor.read_text().strip())
    b = clock()
    if raw < 0:
        raise ValueError("Power reading fell below zero")
    return {"monotonic_ns": (a+b)//2, "power_W": raw/1e6, "read_ns": b-a}


def to_arrays(samples):
    return ([int(v["monotonic_ns"]) for v in samples],
            [float(v["power_W"]) for v in samples])


def metadata(args):
    files = ["meter_run", "models/cnn.bin", "models/policy.txt", "results/arrivals.txt",
             "data/" + args.dataset + ".bin"]
    hashes = {}
    for item in files:
        with open(item, "rb") as f:
            h = hashlib.sha256()
            for buf in iter(lambda: f.read(1024*1024), b""):
                h.update(buf)
            hashes[item] = h.hexdigest()
    return {"os": platform.system(), "kernel": platform.release(),
            "machine": platform.machine(), "clock": "CLOCK_MONOTONIC",
            "input_sha256": hashes, "settings": vars(args),
            "mode": "power_input" if args.power_input else "timing_only"}


def run(args):
    if args.power_input:
        sensor = Path(args.power_input)
        if not re.fullmatch(r"/sys/class/hwmon/hwmon[0-9]+/power[0-9]+_input", str(sensor)):
            raise ValueError("Choose the verified hwmon power input. For external watts use integrate.")
        if not args.rail:
            raise ValueError("State the sensor and measured rail with --rail")
        sample(sensor)
    if args.cpu is not None and args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Selected worker CPU is unavailable")
    info = metadata(args)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out/"metadata.json").write_text(json.dumps(info, default=str, indent=2)+"\n")
    combined = []
    for idx in range(args.rounds):
        stem = out/f"r{idx:02d}"
        cmd = ["./meter_run", args.dataset, str(args.load), str(args.blocks), str(idx), str(stem)]
        if args.cpu is not None:
            cmd = ["taskset","-c",str(args.cpu),*cmd]
        samples = None
        if args.power_input:
            readings = [sample(sensor)]
            with subprocess.Popen(cmd) as child:
                try:
                    while child.poll() is None:
                        readings.append(sample(sensor))
                        time.sleep(args.period_ms/1000)
                    readings.append(sample(sensor))
                except BaseException:
                    if child.poll() is None:
                        child.terminate()
                    raise
                finally:
                    write_rows(stem.with_suffix(".power.csv"), readings)
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, cmd)
            samples = to_arrays(readings)
        else:
            subprocess.run(cmd, check=True)
        rows = read_rows(stem.with_suffix(".csv"))
        details = read_rows(stem.with_suffix(".blocks.csv"))
        for row in rows:
            subset = [x for x in details if x["policy"] == row["policy"]]
            if (len(subset) != args.blocks or int(row["arrivals"]) != 250*args.blocks or
                    any(sum(int(b[k]) for b in subset) != int(row[k])
                        for k in ("served", "timely", "correct", "success", "steps"))):
                raise ValueError("Block totals disagree with the recorded window")
        combined.extend(summarize(rows, samples, args.max_gap_ms))
    write_rows(out/"summary.csv",combined)
    print("Saved",out/"summary.csv",info["mode"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    a = subs.add_parser("run")
    a.add_argument("output",type=Path)
    a.add_argument("--device",required=True,help="Board model or explicit host test label")
    a.add_argument("--dataset",choices=("gaussian","defocus","noisy"),default="gaussian")
    a.add_argument("--load",type=float,choices=(.5,.95),default=.5)
    a.add_argument("--blocks",type=int,choices=range(1,41),default=40,metavar="1..40")
    a.add_argument("--rounds",type=int,default=6)
    a.add_argument("--cpu",type=int)
    a.add_argument("--power-input",help="Verified instantaneous hwmon power input in microWatts")
    a.add_argument("--rail",help="Sensor, measurement boundary and rail")
    a.add_argument("--period-ms",type=float,default=5)
    a.add_argument("--max-gap-ms",type=float,default=100)
    a.add_argument("--notes",default="",help="Cooling, governor, meter calibration and run conditions")
    b = subs.add_parser("integrate")
    b.add_argument("windows",type=Path)
    b.add_argument("trace",type=Path)
    b.add_argument("output",type=Path)
    b.add_argument("--max-gap-ms",type=float,required=True)
    b.add_argument("--rail",required=True,help="External instrument and measurement boundary")
    args = parser.parse_args()
    if not math.isfinite(args.max_gap_ms) or args.max_gap_ms <= 0:
        parser.error("Use a finite, positive maximum sample gap")
    if args.action == "run":
        if args.rounds < 1 or not math.isfinite(args.period_ms) or args.period_ms <= 0:
            parser.error("Specify a positive round count and polling period")
        run(args)
    else:
        rows = summarize(read_rows(args.windows), to_arrays(read_rows(args.trace)), args.max_gap_ms)
        for row in rows:
            row.update(rail=args.rail, max_gap_ms=args.max_gap_ms)
        write_rows(args.output, rows)
        print("Saved",args.output)

if __name__=="__main__":
    main()
