"""Tests use mathematical fixtures only. No device measurements are embedded here."""
import math
import tempfile
import unittest
from pathlib import Path
import meter


def windows():
    return [dict(policy=p, start_ns=i*10**9, end_ns=(i+1)*10**9, dataset="gaussian",
                 rho=.5, round=0, arrivals=250, served=200, timely=180, correct=110,
                 success=100) for i,p in enumerate(sorted(meter.POLICIES))]


class TestMeasurement(unittest.TestCase):
    def test_constant_watts(self):
        traces = ([i*10**7 for i in range(601)],[2.]*601)
        row = meter.summarize(windows(), traces, 20)[0]
        for k,v in {"energy_J":2,"mean_W":2,"mJ_per_arrival":8,"mJ_per_success":20,
                    "drop_pct":20,"late_pct":8,"on_time_correct_pct":40}.items():
            self.assertAlmostEqual(row[k],v)

    def test_irregular_ramp_clipped_at_both_edges(self):
        # P(t) = 2 + t in W. The integral from t=0.2 to t=1.7 is 4.425 J.
        t=[0,100000000,600000000,800000000,1100000000,2000000000]
        e,n,_=meter.integrate(t,[2+x/1e9 for x in t],200000000,1700000000,1000)
        self.assertEqual(n,3)
        self.assertAlmostEqual(e,4.425)

    def test_input_units(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"power1_input"
            f.write_text("1250000\n")
            self.assertAlmostEqual(meter.sample(f)["power_W"],1.25)

    def test_without_sensor_omits_energy(self):
        self.assertTrue(all("energy_J" not in r for r in meter.summarize(windows())))

    def test_zero_useful_results(self):
        rows=windows()
        rows[0].update(success=0,correct=0)
        a=meter.summarize(rows,([i*10**7 for i in range(601)],[2.]*601),20)
        self.assertEqual(a[0]["mJ_per_success"],"")

    def test_invalid_readings(self):
        for t,w in [([1,1],[1,1]),([2,1],[1,1]),([0,1],[-1,1]),([0,1],[math.nan,1]),
                    ([0,1],[math.inf,1]),([0,1],[1])]:
            with self.assertRaises(ValueError):
                meter.check_trace(t,w)

    def test_extrapolation_and_gaps_rejected(self):
        for s,e,g in [(-1,8,1),(0,11,1),(2,2,1),(0,10,1e-7)]:
            with self.assertRaises(ValueError):
                meter.integrate([0,5,10],[1,2,3],s,e,g)

    def test_incomplete_windows(self):
        with self.assertRaises(ValueError):
            meter.summarize(windows()[:5])
        rows=windows()
        rows[1]["start_ns"]-=1
        with self.assertRaises(ValueError):
            meter.summarize(rows)

    def test_insufficient_coverage(self):
        with self.assertRaises(ValueError):
            meter.summarize(windows(),([0,6000000000],[1,1]),10000)

if __name__=="__main__":
    unittest.main()
