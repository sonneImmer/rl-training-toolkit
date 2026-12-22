import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("sol_next", Path(__file__).resolve().parents[1] / "tools/sol_next.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.q = json.loads(mod.DEFAULT.read_text())
        self.items = {t["id"]: t for t in self.q["tasks"]}
        for t in self.items.values():
            t.update(status="TODO")

    def mark(self, key, status="PASS"):
        self.items[key].update(status=status, evidence="fixture", resume_when="dependency available")

    def run_to(self, target):
        for _ in self.items:
            key = mod.select(self.q)["next"]
            if key == target:
                return
            self.assertIsNotNone(key)
            self.mark(key)
        self.fail(target)

    def test_handoff(self):
        self.run_to("P0-02")
        self.mark("P0-02")
        self.assertEqual(mod.select(self.q)["next"], "P0-03")

    def test_no_npu_before_metrics(self):
        self.mark("P0-05", "BLOCKED")
        self.run_to("P1-INSIGHT")
        self.mark("P1-INSIGHT")
        self.assertEqual(mod.select(self.q)["state"], "RECHECK")
        self.assertFalse(any(t.get("npu") and t["status"] == "PASS" for t in self.items.values()))

    def test_browser_and_sandbox_do_not_stall_other_tracks(self):
        self.mark("P0-04", "BLOCKED")
        self.mark("CODE-SANDBOX", "BLOCKED")
        self.run_to("RISK-SMOKE")
        self.assertEqual(self.items["MATH-REPORT"]["status"], "PASS")
        self.assertEqual(self.items["CODE-SMOKE"]["status"], "TODO")

    def test_monitor_no_second_job(self):
        self.run_to("MATH-SMOKE")
        self.mark("MATH-SMOKE", "RUNNING")
        r = mod.select(self.q)
        self.assertEqual(r["next"], "CODE-PREP")
        self.assertFalse(any(self.items[k].get("npu") for k in r["ready"]))

    def test_local_data_gap(self):
        self.mark("MATH-PREP", "BLOCKED")
        self.run_to("CODE-SMOKE")
        self.assertEqual(self.items["MATH-SMOKE"]["status"], "TODO")

    def test_no_false_completion(self):
        self.items["MATH-SMOKE"]["status"] = "PASS"
        with self.assertRaises(ValueError):
            mod.select(self.q)

    def test_complete(self):
        for key in self.items:
            self.mark(key)
        self.assertEqual(mod.select(self.q)["state"], "COMPLETE")
