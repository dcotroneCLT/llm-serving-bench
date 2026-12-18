"""Rule-based per-window calibration grids (scripts/make_window_grids.py)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import calibrate_dow  # noqa: E402
import make_window_grids as mwg  # noqa: E402

DEFAULT = calibrate_dow.DEFAULT_RATE_GRIDS["triton"]      # 0.25 ... 12.0
EXT = REPO / "campaigns" / "extension"


class GridRule(unittest.TestCase):
    def test_w1_field_cases(self):
        # p09: July ceiling about 24 rps on a grid topping at 12 -> extend up.
        grid, rule = mwg.grid_for(DEFAULT, 23.87)
        self.assertEqual(rule, "extend_up")
        self.assertEqual(grid[-2:], [24.0, 36.0])
        self.assertEqual(grid[:-2], DEFAULT)
        # p16: July ceiling 0.2045 achieved at the lowest point 0.25 -> extend down
        # by half octaves, keeping every default point.
        grid, rule = mwg.grid_for(DEFAULT, 0.2045)
        self.assertEqual(rule, "extend_down")
        self.assertEqual(grid[:2], [0.125, 0.1768])
        self.assertEqual(grid[2:], DEFAULT)
        # p01: ceiling 8.5 leaves 12 as the bracketing point -> default.
        self.assertEqual(mwg.grid_for(DEFAULT, 8.53), (DEFAULT, "default"))
        # center point, ceiling 0.87 -> default.
        self.assertEqual(mwg.grid_for(DEFAULT, 0.87), (DEFAULT, "default"))

    def test_boundaries(self):
        self.assertEqual(mwg.grid_for(DEFAULT, 9.0)[1], "extend_up")       # 0.75 x 12
        self.assertEqual(mwg.grid_for(DEFAULT, 8.99)[1], "default")
        self.assertEqual(mwg.grid_for(DEFAULT, 0.25)[1], "extend_down")    # offered = lowest
        self.assertEqual(mwg.grid_for(DEFAULT, 0.26)[1], "default")
        self.assertEqual(mwg.grid_for(DEFAULT, None), (DEFAULT, "default"))

    def test_grids_stay_ascending_and_unique(self):
        for ceiling in (0.1, 0.2045, 0.5, 8.0, 12.0, 24.0):
            grid, _ = mwg.grid_for(DEFAULT, ceiling)
            self.assertEqual(grid, sorted(set(grid)))


class ReferenceCeiling(unittest.TestCase):
    def test_reads_offered_then_achieved_and_rejects_non_ok(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "a.json").write_text(json.dumps(
                {"status": "ok", "ceiling_rps": 0.2045, "ceiling_offered_rps": 0.25}))
            (tmp / "b.json").write_text(json.dumps({"status": "ok", "ceiling_rps": 23.87}))
            (tmp / "c.json").write_text(json.dumps({"status": "no_stable_point", "ceiling_rps": None}))
            (tmp / "d.json").write_text(json.dumps({"status": "engine_failure", "ceiling_rps": 3.0}))
            (tmp / "e.json").write_text("not json")
            self.assertEqual(mwg.reference_ceiling(tmp / "a.json"), 0.25)
            self.assertEqual(mwg.reference_ceiling(tmp / "b.json"), 23.87)
            for name in ("c.json", "d.json", "e.json", "absent.json"):
                self.assertIsNone(mwg.reference_ceiling(tmp / name))


class WindowDescriptors(unittest.TestCase):
    def _references(self, tmp: Path, cells: list[str], ceilings: dict) -> None:
        for cid in cells:
            if cid in ceilings:
                (tmp / f"{cid}.json").write_text(json.dumps(
                    {"status": "ok", "ceiling_rps": ceilings[cid]}))

    def test_w2_output_is_accepted_by_calibrate_dow(self):
        doc = yaml.safe_load((EXT / "dow_rerun_w2.yaml").read_text())
        cells = [c["id"] for c in doc["cells"]]
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            ref = tmp / "ref"
            ref.mkdir()
            self._references(ref, cells, {"dow_vllm_p16": 0.2045, "dow_vllm_p10": 11.8,
                                          "dow_triton_cp2": 0.87})
            out = tmp / "grids.yaml"
            rc = mwg.main(["--campaign-yaml", str(EXT / "dow_rerun_w2.yaml"),
                           "--reference-dir", str(ref), "--out", str(out)])
            self.assertEqual(rc, 0)
            loaded = calibrate_dow._load_grid_map(out)
            self.assertEqual(set(loaded), {"dow_vllm_p16", "dow_vllm_p10"})
            self.assertEqual(loaded["dow_vllm_p10"][-1], 36.0)
            self.assertEqual(loaded["dow_vllm_p16"][0], 0.125)

    def test_every_window_cell_is_reported_and_bridge_uses_dynamo_grid(self):
        with tempfile.TemporaryDirectory() as t:
            ref = Path(t)
            (ref / "dow_dynamo_disagg_cp4.json").write_text(json.dumps(
                {"status": "ok", "ceiling_rps": 7.5}))
            grids, report = mwg.build(EXT / "dow_rerun_w3.yaml", ref)
            doc = yaml.safe_load((EXT / "dow_rerun_w3.yaml").read_text())
            self.assertEqual([r["cell"] for r in report], [c["id"] for c in doc["cells"]])
            # Dynamo's default grid tops at 8 rps: 7.5 >= 0.75 x 8 -> extend up.
            self.assertEqual(grids["dow_dynamo_disagg_cp4"][-2:], [16.0, 24.0])

    def test_missing_reference_dir_is_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            rc = mwg.main(["--campaign-yaml", str(EXT / "dow_rerun_w2.yaml"),
                           "--reference-dir", str(Path(t) / "nope"),
                           "--out", str(Path(t) / "g.yaml")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
