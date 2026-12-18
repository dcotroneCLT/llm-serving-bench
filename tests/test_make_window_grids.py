"""Rule-based per-window calibration grids (scripts/make_window_grids.py)."""

import contextlib
import io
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
DYNAMO = calibrate_dow.DEFAULT_RATE_GRIDS["dynamo_disagg"]  # 0.25 ... 8.0
EXT = REPO / "campaigns" / "extension"
OK, LOWER, NOSTABLE, NONE = mwg.REF_OK, mwg.REF_LOWER_BOUND, mwg.REF_NO_STABLE, mwg.REF_NONE


def quiet_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mwg.main(argv)
    return rc, out.getvalue(), err.getvalue()


def write_ref(directory: Path, cell: str, **fields) -> None:
    (directory / f"{cell}.json").write_text(json.dumps(fields))


class GridRule(unittest.TestCase):
    def test_w1_field_cases(self):
        # p09: July ceiling 24 rps (offered) on a grid topping at 12 -> extend up.
        grid, rule = mwg.grid_for(DEFAULT, OK, 24.0)
        self.assertEqual(rule, "extend_up")
        self.assertEqual(grid, DEFAULT + [24.0, 36.0])
        # p16: July ceiling at the lowest point 0.25 -> extend down by half
        # octaves, keeping every default point.
        grid, rule = mwg.grid_for(DEFAULT, OK, 0.25)
        self.assertEqual(rule, "extend_down")
        self.assertEqual(grid, [0.125, 0.1768] + DEFAULT)
        # p01: ceiling at 8 leaves 12 as the bracketing point -> default.
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 8.0), (DEFAULT, "default"))
        # center point, ceiling at 1.0 -> default.
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 1.0), (DEFAULT, "default"))

    def test_reference_that_did_not_saturate_extends_up(self):
        # W1 first pass: p09 stable up to 12 rps, status did_not_saturate.
        grid, rule = mwg.grid_for(DEFAULT, LOWER, 12.0)
        self.assertEqual((grid, rule), (DEFAULT + [24.0, 36.0], "extend_up"))
        # A lower bound extends up even when it sits below the 75% line.
        self.assertEqual(mwg.grid_for(DEFAULT, LOWER, 4.0)[1], "extend_up")

    def test_reference_without_stable_point_extends_down(self):
        # W1 first pass: Triton p16, no rate passed on the default grid.
        grid, rule = mwg.grid_for(DEFAULT, NOSTABLE, None)
        self.assertEqual((grid, rule), ([0.125, 0.1768] + DEFAULT, "extend_down"))

    def test_extension_reaches_above_a_high_reference(self):
        # The top must leave a point above the reference to bracket the knee.
        for kind, ceiling, system_grid in ((OK, 36.0, DEFAULT), (OK, 40.0, DEFAULT),
                                           (LOWER, 36.0, DEFAULT), (OK, 24.0, DYNAMO),
                                           (OK, 300.0, DEFAULT)):
            grid, rule = mwg.grid_for(system_grid, kind, ceiling)
            self.assertEqual(rule, "extend_up")
            self.assertGreaterEqual(grid[-1], mwg.HEADROOM * ceiling, (kind, ceiling))
            self.assertGreater(sum(1 for x in grid if x > ceiling), 0)
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 36.0)[0], DEFAULT + [24.0, 36.0, 72.0, 108.0])
        self.assertEqual(mwg.grid_for(DYNAMO, OK, 7.5)[0], DYNAMO + [16.0, 24.0])

    def test_boundaries_are_pinned(self):
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 9.0)[1], "extend_up")       # 0.75 x 12
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 8.99)[1], "default")
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 0.2502)[1], "extend_down")  # float slack only
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 0.2504)[1], "default")
        self.assertEqual(mwg.grid_for(DEFAULT, OK, 0.2045)[1], "extend_down")  # achieved fallback
        self.assertEqual(mwg.grid_for(DEFAULT, NONE, None), (DEFAULT, "default"))
        self.assertEqual(mwg.grid_for(DEFAULT, NONE, 24.0), (DEFAULT, "default"))

    def test_every_grid_is_an_ascending_superset_of_the_default(self):
        cases = [(OK, c) for c in (0.1, 0.2045, 0.25, 0.5, 8.0, 9.0, 12.0, 24.0, 40.0)]
        cases += [(LOWER, 12.0), (LOWER, 36.0), (NOSTABLE, None), (NONE, None)]
        for system_grid in (DEFAULT, DYNAMO):
            for kind, ceiling in cases:
                grid, _ = mwg.grid_for(system_grid, kind, ceiling)
                self.assertEqual(grid, sorted(set(grid)), (kind, ceiling))
                self.assertTrue(set(system_grid) <= set(grid), (kind, ceiling))


class ReadReference(unittest.TestCase):
    def test_kinds_and_field_precedence(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            write_ref(tmp, "offered_wins", status="ok", ceiling_rps=0.2045, ceiling_offered_rps=0.25)
            write_ref(tmp, "achieved_only", status="ok", ceiling_rps=23.87)
            write_ref(tmp, "lower_bound", status="did_not_saturate", ceiling_rps=11.82,
                      ceiling_offered_rps=12.0)
            write_ref(tmp, "no_stable", status="no_stable_point", ceiling_rps=None)
            # Non-ok verdicts are rejected even when a ceiling value is present.
            write_ref(tmp, "engine_failure", status="engine_failure", ceiling_rps=3.0)
            write_ref(tmp, "unknown_status", status="weird", ceiling_rps=3.0)
            write_ref(tmp, "ok_without_ceiling", status="ok", ceiling_rps=None)
            (tmp / "not_json.json").write_text("not json")
            (tmp / "a_list.json").write_text("[]")
            read = lambda name: mwg.read_reference(tmp / f"{name}.json")  # noqa: E731
            self.assertEqual(read("offered_wins"), (OK, 0.25))
            self.assertEqual(read("achieved_only"), (OK, 23.87))
            self.assertEqual(read("lower_bound"), (LOWER, 12.0))
            self.assertEqual(read("no_stable"), (NOSTABLE, None))
            for name in ("engine_failure", "unknown_status", "ok_without_ceiling",
                         "not_json", "a_list", "absent"):
                self.assertEqual(read(name), (NONE, None), name)


class WindowDescriptors(unittest.TestCase):
    def test_w2_grids_match_the_descriptor_and_load_in_calibrate_dow(self):
        cells = [c["id"] for c in yaml.safe_load((EXT / "dow_rerun_w2.yaml").read_text())["cells"]]
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            ref = tmp / "ref"
            ref.mkdir()
            # Offered 12 with achieved 8.5: only the offered field triggers the rule.
            write_ref(ref, "dow_vllm_p10", status="ok", ceiling_rps=8.5, ceiling_offered_rps=12.0)
            write_ref(ref, "dow_vllm_p16", status="ok", ceiling_rps=0.2045, ceiling_offered_rps=0.25)
            write_ref(ref, "dow_triton_p07", status="no_stable_point", ceiling_rps=None)
            write_ref(ref, "dow_triton_p10", status="did_not_saturate", ceiling_rps=11.8,
                      ceiling_offered_rps=12.0)
            write_ref(ref, "dow_triton_cp2", status="ok", ceiling_rps=0.87, ceiling_offered_rps=1.0)
            write_ref(ref, "dow_vllm_cp2", status="engine_failure", ceiling_rps=0.5)
            out = tmp / "grids.yaml"
            rc, stdout, _ = quiet_main(["--campaign-yaml", str(EXT / "dow_rerun_w2.yaml"),
                                        "--reference-dir", str(ref), "--out", str(out)])
            self.assertEqual(rc, 0)
            loaded = calibrate_dow._load_grid_map(out)
            self.assertEqual(set(loaded), {"dow_vllm_p10", "dow_vllm_p16", "dow_triton_p07",
                                           "dow_triton_p10"})
            self.assertTrue(set(loaded) <= set(cells))      # keys calibrate_dow looks up
            self.assertEqual(loaded["dow_vllm_p10"], DEFAULT + [24.0, 36.0])
            self.assertEqual(loaded["dow_triton_p10"], DEFAULT + [24.0, 36.0])
            self.assertEqual(loaded["dow_vllm_p16"], [0.125, 0.1768] + DEFAULT)
            self.assertEqual(loaded["dow_triton_p07"], [0.125, 0.1768] + DEFAULT)
            for cid in cells:                                 # every cell is reported
                self.assertIn(cid, stdout)
            self.assertIn("no usable reference for 9 cell(s)", stdout)
            self.assertIn("dow_vllm_cp2", stdout.split("no usable reference")[1])

    def test_every_window_cell_is_reported_and_bridge_uses_dynamo_grid(self):
        with tempfile.TemporaryDirectory() as t:
            ref = Path(t)
            write_ref(ref, "dow_dynamo_disagg_cp4", status="ok", ceiling_rps=7.5)
            grids, report = mwg.build(EXT / "dow_rerun_w3.yaml", ref)
            doc = yaml.safe_load((EXT / "dow_rerun_w3.yaml").read_text())
            self.assertEqual([r["cell"] for r in report], [c["id"] for c in doc["cells"]])
            # Dynamo's default grid tops at 8 rps: 7.5 >= 0.75 x 8 -> extend up.
            self.assertEqual(grids, {"dow_dynamo_disagg_cp4": DYNAMO + [16.0, 24.0]})

    def test_only_calibrated_cells_are_targets(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            desc = tmp / "mixed.yaml"
            desc.write_text(yaml.safe_dump({"campaign_id": "x", "cells": [
                "cells/plain_string.yaml",
                {"id": "soak_triton", "yaml": "cells/soak.yaml"},
                {"id": "dow_triton_p01", "yaml": "cells/a.yaml", "calibration_file": "c/a.json"},
            ]}))
            self.assertEqual(mwg.calibration_targets(desc), ["dow_triton_p01"])
            _, report = mwg.build(desc, tmp)
            self.assertEqual([r["cell"] for r in report], ["dow_triton_p01"])
            # A calibrated entry without an id is an explicit error, not a traceback.
            desc.write_text(yaml.safe_dump({"cells": [{"yaml": "a.yaml", "calibration_file": "c.json"}]}))
            rc, _, err = quiet_main(["--campaign-yaml", str(desc), "--reference-dir", str(tmp),
                                     "--out", str(tmp / "g.yaml")])
            self.assertEqual(rc, 2)
            self.assertIn("no 'id'", err)

    def test_soak_descriptor_has_no_targets(self):
        with tempfile.TemporaryDirectory() as t:
            rc, _, err = quiet_main(["--campaign-yaml", str(EXT / "dow_rerun_w1_soak.yaml"),
                                     "--reference-dir", t, "--out", str(Path(t) / "g.yaml")])
            self.assertEqual(rc, 2)
            self.assertIn("no calibration targets", err)
            self.assertFalse((Path(t) / "g.yaml").exists())

    def test_unknown_system_uses_the_calibrate_dow_fallback_grid(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            desc = tmp / "other.yaml"
            desc.write_text(yaml.safe_dump({"cells": [
                {"id": "longtest_dynamo_disagg", "yaml": "a.yaml", "calibration_file": "c.json"}]}))
            _, report = mwg.build(desc, tmp)
            self.assertEqual(report[0]["grid"], sorted(calibrate_dow._FALLBACK_GRID))

    def test_missing_inputs_are_errors(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            rc, _, err = quiet_main(["--campaign-yaml", str(EXT / "dow_rerun_w2.yaml"),
                                     "--reference-dir", str(tmp / "nope"), "--out", str(tmp / "g.yaml")])
            self.assertEqual((rc, "reference dir not found" in err), (2, True))
            rc, _, err = quiet_main(["--campaign-yaml", str(tmp / "nope.yaml"),
                                     "--reference-dir", str(tmp), "--out", str(tmp / "g.yaml")])
            self.assertEqual((rc, "campaign yaml not found" in err), (2, True))


if __name__ == "__main__":
    unittest.main()
