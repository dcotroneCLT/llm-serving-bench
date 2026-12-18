#!/usr/bin/env python3
"""Build the --rate-grids file for a rerun window from reference calibrations.

W1 lesson (2026-11-23/25): the default sweep grids fit most cells, but two kinds
of cell needed a second or third sweep, which cost the window about 1.5 days:

  * light shapes whose ceiling sits at or above the top of the default grid
    (p09 of both systems: stable up to 12 rps, ceiling about 24) ended
    did_not_saturate;
  * heavy shapes whose knee sits at the bottom of the default grid (Triton p16:
    0.25 rps passed one sweep in three) ended no_stable_point, and a downward
    extension by a full octave halved the rate.

This script applies two rules, decided before the sweep, to every cell of a
window, using an EARLIER calibration of the same cell as the reference (the
July 2026 files in state/calibration/, or a previous window's directory):

  extend up    reference offered ceiling >= UP_FRACTION x top of the default
               grid  ->  append 2x and 3x the top (same extension that
               calibrate_dow.suggest_next_grid proposes after the fact);
  extend down  reference offered ceiling <= lowest point of the default grid
               ->  prepend half-octave points below it (lowest/2, lowest/sqrt2).

The reference only decides WHERE the grid looks. The acceptance criteria, the
selector and the step sizing are untouched, and the ceiling is always measured
fresh. A cell without a usable reference keeps the default grid.

Usage:
  python3 scripts/make_window_grids.py --campaign-yaml campaigns/extension/dow_rerun_w2.yaml \\
      --reference-dir campaigns/extension/state/calibration --out ~/wosar/ops/calib_w2_grids.yaml
Then:
  python3 scripts/calibrate_dow.py --campaign-yaml <same yaml> --rate-grids <out> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_dow  # noqa: E402

UP_FRACTION = 0.75        # reference ceiling this close to the grid top -> extend up
UP_MULTIPLIERS = (2.0, 3.0)
DOWN_DIVISORS = (2.0, math.sqrt(2.0))   # half-octave steps below the lowest point


def reference_ceiling(path: Path) -> Optional[float]:
    """Offered rate of the reference ceiling, or None when there is no usable one.

    Prefers ceiling_offered_rps (a grid point). Falls back to ceiling_rps, the
    achieved rate at that point, which is at most the offered rate."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if doc.get("status") not in ("ok", "did_not_saturate"):
        return None
    for key in ("ceiling_offered_rps", "ceiling_rps"):
        try:
            value = float(doc.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    return None


def grid_for(default: list[float], ceiling: Optional[float]) -> tuple[list[float], str]:
    """(grid, rule) for one cell; rule is 'default', 'extend_up' or 'extend_down'."""
    grid = sorted(float(x) for x in default)
    if ceiling is None or not grid:
        return grid, "default"
    low, top = grid[0], grid[-1]
    if ceiling >= UP_FRACTION * top:
        return grid + [round(top * m, 4) for m in UP_MULTIPLIERS], "extend_up"
    # ceiling_rps (achieved) can sit a little under the offered grid point.
    if ceiling <= low * 1.001:
        return [round(low / d, 4) for d in DOWN_DIVISORS] + grid, "extend_down"
    return grid, "default"


def build(campaign_yaml: Path, reference_dir: Path) -> tuple[dict, list[dict]]:
    doc = yaml.safe_load(campaign_yaml.read_text()) or {}
    grids, report = {}, []
    for cell in doc.get("cells") or []:
        cid = cell["id"]
        if not cell.get("calibration_file"):
            continue  # not a calibration target (e.g. a soak cell)
        system = calibrate_dow.system_of(cid)
        default = calibrate_dow.DEFAULT_RATE_GRIDS[system]
        ceiling = reference_ceiling(reference_dir / f"{cid}.json")
        grid, rule = grid_for(default, ceiling)
        report.append({"cell": cid, "system": system, "reference_ceiling": ceiling,
                       "rule": rule, "grid": grid})
        if rule != "default":
            grids[cid] = grid
    return grids, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--campaign-yaml", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True,
                   help="Directory of earlier <cell_id>.json calibrations of the same cells.")
    p.add_argument("--out", type=Path, required=True, help="rate-grids yaml to write.")
    args = p.parse_args(argv)

    if not args.reference_dir.is_dir():
        print(f"ERROR: reference dir not found: {args.reference_dir}", file=sys.stderr)
        return 2
    grids, report = build(args.campaign_yaml, args.reference_dir)
    if not report:
        print(f"ERROR: no calibration targets in {args.campaign_yaml}", file=sys.stderr)
        return 2

    print(f"{'cell':28s} {'reference':>10s}  {'rule':12s} grid")
    for r in report:
        ref = "-" if r["reference_ceiling"] is None else f"{r['reference_ceiling']:.3f}"
        print(f"{r['cell']:28s} {ref:>10s}  {r['rule']:12s} {r['grid']}")
    missing = [r["cell"] for r in report if r["reference_ceiling"] is None]
    if missing:
        print(f"NOTE: no usable reference for {len(missing)} cell(s), default grid kept: "
              f"{', '.join(missing)}")

    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Generated by scripts/make_window_grids.py from {args.campaign_yaml.name}\n"
              f"# reference: {args.reference_dir}\n"
              f"# cells not listed use the built-in default grid.\n")
    out.write_text(header + (yaml.safe_dump(grids, default_flow_style=None, sort_keys=True)
                             if grids else "{}\n"))
    print(f"wrote {out}: {len(grids)} of {len(report)} cells with a non-default grid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
