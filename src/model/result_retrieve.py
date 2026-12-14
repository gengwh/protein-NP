"""Retrieve negative-PC3 t=2.8 A contact areas from CSV and export Excel.

No PQR, mesh, or geometry calculation is needed. Excel export uses the
existing export_nain_workbook.mjs helper and the bundled Codex Node runtime.
NAIN_NODE and NAIN_NODE_MODULES can override the runtime locations.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess


def retrieve_results(csv_path):
    """Return sorted radius, diameter, and three contact areas at t=2.8 A."""
    deltas = (0.5, 1.0, 1.5)
    by_radius = {}
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["side"] != "negative_pc3" or row["touch_reference"] != "center":
                continue
            if not math.isclose(float(row["penetration_angstrom"]), 2.8,
                                rel_tol=0, abs_tol=1e-9):
                continue
            radius = float(row["radius_angstrom"])
            delta = float(row["delta_angstrom"])
            area = float(row["contact_area_angstrom_squared"])
            if delta not in deltas:
                continue
            if not math.isfinite(radius) or radius <= 0 or not math.isfinite(area) or area < 0:
                raise ValueError("Radius must be positive and area nonnegative; both must be finite")
            group = by_radius.setdefault(radius, {})
            if delta in group:
                raise ValueError(f"Duplicate result for radius={radius}, delta={delta}")
            group[delta] = area
    if not by_radius:
        raise ValueError("No negative-PC3 atom-center results found at t=2.8 A")
    values = []
    for radius, areas in sorted(by_radius.items()):
        missing = set(deltas) - areas.keys()
        if missing:
            raise ValueError(f"Missing deltas {sorted(missing)} at radius={radius}")
        values.append([radius, radius / 5, *[areas[d] for d in deltas]])
    return values


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=base /
        "1gfl_penetration_center_negative_pc3_refined_results/negative_pc3_penetration_areas.csv")
    parser.add_argument("--output", type=Path, default=base / "result_t28.xlsx")
    args = parser.parse_args()
    values = retrieve_results(args.csv)
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
    node = os.environ.get("NAIN_NODE", str(runtime / "node/bin/node"))
    helper = base / "export_nain_workbook.mjs"
    if not Path(node).is_file() or not helper.is_file():
        raise FileNotFoundError("Excel export requires the Node runtime and export_nain_workbook.mjs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([node, str(helper), str(args.output.resolve())],
                   input=json.dumps([dict(name="t_2.8_A", values=values)]),
                   text=True, check=True)
    print(f"Retrieved {len(values)} radii at t=2.8 A from {args.csv}")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
