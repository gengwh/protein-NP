"""Maximize two-sided triangle-centroid contact area on each PC3 approach."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from read_pqr import read_pqr, coordinate_pca, read_msms_surface, contact_surface_area


def approach_offsets(radius, lambda3, step=0.1, margin=20.0):
    """Return negative and positive approach offsets in travel order."""
    travel = float(lambda3) + margin
    if radius <= 0 or step <= 0 or travel <= 0:
        raise ValueError("Radius, step, and approach travel must be positive")
    distances = step * np.arange(int(np.floor(travel / step)) + 1)
    if np.isclose(distances[-1], travel, rtol=0, atol=1e-12):
        distances[-1] = travel
    else:
        distances = np.append(distances, travel)
    negative = -(radius + travel) + distances
    negative[-1] = -radius
    return {"negative_pc3": negative, "positive_pc3": -negative}


def shell_area_curve(offsets, axial, transverse_squared, triangle_areas, radius, delta):
    """Accumulate shell areas using sphere/line intersection intervals.

    Outer-sphere membership is closed; inner-sphere membership is open.
    Their difference implements abs(distance - radius) <= delta.
    """
    grid = np.sort(offsets)
    difference = np.zeros(len(grid) + 1)
    for shell_radius, sign, closed in ((radius + delta, 1.0, True),
                                        (radius - delta, -1.0, False)):
        if shell_radius < 0:
            continue
        discriminant = shell_radius**2 - transverse_squared
        valid = discriminant >= 0 if closed else discriminant > 0
        half_width = np.sqrt(discriminant[valid])
        lower = axial[valid] - half_width
        upper = axial[valid] + half_width
        start = np.searchsorted(grid, lower, side="left" if closed else "right")
        stop = np.searchsorted(grid, upper, side="right" if closed else "left")
        weights = sign * triangle_areas[valid]
        np.add.at(difference, start, weights)
        np.add.at(difference, stop, -weights)
    areas = np.maximum(np.cumsum(difference)[:-1], 0.0)
    return areas if offsets[0] < offsets[-1] else areas[::-1]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_workbook(rows, path):
    """Export each side with a summary and one position-detail tab per delta."""
    radii = sorted({r["radius_angstrom"] for r in rows})
    lookup = {(r["radius_angstrom"], r["delta_angstrom"]): r for r in rows}
    sheets = [dict(name="Maximum areas", headers=["NP radius (A)", "NP diameter (nm)",
        "Max area, delta=0.5 (A^2)", "Max area, delta=1.0 (A^2)",
        "Max area, delta=1.5 (A^2)"], values=[
            [radius, radius / 5, *[lookup[radius, d]["max_contact_area_angstrom_squared"]
                                     for d in (0.5, 1.0, 1.5)]] for radius in radii])]
    for delta in (0.5, 1.0, 1.5):
        sheets.append(dict(name=f"delta_{delta:g}", headers=["NP radius (A)",
            "NP diameter (nm)", "Max contact area (A^2)", "PC3 offset (A)",
            "NP center x (A)", "NP center y (A)", "NP center z (A)"], values=[
                [radius, radius / 5, *[lookup[radius, delta][key] for key in
                 ("max_contact_area_angstrom_squared", "offset", "center_x", "center_y", "center_z")]]
                for radius in radii]))
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
    node = os.environ.get("NAIN_NODE", str(runtime / "node/bin/node"))
    subprocess.run([node, str(Path(__file__).with_name("export_max_contact.mjs")), str(path)],
                   input=json.dumps(sheets), text=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    default_pqr = script_dir / "1gfl.pqr"
    if not default_pqr.is_file():
        default_pqr = script_dir.parent / "model" / "1gfl.pqr"
    parser.add_argument("filename", type=Path, nargs="?",
                        default=default_pqr)
    parser.add_argument("--radii", type=float, nargs="+", default=[
        200, 275, 350, 425, 500, 575, 650, 725, 800, 1000, 1500, 2000, 2500, 3000])
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--surface-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.radii).all() or min(args.radii) <= 0:
        parser.error("Radii must be finite and positive")
    if not np.isfinite(args.step_size) or args.step_size <= 0:
        parser.error("Step size must be finite and positive")
    x, y, z, _, _ = read_pqr(args.filename)
    centroid, axes, eigenvalues = coordinate_pca(x, y, z)
    surface_dir = args.surface_dir or args.filename.resolve().parent.parent / "den10"
    vertices, faces = read_msms_surface(surface_dir / f"{args.filename.stem}.vert",
                                       surface_dir / f"{args.filename.stem}.face")
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                         triangles[:, 2] - triangles[:, 0]), axis=1)
    relative = centers - centroid
    axial = relative @ axes[:, 2]
    transverse_squared = np.sum((relative - axial[:, None] * axes[:, 2])**2, axis=1)
    output_dir = args.output_dir or script_dir / f"{args.filename.stem}_max_contact_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"negative_pc3": [], "positive_pc3": []}
    deltas = (0.5, 1.0, 1.5)
    for radius in np.unique(args.radii):
        for side, offsets in approach_offsets(radius, eigenvalues[2], args.step_size).items():
            curves = []
            for delta in deltas:
                curve = shell_area_curve(offsets, axial, transverse_squared, areas, radius, delta)
                # Treat floating-point accumulation differences as ties, keeping first in travel order.
                candidates = np.flatnonzero(np.isclose(curve, curve.max(), rtol=1e-12, atol=1e-8))
                index = int(candidates[0])
                offset = float(offsets[index])
                center = centroid + offset * axes[:, 2]
                direct = contact_surface_area(vertices, faces, center, radius, deltas=(delta,))[0]
                if not np.isclose(direct[1], curve[index], rtol=1e-10, atol=1e-7):
                    raise RuntimeError("Interval sweep disagrees with direct contact area")
                for sample in {0, len(offsets)//2, len(offsets)-1}:
                    reference = contact_surface_area(vertices, faces,
                        centroid + offsets[sample] * axes[:, 2], radius, deltas=(delta,))[0, 1]
                    if not np.isclose(reference, curve[sample], rtol=1e-10, atol=1e-7):
                        raise RuntimeError("Sampled curve disagrees with direct contact area")
                results[side].append(dict(side=side, radius_angstrom=float(radius),
                    diameter_nm=float(radius / 5), delta_angstrom=delta,
                    max_contact_area_angstrom_squared=float(direct[1]), offset=offset,
                    center_x=float(center[0]), center_y=float(center[1]), center_z=float(center[2]),
                    triangle_count=int(direct[2]), step_size=args.step_size))
                curves.append(curve)
            write_csv(output_dir / f"r{radius:g}_{side}_scan.csv", [dict(offset=float(o),
                area_delta_0_5=float(curves[0][i]), area_delta_1_0=float(curves[1][i]),
                area_delta_1_5=float(curves[2][i])) for i, o in enumerate(offsets)])
        print(f"Completed radius {radius:g}, both approaches", flush=True)
    import matplotlib.pyplot as plt
    fig, plot_axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (side, rows) in zip(plot_axes, results.items()):
        write_csv(output_dir / f"{side}_maxima.csv", rows)
        export_workbook(rows, output_dir.resolve() / f"{side}_maxima.xlsx")
        for delta, marker in zip(deltas, ("o", "s", "^")):
            selected = [r for r in rows if r["delta_angstrom"] == delta]
            ax.plot([r["radius_angstrom"] for r in selected],
                    [r["max_contact_area_angstrom_squared"] for r in selected],
                    marker=marker, linestyle="--", label=f"delta={delta:g}")
        ax.set_title(side.replace("_", " ") + " approach")
        ax.set_xlabel("NP radius (Angstrom)")
        ax.set_ylabel("Maximum contact area (square Angstrom)")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "maximum_contact_area_both_sides.png", dpi=200)
    plt.close(fig)
    print(f"Saved results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
