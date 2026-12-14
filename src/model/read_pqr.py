"""Read PQR coordinates, charges, and radii without losing decimal digits."""

from decimal import Decimal, InvalidOperation
from pathlib import Path
import argparse
import csv

import numpy as np


def read_pqr(filename):
    """Return x, y, z, q, r as lists of exact Decimal values.

    Read whitespace-separated ATOM and HETATM records. The last five
    fields are coordinates, charge, and radius (columns 6–10 for files
    without a chain identifier, or 7–11 with a chain identifier).
    Blank lines and other record types are ignored.
    """
    x, y, z, q, r = [], [], [], [], []
    with Path(filename).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            fields = line.split()
            if not fields or fields[0] not in {"ATOM", "HETATM"}:
                continue
            if len(fields) not in {10, 11}:
                raise ValueError(
                    f"{filename}:{line_number}: expected 10 or 11 fields, "
                    f"found {len(fields)}"
                )
            try:
                values = [Decimal(field) for field in fields[-5:]]
            except InvalidOperation as exc:
                raise ValueError(
                    f"{filename}:{line_number}: invalid coordinate, charge, or radius"
                ) from exc
            if not all(value.is_finite() for value in values):
                raise ValueError(f"{filename}:{line_number}: non-finite numeric value")
            for column, value in zip((x, y, z, q, r), values):
                column.append(value)
    if not x:
        raise ValueError(f"{filename}: no ATOM or HETATM records found")
    return x, y, z, q, r



def coordinate_pca(x, y, z):
    """Return centroid, principal_axes, eigenvalues for unweighted 3-D PCA.

    Center coordinates without scaling individual coordinate dimensions.
    Use sample covariance C = centered.T @ centered / (N - 1).
    principal_axes[:, i] is the unit eigenvector associated with
    eigenvalues[i], ordered from largest to smallest eigenvalue.
    Numeric calculations use float64; input lists are not modified.
    """
    if not (len(x) == len(y) == len(z)):
        raise ValueError("x, y, and z must have equal lengths")
    if len(x) < 2:
        raise ValueError("PCA requires at least two points")
    coordinates = np.column_stack((x, y, z)).astype(np.float64)
    if coordinates.shape != (len(x), 3):
        raise ValueError("x, y, and z must be one-dimensional collections")
    if not np.isfinite(coordinates).all():
        raise ValueError("Coordinates must contain finite numeric values")
    centroid = coordinates.mean(axis=0)
    centered = coordinates - centroid
    covariance = centered.T @ centered / (len(x) - 1)
    eigenvalues, principal_axes = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    principal_axes = principal_axes[:, order]
    # Choose consistent signs; either sign describes the same geometric axis.
    for i in range(3):
        largest_component = np.argmax(np.abs(principal_axes[:, i]))
        if principal_axes[largest_component, i] < 0:
            principal_axes[:, i] *= -1
    return centroid, principal_axes, eigenvalues



def plot_coordinate_pca(x, y, z, centroid, principal_axes, eigenvalues,
                        arrow_scale=1.0):
    """Plot points and PCA arrows; return the Matplotlib figure and axes.

    Each double-sided arrow has total length 2 * arrow_scale * sqrt(lambda).
    Equal coordinate ranges and a cubic display box preserve 3-D scale.
    Screen projections can still foreshorten axes depending on view angle.
    """
    import matplotlib.pyplot as plt

    if not np.isfinite(arrow_scale) or arrow_scale <= 0:
        raise ValueError("arrow_scale must be positive and finite")
    coordinates = np.column_stack((x, y, z)).astype(np.float64)
    lengths = arrow_scale * np.sqrt(np.maximum(eigenvalues, 0.0))
    vectors = principal_axes * lengths[np.newaxis, :]
    endpoints = np.vstack((centroid + vectors.T, centroid - vectors.T))
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*coordinates.T, s=3, color="slategray", alpha=0.25,
               depthshade=False, label=f"Points (N={len(coordinates)})")
    colors = ("crimson", "royalblue", "forestgreen")
    for i, color in enumerate(colors):
        for sign in (1, -1):
            vector = sign * vectors[:, i]
            ax.quiver(*centroid, *vector, color=color, linewidth=2.5,
                      arrow_length_ratio=0.15, normalize=False,
                      label=(f"PC{i + 1}: eigenvalue={eigenvalues[i]:.6g}"
                             if sign == 1 else None))
    ax.scatter(*centroid, s=35, color="black", depthshade=False,
               label="Centroid")
    bounds = np.vstack((coordinates, endpoints))
    lower, upper = bounds.min(axis=0), bounds.max(axis=0)
    middle = (lower + upper) / 2
    half_range = max(float(np.max(upper - lower)) / 2, 1.0) * 1.08
    ax.set_xlim(middle[0] - half_range, middle[0] + half_range)
    ax.set_ylim(middle[1] - half_range, middle[1] + half_range)
    ax.set_zlim(middle[2] - half_range, middle[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("3-D coordinates and principal axes\n"
                 r"Arrow half-length = scale $\times\sqrt{\lambda}$; equal x/y/z scale")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig, ax



def scan_sphere_pc3(x, y, z, centroid, principal_axes, eigenvalues,
                    r_NP=100.0, step_size=0.1, margin=20.0):
    """Return signed offset and point-count vectors for a sphere along PC3.

    Center(offset) = centroid + offset * principal_axes[:, 2].
    Scan from -(r_NP + lambda3 + margin) to +(r_NP + lambda3 + margin).
    Include both endpoints; the last interval may be smaller than step_size.
    Count point centers with squared distance <= r_NP**2, including boundary.
    Atom radii and charges are not used in this point-membership calculation.
    """
    if not np.isfinite([r_NP, step_size, margin]).all():
        raise ValueError("Sphere scan parameters must be finite")
    if r_NP <= 0 or step_size <= 0 or margin < 0:
        raise ValueError("Radius and step must be positive; margin must be nonnegative")
    distance = r_NP + float(eigenvalues[2]) + margin
    n_steps = int(np.floor(2 * distance / step_size))
    offset = -distance + step_size * np.arange(n_steps + 1)
    if np.isclose(offset[-1], distance, rtol=0, atol=1e-12):
        offset[-1] = distance
    else:
        offset = np.append(offset, distance)
    coordinates = np.column_stack((x, y, z)).astype(np.float64)
    centered = coordinates - centroid
    pc3 = principal_axes[:, 2]
    axial = centered @ pc3
    transverse = centered - axial[:, np.newaxis] * pc3
    transverse_squared = np.sum(transverse * transverse, axis=1)
    points_inside = np.empty(len(offset), dtype=np.int64)
    # Evaluate in batches to limit memory for large PQR files.
    for start in range(0, len(offset), 128):
        stop = min(start + 128, len(offset))
        distance_squared = ((axial[np.newaxis, :] - offset[start:stop, None])**2
                            + transverse_squared[np.newaxis, :])
        points_inside[start:stop] = np.count_nonzero(
            distance_squared <= r_NP**2, axis=1)
    return offset, points_inside


def plot_sphere_scan(offset, points_inside, r_NP=100.0):
    """Plot the number of point centers inside the sphere versus signed offset."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(offset, points_inside, s=4, color="royalblue")
    ax.set_xlabel("Signed offset from centroid along PC3")
    ax.set_ylabel("Number of points inside sphere")
    ax.set_title(f"Sphere scan along PC3 (radius = {r_NP:g})")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plt.close(fig) # not display the figure.
    return fig, ax


def estimate_up_to_down_inflections(offset, points_inside, smoothing_width=3.0,
                         min_slope_fraction=0.25):
    """Return smoothed counts, derivatives, and concave-up to concave-down offsets.

    Gaussian smoothing_width is its standard deviation in offset units.
    Resample onto the regular grid to handle the shorter final scan interval.
    Detect positive-to-negative changes of the second derivative by linear interpolation.
    Filter near-flat regions using min_slope_fraction of the maximum slope.
    Results describe the smoothed curve, not exact inflections of integer counts.
    """
    offset = np.asarray(offset, dtype=float)
    counts = np.asarray(points_inside, dtype=float)
    if offset.ndim != 1 or counts.shape != offset.shape or len(offset) < 3:
        raise ValueError("Provide matching one-dimensional vectors of at least three samples")
    if not np.isfinite(offset).all() or not np.isfinite(counts).all():
        raise ValueError("Samples must be finite")
    if np.any(np.diff(offset) <= 0) or smoothing_width <= 0:
        raise ValueError("Offsets must increase and smoothing width must be positive")
    if not 0 <= min_slope_fraction <= 1:
        raise ValueError("min_slope_fraction must be between zero and one")
    h = np.median(np.diff(offset))
    grid = offset[0] + h * np.arange(int(np.floor((offset[-1]-offset[0])/h)) + 1)
    y = np.interp(grid, offset, counts)
    radius = int(np.ceil(4 * smoothing_width / h))
    t = h * np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (t / smoothing_width)**2)
    kernel /= kernel.sum()
    smoothed = np.convolve(np.pad(y, radius, mode="edge"), kernel, mode="valid")
    first = np.gradient(smoothed, h)
    second = np.gradient(first, h)
    crossings = np.flatnonzero((second[:-1] > 0) & (second[1:] < 0))
    roots = []
    threshold = min_slope_fraction * np.max(np.abs(first))
    for i in crossings:
        if abs(first[i]) <= threshold:
            continue
        weight = -second[i] / (second[i+1] - second[i])
        roots.append(grid[i] + weight * h)
    return grid, smoothed, first, second, np.array(roots)


def sphere_center_at_inflection(offset, points_inside, centroid, principal_axes,
                                smoothing_width=3.0):
    """Return the selected up-to-down inflection offset and NP sphere center.

    If multiple transitions survive smoothing, select the one with the
    largest absolute slope. Raise ValueError if no transition is found.
    """
    grid, smooth, first, second, roots = estimate_up_to_down_inflections(
        offset, points_inside, smoothing_width=smoothing_width)
    if len(roots) == 0:
        raise ValueError("No significant concave-up to concave-down inflection found")
    slopes = np.abs(np.interp(roots, grid, first))
    inflection_offset = float(roots[np.argmax(slopes)])
    np_center = np.asarray(centroid) + inflection_offset * principal_axes[:, 2]
    return inflection_offset, np_center



def read_msms_surface(vertex_file, face_file):
    """Read MSMS vertices and triangles; convert 1-based indices to 0-based.

    The standard MSMS format has three header lines. Coordinates retain
    input precision to float64 accuracy, as used by the geometry calculations.
    """
    vertices = np.loadtxt(vertex_file, skiprows=3, usecols=(0, 1, 2), ndmin=2)
    faces = np.loadtxt(face_file, skiprows=3, usecols=(0, 1, 2),
                       dtype=np.int64, ndmin=2) - 1
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Surface must contain vertices and faces")
    if not np.isfinite(vertices).all():
        raise ValueError("Surface coordinates must be finite")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Face index is outside the vertex list")
    for filename, actual in ((vertex_file, len(vertices)), (face_file, len(faces))):
        with Path(filename).open() as stream:
            next(stream)
            next(stream)
            declared = int(next(stream).split()[0])
        if declared != actual:
            raise ValueError(f"{filename}: header count {declared} differs from {actual}")
    return vertices, faces


def contact_surface_area(vertices, faces, np_center, r_NP=100.0,
                         deltas=(0.5, 1.0, 1.5)):
    """Return delta, contact_area, triangle_count rows using triangle centroids.

    Count the entire area of each triangle whose centroid b satisfies
    abs(norm(b - np_center) - r_NP) <= delta (both sides of the sphere).
    With coordinates in Angstroms, the areas are in square Angstroms.
    """
    deltas = np.asarray(deltas, dtype=float)
    center = np.asarray(np_center, dtype=float)
    if deltas.ndim != 1 or not np.isfinite(deltas).all() or np.any(deltas < 0):
        raise ValueError("deltas must be a one-dimensional collection of finite nonnegative values")
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("np_center must contain three finite coordinates")
    if not np.isfinite(r_NP) or r_NP <= 0:
        raise ValueError("r_NP must be positive and finite")
    triangles = vertices[faces]
    triangle_centroids = triangles.mean(axis=1)
    triangle_areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0],
                 triangles[:, 2] - triangles[:, 0]), axis=1)
    shell_distance = np.abs(np.linalg.norm(triangle_centroids - center, axis=1) - r_NP)
    rows = []
    for delta in deltas:
        selected = shell_distance <= delta
        rows.append((delta, triangle_areas[selected].sum(dtype=np.float64),
                     np.count_nonzero(selected)))
    return np.asarray(rows, dtype=float)


def plot_contact_area_radius_sweep(csv_path):
    """Plot radius versus contact area with one marked dashed line per delta."""
    import matplotlib.pyplot as plt

    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        area_columns = sorted(
            (name for name in (reader.fieldnames or [])
             if name.startswith("area_delta_")),
            key=lambda name: float(name[len("area_delta_"):]))
        if "radius_angstrom" not in (reader.fieldnames or []) or not area_columns:
            raise ValueError("CSV requires radius_angstrom and area_delta_* columns")
        rows = [row for row in reader if row["radius_angstrom"].strip()]
    if not rows:
        raise ValueError("Contact-area CSV contains no data rows")
    radii = np.asarray([float(row["radius_angstrom"]) for row in rows])
    areas = np.asarray([[float(row[name]) for name in area_columns] for row in rows])
    if not np.isfinite(radii).all() or not np.isfinite(areas).all():
        raise ValueError("Radius and contact-area values must be finite")
    order = np.argsort(radii)
    fig, ax = plt.subplots(figsize=(9, 6))
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for index, name in enumerate(area_columns):
        marker = markers[index] if index < len(markers) else (index + 3, 0, 0)
        ax.plot(radii[order], areas[order, index], linestyle="--", marker=marker,
                label=f"delta = {name[len('area_delta_'):]}")
    ax.set_xlabel("Radius (Angstrom)")
    ax.set_ylabel("Contact area (Angstrom squared)")
    ax.set_title("Contact Area vs. Sphere Radius")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", nargs="?", type=Path,
                        default=Path(__file__).with_name("1gfl.pqr"))
    parser.add_argument("--arrow-scale", type=float, default=1.0,
                        help="Multiplier for arrow half-length sqrt(eigenvalue)")
    parser.add_argument("--no-show", action="store_true",
                        help="Save the plot without opening an interactive window")
    parser.add_argument("--surface-dir", type=Path, default=None,
                        help="MSMS mesh directory (default: ../den10 relative to the PQR file)")
    args = parser.parse_args()
    x, y, z, q, r = read_pqr(args.filename)
    print(f"Read {len(x)} atoms from {args.filename}")
    print(f"First atom: x={x[0]}, y={y[0]}, z={z[0]}, q={q[0]}, r={r[0]}")
    centroid, principal_axes, eigenvalues = coordinate_pca(x, y, z)
    with np.printoptions(precision=17):
        print("Centroid:", centroid)
        for i in range(3):
            print(f"Principal axis {i + 1}: {principal_axes[:, i]}")
            print(f"Eigenvalue {i + 1}: {eigenvalues[i]:.17g}")
    fig, ax = plot_coordinate_pca(x, y, z, centroid, principal_axes,
                                  eigenvalues, arrow_scale=args.arrow_scale)
    plot_path = args.filename.with_name(args.filename.stem + "_pca.png")
    fig.savefig(plot_path, dpi=200)
    print(f"Saved plot to {plot_path}")
    surface_dir = args.surface_dir or args.filename.resolve().parent.parent / "den10"
    vertices, faces = read_msms_surface(
        surface_dir / (args.filename.stem + ".vert"),
        surface_dir / (args.filename.stem + ".face"))
    #radii = np.arange(40.0, 160.0 + 1.0, 15.0)*5
    radii = np.concatenate((np.arange(40.0, 160.0 + 1.0, 15.0) * 5,[1000, 1500, 2000, 2500, 3000],))
    deltas = (0.5, 1.0, 1.5)
    contact_area_table = []
    sphere_centers = []
    contact_details = []
    import matplotlib.pyplot as plt
    if args.no_show:
        plt.close(fig)
    for r_NP in radii:
        offset, points_inside = scan_sphere_pc3(
            x, y, z, centroid, principal_axes, eigenvalues,
            r_NP=r_NP, step_size=0.1)
        inflection_offset, np_center = sphere_center_at_inflection(
            offset, points_inside, centroid, principal_axes, smoothing_width=3.0)
        print(f"Radius {r_NP:g}: inflection offset={inflection_offset:.17g}")
        print("NP sphere center: " + np.array2string(np_center, precision=17))
        sphere_centers.append([r_NP, inflection_offset, *np_center, 3.0])
        contact_results = contact_surface_area(vertices, faces, np_center, r_NP,
                                               deltas=deltas)
        contact_area_table.append([r_NP, *contact_results[:, 1]])
        for delta, area, count in contact_results:
            contact_details.append([r_NP, delta, area, count])
        scan_fig, scan_ax = plot_sphere_scan(offset, points_inside, r_NP)
        scan_ax.axvline(inflection_offset, color="crimson", linestyle="--",
                        label=f"Up-to-down inflection: {inflection_offset:.5f}")
        scan_ax.legend()
        prefix = args.filename.stem + f"_r{r_NP:g}"
        scan_path = args.filename.with_name(prefix + "_pc3_sphere_scan.png")
        #scan_fig.savefig(scan_path, dpi=200)
        data_path = args.filename.with_name(prefix + "_pc3_sphere_scan.csv")
        #np.savetxt(data_path, np.column_stack((offset, points_inside)),
        #           delimiter=",", header="offset,points_inside", comments="",
        #           fmt=["%.17g", "%d"])
        if args.no_show:
            plt.close(scan_fig)
    contact_area_table = np.asarray(contact_area_table)
    sphere_centers = np.asarray(sphere_centers)
    contact_details = np.asarray(contact_details)
    print("\nContact surface areas (Angstrom^2), triangle-centroid shell test:")
    print(f"{'Radius (A)':>12} {'delta=0.5':>16} {'delta=1.0':>16} {'delta=1.5':>16}")
    for radius, area05, area10, area15 in contact_area_table:
        print(f"{radius:12.0f} {area05:16.6f} {area10:16.6f} {area15:16.6f}")
    table_path = args.filename.with_name(args.filename.stem + "_contact_area_radius_sweep.csv")
    np.savetxt(table_path, contact_area_table, delimiter=",", comments="",
               header="radius_angstrom,area_delta_0.5,area_delta_1.0,area_delta_1.5",
               fmt="%.17g")
    centers_path = args.filename.with_name(args.filename.stem + "_np_centers_radius_sweep.csv")
    np.savetxt(centers_path, sphere_centers, delimiter=",", comments="",
               header="radius_angstrom,inflection_offset,center_x,center_y,center_z,smoothing_width",
               fmt="%.17g")
    details_path = args.filename.with_name(args.filename.stem + "_contact_details_radius_sweep.csv")
    np.savetxt(details_path, contact_details, delimiter=",", comments="",
               header="radius_angstrom,delta_angstrom,contact_area_angstrom_squared,triangle_count",
               fmt=["%.17g", "%.17g", "%.17g", "%d"])
    print(f"Saved contact area table to {table_path}")
    contact_fig, contact_ax = plot_contact_area_radius_sweep(table_path)
    contact_plot_path = table_path.with_suffix(".png")
    contact_fig.savefig(contact_plot_path, dpi=200)
    print(f"Saved contact area plot to {contact_plot_path}")
    if args.no_show:
        plt.close(contact_fig)
    print(f"Saved sphere centers to {centers_path}")
    print(f"Saved triangle counts to {details_path}")
    if not args.no_show:
        plt.show()
