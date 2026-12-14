"""Contact area versus NP radius at fixed penetration from first atom contact."""

import argparse
from pathlib import Path

import numpy as np

from read_pqr import read_pqr, coordinate_pca, read_msms_surface, contact_surface_area
from read_pqr_max_contact import write_csv


def first_atom_contact(coordinates, centroid, direction, radius, atom_radii=None):
    """Return first contact offset from negative infinity along direction.

    Atoms are points unless atom_radii is supplied. Each reachable atom has
    an entry offset a - sqrt((radius + atom_radius)**2 - transverse**2).
    The smallest entry offset is the first contact encountered.
    """
    relative = coordinates - centroid
    axial = relative @ direction
    transverse_squared = np.sum((relative - axial[:, None] * direction)**2, axis=1)
    effective_radius = np.full(len(coordinates), radius, dtype=float)
    if atom_radii is not None:
        effective_radius += atom_radii
    discriminant = effective_radius**2 - transverse_squared
    reachable = np.flatnonzero(discriminant >= 0)
    if not len(reachable):
        raise ValueError('No atom can be reached along this PC3 trajectory')
    entries = axial[reachable] - np.sqrt(discriminant[reachable])
    first = int(np.argmin(entries))
    return float(entries[first]), int(reachable[first])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    default_pqr = base / '1gfl.pqr'
    if not default_pqr.exists():
        default_pqr = base.parent / 'model' / '1gfl.pqr'
    parser.add_argument('filename', type=Path, nargs='?', default=default_pqr)
    parser.add_argument('--radii', nargs='+', type=float, default=[
        200, 275, 350, 425, 500, 575, 650, 725, 800, 1000, 1500, 2000, 2500, 3000, 4000, 5000])
    parser.add_argument('--touch-reference', choices=('center', 'surface'), default='center',
                        help='First contact with atom centers, or atom spheres using PQR radii')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--side', choices=('negative_pc3', 'positive_pc3', 'both'),
                        default='negative_pc3')
    args = parser.parse_args()
    if not np.isfinite(args.radii).all() or min(args.radii) <= 0:
        parser.error('Radii must be finite and positive')
    x, y, z, _, atom_radii = read_pqr(args.filename)
    coordinates = np.column_stack((x, y, z)).astype(float)
    atom_radii = np.asarray(atom_radii, dtype=float)
    if args.touch_reference == 'surface' and np.any(atom_radii < 0):
        parser.error('Atom radii must be nonnegative')
    centroid, axes, _ = coordinate_pca(x, y, z)
    mesh = args.filename.resolve().parent.parent / 'den10'
    vertices, faces = read_msms_surface(mesh / f'{args.filename.stem}.vert',
                                       mesh / f'{args.filename.stem}.face')
    out = args.output_dir or base / (
        f'{args.filename.stem}_penetration_{args.touch_reference}_{args.side}_refined_results')
    out.mkdir(parents=True, exist_ok=True)
    radii = np.unique(args.radii)
    # Integer ticks avoid duplicate junctions and floating-point range endpoints.
    penetrations = np.array([0, 5, 10, 15, 20, 22, 24, 26, 28, 30, 35, 40]) / 10.0
    deltas = (0.5, 1.0, 1.5)
    approaches = (('negative_pc3', 1), ('positive_pc3', -1))
    if args.side != 'both':
        approaches = tuple(pair for pair in approaches if pair[0] == args.side)
    results = {side: [] for side, _ in approaches}
    for radius in radii:
        for side, sign in approaches:
            direction = sign * axes[:, 2]
            first, atom_index = first_atom_contact(coordinates, centroid, direction, radius,
                atom_radii if args.touch_reference == 'surface' else None)
            first_center = centroid + first * direction
            gaps = np.linalg.norm(coordinates - first_center, axis=1) - radius
            if args.touch_reference == 'surface':
                gaps -= atom_radii
            if not np.isclose(gaps.min(), 0, atol=1e-8) or np.any(gaps < -1e-8):
                raise RuntimeError('Analytical first contact failed direct-distance check')
            for t in penetrations:
                directed_offset = first + t
                center = centroid + directed_offset * direction
                if not np.isclose(np.linalg.norm(center - first_center), t, atol=1e-9):
                    raise RuntimeError('Incorrect penetration displacement')
                actual_count = int(np.count_nonzero(
                    np.sum((coordinates - center)**2, axis=1) <= radius**2))
                for delta, area, count in contact_surface_area(
                        vertices, faces, center, radius, deltas=deltas):
                    results[side].append(dict(side=side, touch_reference=args.touch_reference,
                        radius_angstrom=float(radius), diameter_nm=float(radius / 5),
                        penetration_angstrom=float(t), delta_angstrom=float(delta),
                        contact_area_angstrom_squared=float(area), triangle_count=int(count),
                        first_touch_atom_record=atom_index + 1, first_touch_offset=sign * first,
                        offset=sign * directed_offset, center_x=float(center[0]),
                        center_y=float(center[1]), center_z=float(center[2]),
                        atom_centers_inside=actual_count))
        print(f'Completed radius {radius:g}: {args.side}', flush=True)
    import matplotlib.pyplot as plt
    for side, rows in results.items():
        write_csv(out / f'{side}_penetration_areas.csv', rows)
        nrows = int(np.ceil(len(penetrations) / 3))
        fig, grid = plt.subplots(nrows, 3, figsize=(16, 4 * nrows), sharex=True,
                                 squeeze=False)
        for ax, t in zip(grid.flat, penetrations):
            for delta, marker in zip(deltas, ('o', 's', '^')):
                selected = [r for r in rows if r['penetration_angstrom'] == t
                            and r['delta_angstrom'] == delta]
                ax.plot([r['radius_angstrom'] for r in selected],
                        [r['contact_area_angstrom_squared'] for r in selected],
                        marker=marker, linestyle='--', markersize=4, label=f'delta={delta:g}')
            ax.set_title(f't = {t:g} A')
            ax.set_xlabel('NP radius (A)')
            ax.set_ylabel('Contact area (A squared)')
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle(f'{side} approach: penetration from first atom {args.touch_reference} contact; '
                     'two-sided shell areas')
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / f'{side}_penetration_grid.png', dpi=200)
        plt.close(fig)
    print(f'Saved results to {out.resolve()}')


if __name__ == '__main__':
    main()
