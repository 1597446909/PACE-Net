"""Matched global BCC V boxes with isolated vacancy, shear or dislocation defects."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, make_supercell
from ase.io import write
from scipy.spatial import cKDTree


def dislocation_field(positions, lengths, kind, image_shells):
    import atomman as am

    # Original cubic crystal directions of the common simulation x, y and z axes.
    axes = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], dtype=float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    elastic = am.ElasticConstants(C11=228.7, C12=119.0, C44=43.2)
    burgers = np.full(3, 2.985 / 2)
    if kind == "screw":
        m, n, line = np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]), 0
        motion, normal = 2, 1
    else:
        m, n, line = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 2
        motion, normal = 0, 1
    solution = am.defect.Stroh(elastic, burgers, transform=axes, m=m, n=n)
    mvect, nvect = lengths[motion] * m, lengths[normal] * n
    x1, x2 = -mvect / 4, mvect / 4
    # A straight Volterra field is invariant along its line; evaluate each
    # transverse coordinate once, then add independent thermal noise globally.
    transverse, inverse = np.unique(
        np.round(positions[:, [motion, normal]], 8), axis=0, return_inverse=True
    )
    points = np.zeros((len(transverse), 3))
    points[:, [motion, normal]] = transverse
    field = am.defect.Dislocation.dipole_displacement(
        solution, points, x1, x2, mvect, nvect, N=image_shells
    )
    # Check continuity along complete opposite faces, not just at corners.
    boundary = []
    for axis, other in ((motion, normal), (normal, motion)):
        left = np.zeros((31, 3))
        left[:, axis] = -lengths[axis] / 2
        left[:, other] = np.linspace(-0.49, 0.49, 31) * lengths[other]
        right = left.copy()
        right[:, axis] += lengths[axis]
        pair = am.defect.Dislocation.dipole_displacement(
            solution, np.vstack((left, right)), x1, x2, mvect, nvect, N=image_shells
        )
        delta = pair[31:] - pair[:31]
        b = solution.burgers
        delta -= np.rint(delta @ b / (b @ b))[:, None] * b
        boundary.append(float(np.linalg.norm(delta, axis=1).max()))
    report = {
        "burgers_crystal": [0.5, 0.5, 0.5],
        "burgers_cartesian_A": solution.burgers.tolist(),
        "line_crystal": [1, 1, 1] if kind == "screw" else [1, 1, -2],
        "slip_plane": [1, -1, 0],
        "line_axis": line,
        "cores_A": (np.array([x1, x2]) + lengths / 2).tolist(),
        "ideal_line_density_m-2": 2 / (lengths[motion] * lengths[normal]) * 1e20,
        "periodic_face_displacement_mismatch_A": boundary,
        "elastic_constants_GPa": {"C11": 228.7, "C12": 119.0, "C44": 43.2},
        "elastic_source": "https://www.sciencedirect.com/science/article/abs/pii/S0022311511005897",
        "construction_source": "https://www.ctcms.nist.gov/potentials/atomman/tutorial/4.9._Dislocation_configurations_generator.html",
        "periodic_image_shells": image_shells,
        "cell_condition": "Fixed common orthorhombic cell; periodic Volterra dipole with image sum and linear boundary correction. No extra balancing homogeneous strain or energy relaxation.",
    }
    return field[inverse], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("control", "vacancy", "shear", "screw", "edge"),
        default=["control", "vacancy", "shear", "screw", "edge"],
    )
    parser.add_argument("--repeats", nargs=3, type=int, default=[96, 54, 34])
    parser.add_argument("--image-shells", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    a = 2.985
    unit = make_supercell(
        bulk("V", "bcc", a=a), np.array([[1, 1, 1], [-1, 1, 0], [-1, -1, 2]])
    )
    unit.set_cell(
        np.diag([a * np.sqrt(3) / 2, a * np.sqrt(2), a * np.sqrt(6)]), scale_atoms=True
    )
    base = unit.repeat(args.repeats)
    base.translate(np.array([0.125, 0.25, 0.25]) @ unit.cell.array)
    base.wrap()
    lengths = base.cell.lengths()
    positions = base.positions - lengths / 2
    thermal = np.random.default_rng(2026103001).normal(0, 0.04, positions.shape)
    for kind in args.cases:
        out = args.output / kind
        out.mkdir(exist_ok=False)
        keep = np.ones(len(base), dtype=bool)
        displacement = np.zeros_like(positions)
        report = {
            "kind": kind,
            "initial_atoms": len(base),
            "lattice_A": a,
            "cell_lengths_A": lengths.tolist(),
            "repeats": args.repeats,
            "thermal_seed": 2026103001,
            "thermal_sigma_A": 0.04,
            "crystal_axes": [[1, 1, 1], [1, -1, 0], [1, 1, -2]],
            "construction": "A common global crystal with paired, independent per-atom thermal noise. No defective small cell is tiled. No energy relaxation.",
        }
        if kind == "vacancy":
            removed = np.random.default_rng(2026103002).choice(
                len(base), round(len(base) * 3 / 128), replace=False
            )
            keep[removed] = False
            report.update(
                vacancies=len(removed), vacancy_fraction=len(removed) / len(base)
            )
        elif kind == "shear":
            rng = np.random.default_rng(2026103003)
            tree = cKDTree(base.positions, boxsize=lengths)
            patches = []
            for _ in range(round(256 * len(base) / 1024000)):
                center = rng.uniform(0, lengths)
                radius = rng.uniform(8, 18)
                members = np.asarray(tree.query_ball_point(center, radius))
                delta = base.positions[members] - center
                delta -= lengths * np.rint(delta / lengths)
                distance = np.linalg.norm(delta, axis=1)
                normal = rng.normal(size=3)
                normal /= np.linalg.norm(normal)
                tangent = rng.normal(size=3)
                tangent -= tangent.dot(normal) * normal
                tangent /= np.linalg.norm(tangent)
                gamma = rng.uniform(0.30, 0.50)
                displacement[members] += (
                    gamma
                    * (delta @ normal * (1 - (distance / radius) ** 2) ** 2)[:, None]
                    * tangent
                )
                patches.append(
                    {
                        "center_A": center.tolist(),
                        "radius_A": float(radius),
                        "gamma": float(gamma),
                        "normal": normal.tolist(),
                        "direction": tangent.tolist(),
                    }
                )
            report.update(patches=patches, shear_patches=len(patches))
        elif kind in ("screw", "edge"):
            displacement, details = dislocation_field(
                positions, lengths, kind, args.image_shells
            )
            report.update(details)
        final = (base.positions + displacement + thermal)[keep] % lengths
        atoms = Atoms(
            numbers=np.full(len(final), 23), positions=final, cell=base.cell, pbc=True
        )
        atoms.set_array("parent_site", np.flatnonzero(keep).astype(np.int32))
        nearest, _ = cKDTree(final, boxsize=lengths).query(final, k=2, workers=12)
        report.update(
            atoms=len(atoms), minimum_pair_distance_A=float(nearest[:, 1].min())
        )
        write(out / "structure.xyz", atoms)
        report["elapsed_seconds"] = time.perf_counter() - started
        (out / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({k: v for k, v in report.items() if k != "patches"}), flush=True
        )


if __name__ == "__main__":
    main()
