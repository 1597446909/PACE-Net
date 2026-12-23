"""Generate a whole independently disordered BCC V box, without tiling defects."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write
from scipy.spatial import cKDTree


def random_defects(cells, seed, vacancy_fraction=0.0234375):
    rng = np.random.default_rng(seed)
    lattice = 2.985
    length = cells * lattice
    grid = np.indices((cells, cells, cells)).reshape(3, -1).T
    ideal = (
        (grid[:, None] + np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])) * lattice
    ).reshape(-1, 3)
    tree = cKDTree(ideal, boxsize=length)
    thermal = rng.normal(0, 0.04, ideal.shape)
    displacement = np.zeros_like(ideal)
    tags = np.zeros(len(ideal), dtype=np.uint8)
    normal_control = np.ones(len(ideal), dtype=bool)
    patch_records = []
    for kind, density in (("shear", 256), ("random_displacement", 384)):
        patches = max(1, round(density * (cells / 80) ** 3))
        for _ in range(patches):
            center = rng.uniform(0, length, 3)
            radius = rng.uniform(8, 18) if kind == "shear" else rng.uniform(8, 12)
            members = np.asarray(tree.query_ball_point(center, radius), dtype=int)
            delta = ideal[members] - center
            delta -= length * np.rint(delta / length)
            distance = np.linalg.norm(delta, axis=1)
            taper = (1 - (distance / radius) ** 2) ** 2
            record = {
                "kind": kind,
                "center_A": center.tolist(),
                "radius_A": float(radius),
            }
            if kind == "shear":
                normal = rng.normal(size=3)
                normal /= np.linalg.norm(normal)
                tangent = rng.normal(size=3)
                tangent -= tangent.dot(normal) * normal
                tangent /= np.linalg.norm(tangent)
                amplitude = rng.uniform(0.30, 0.50)
                displacement[members] += (
                    amplitude * (delta @ normal * taper)[:, None] * tangent
                )
                tags[members[distance < 0.4 * radius]] |= 2
                record.update(
                    amplitude=float(amplitude),
                    normal=normal.tolist(),
                    direction=tangent.tolist(),
                )
            else:
                sigma = rng.uniform(0.10, 0.14)
                kicks = rng.normal(0, sigma, (len(members), 3))
                kicks *= np.minimum(1, 0.35 / np.linalg.norm(kicks, axis=1))[:, None]
                displacement[members] += kicks
                tags[members[np.linalg.norm(kicks, axis=1) > 0.22]] |= 4
                record.update(
                    displacement_sigma_A=float(sigma), max_displacement_A=0.35
                )
            normal_control[tree.query_ball_point(center, radius + 5)] = False
            patch_records.append(record)
    removed = rng.choice(
        len(ideal), round(vacancy_fraction * len(ideal)), replace=False
    )
    vacancy_positions = ideal[removed]
    distances, _ = cKDTree(vacancy_positions, boxsize=length).query(ideal, workers=12)
    tags[distances < 1.01 * lattice] |= 1
    normal_control[distances < 6] = False
    keep = np.ones(len(ideal), dtype=bool)
    keep[removed] = False
    positions = (ideal[keep] + thermal[keep] + displacement[keep]) % length
    atoms = Atoms(
        numbers=np.full(keep.sum(), 23),
        positions=positions,
        cell=np.eye(3) * length,
        pbc=True,
    )
    atoms.set_array("defect_tags", tags[keep].astype(np.int32))
    atoms.set_array("normal_control", normal_control[keep])
    nearest, _ = cKDTree(positions, boxsize=length).query(positions, k=2, workers=12)
    metadata = {
        "seed": seed,
        "cells_per_axis": cells,
        "lattice_A": lattice,
        "atoms": len(atoms),
        "initial_lattice_sites": len(ideal),
        "vacancies": len(removed),
        "vacancy_fraction": len(removed) / len(ideal),
        "thermal_sigma_A": 0.04,
        "minimum_pair_distance_A": float(nearest[:, 1].min()),
        "vacancy_neighbor_atoms": int(np.count_nonzero(tags[keep] & 1)),
        "shear_core_atoms": int(np.count_nonzero(tags[keep] & 2)),
        "random_displacement_core_atoms": int(np.count_nonzero(tags[keep] & 4)),
        "normal_control_atoms": int(normal_control[keep].sum()),
        "patches": patch_records,
        "construction": "One global BCC lattice; independent per-atom thermal noise, global random vacancy selection and independently located/oriented defect patches. No defect configuration is tiled.",
    }
    return atoms, metadata, vacancy_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026102701)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cells < 14:
        raise ValueError(
            "at least 14 cells per axis are required for these defect patch radii"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    atoms, metadata, vacancies = random_defects(args.cells, args.seed)
    write(args.output / "structure.xyz", atoms)
    np.save(args.output / "vacancy_positions.npy", vacancies)
    rng = np.random.default_rng(args.seed + 100)
    grid = np.indices((12, 12, 12)).reshape(3, -1).T
    positions = (
        (grid[:, None] + np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])) * 2.985
    ).reshape(-1, 3)
    positions = (positions + rng.normal(0, 0.04, positions.shape)) % (12 * 2.985)
    reference = Atoms(
        numbers=np.full(len(positions), 23),
        positions=positions,
        cell=np.eye(3) * 12 * 2.985,
        pbc=True,
    )
    write(args.output / "normal_reference.xyz", reference)
    metadata["generation_and_write_seconds"] = time.perf_counter() - started
    (args.output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "patches"}), flush=True)


if __name__ == "__main__":
    main()
