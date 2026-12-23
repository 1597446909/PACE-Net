"""Fully occupied BCC control with the defect benchmark's original thermal noise."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defect-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.defect_metadata.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cells = metadata["cells_per_axis"]
    lattice = metadata["lattice_A"]
    grid = np.indices((cells, cells, cells)).reshape(3, -1).T
    positions = (
        (grid[:, None] + np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])) * lattice
    ).reshape(-1, 3)
    rng = np.random.default_rng(metadata["seed"])
    positions = (
        positions + rng.normal(0, metadata["thermal_sigma_A"], positions.shape)
    ) % (cells * lattice)
    atoms = Atoms(
        numbers=np.full(len(positions), 23),
        positions=positions,
        cell=np.eye(3) * cells * lattice,
        pbc=True,
    )
    write(args.output / "structure.xyz", atoms)
    report = {
        "atoms": len(atoms),
        "cells_per_axis": cells,
        "lattice_A": lattice,
        "seed": metadata["seed"],
        "thermal_sigma_A": metadata["thermal_sigma_A"],
        "vacancies": 0,
        "shear_patches": 0,
        "extra_random_displacement_patches": 0,
        "paired_defect_metadata": str(args.defect_metadata),
        "construction": "Fully occupied global BCC V lattice; same per-lattice-site thermal noise as the defect benchmark before defects were added. No relaxation.",
        "generation_and_write_seconds": time.perf_counter() - started,
    }
    (args.output / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
