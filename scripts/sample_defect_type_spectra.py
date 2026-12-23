"""Paired, stratified reference spectra for the isolated-defect comparison."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from pace_net.modules.environment_spectrum import EnvironmentIndex, predict_sites
from pace_net.modules.spectrum import load_spectrum_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--case",
        choices=("control", "vacancy", "shear", "screw", "edge"),
        required=True,
    )
    args = parser.parse_args()
    out = args.root / "reference" / args.case
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    atoms = read(args.root / "input" / args.case / "structure.xyz")
    sampling_path = args.root / "reference" / "sampling.npz"
    if args.case == "control":
        vacancy = read(args.root / "input/vacancy/structure.xyz")
        present = np.zeros(len(atoms), dtype=bool)
        present[vacancy.arrays["parent_site"]] = True
        strata = present.astype(int)
        for kind, factor in (("screw", 2), ("edge", 10)):
            metadata = json.loads(
                (args.root / "input" / kind / "generation.json").read_text()
            )
            plane = [i for i in range(3) if i != metadata["line_axis"]]
            distance = np.full(len(atoms), np.inf)
            for core in metadata["cores_A"]:
                delta = atoms.positions[:, plane] - np.asarray(core)[plane]
                box = atoms.cell.lengths()[plane]
                delta -= box * np.rint(delta / box)
                distance = np.minimum(distance, np.linalg.norm(delta, axis=1))
            strata += factor * np.searchsorted([4.0, 8.0, 16.0, 32.0], distance)
        population = np.bincount(strata)
        rng = np.random.default_rng(2026103101)
        selected = []
        for code, count in enumerate(population):
            if count:
                n = min(count, max(256, round(32768 * count / len(atoms))))
                selected.extend(
                    rng.choice(np.flatnonzero(strata == code), n, replace=False)
                )
        selected = np.asarray(selected)
        np.savez(
            sampling_path,
            parent_sites=selected,
            strata=strata[selected],
            population=population,
            vacancy_present=present[selected],
            total_atoms=len(atoms),
            vacancy_atoms=len(vacancy),
            seed=2026103101,
        )
    sample = np.load(sampling_path)
    parent_sites = sample["parent_sites"]
    if args.case == "vacancy":
        mask = sample["vacancy_present"]
        sites = np.searchsorted(atoms.arrays["parent_site"], parent_sites[mask])
    else:
        mask = np.ones(len(parent_sites), dtype=bool)
        sites = parent_sites
    model, _ = load_spectrum_model("outputs/v15/v15_stage2/best.pt", device="cuda")
    features = np.load(
        args.root / "prediction" / args.case / "scalar_features.npy", mmap_mode="r"
    )
    index = EnvironmentIndex(atoms)
    pieces = []
    for start in range(0, len(sites), 2048):
        pieces.append(
            predict_sites(
                model, index, features, sites[start : start + 2048], workers=12
            )
        )
        print(
            json.dumps(
                {
                    "case": args.case,
                    "sites": min(start + 2048, len(sites)),
                    "total": len(sites),
                    "seconds": time.perf_counter() - started,
                }
            ),
            flush=True,
        )
    k = model.k_grid.cpu().numpy()
    spectra = np.zeros((len(parent_sites), len(k)), dtype=np.float32)
    spectra[mask] = np.concatenate(pieces)
    np.savez(out / "spectra.npz", k=k, spectra=spectra, present=mask)
    report = {
        "case": args.case,
        "population_atoms": len(atoms),
        "sampled_absorbers": int(mask.sum()),
        "parent_sample_sites": len(parent_sites),
        "seconds": time.perf_counter() - started,
        "method": "Shared parent-site sample, stratified by vacancy presence and distance to both dislocation dipoles (4/8/16/32 A). Each populated stratum has at least 256 samples or a census. Per-case means use known population weights. Vacancy-absent parent sites are zero total-spectrum contributions, not absorbers.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
