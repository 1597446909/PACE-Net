"""Create controlled BCC defects; validate clustering against every absorber."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ase.build import bulk
from ase.io import write

from pace_net.modules.chunked_encoder import full_node_features
from pace_net.modules.environment_clustering import (
    classify_distortion,
    cluster_environments,
    geometry_descriptors,
)
from pace_net.modules.environment_spectrum import EnvironmentIndex, predict_sites
from pace_net.modules.spectrum import load_spectrum_model
from scripts.eval_environment_spectrum import CONFIG_DEFAULTS


def relative_spectrum_error(predicted, reference, k):
    return float(
        np.linalg.norm((predicted - reference) * k**2)
        / np.linalg.norm(reference * k**2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/v15/v15_stage2/best.pt")
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    model, _ = load_spectrum_model(args.model, device="cuda")
    k = model.k_grid.cpu().numpy()
    ideal = bulk("V", "bcc", a=2.985, cubic=True).repeat((6, 6, 6))
    normal = ideal.copy()
    normal.positions += np.random.default_rng(20).normal(
        0, 0.025, normal.positions.shape
    )
    normal.wrap()
    write(args.output / "normal_reference.xyz", normal)
    reference_geometry = geometry_descriptors(EnvironmentIndex(normal), args.workers)
    report = {
        "model": str(args.model),
        "normal_displacement_sigma_A": 0.025,
        "global_error_limit": 0.01,
        "distorted_mean_error_limit": 0.02,
        "cases": [],
    }
    chosen_radius = None
    for name, seed in (("calibration", 31), ("held_out", 47)):
        atoms = ideal.copy()
        delta = atoms.positions - np.array([8.955, 8.955, 8.955])
        distance = np.linalg.norm(delta, axis=1)
        rng = np.random.default_rng(seed)
        atoms.positions += rng.normal(0, 0.025, atoms.positions.shape)
        taper = np.clip(1 - distance / 5.5, 0, 1)
        atoms.positions[:, 0] += 0.35 * delta[:, 1] * taper
        core = distance < 4.2
        atoms.positions[core] += rng.normal(0, 0.22, (core.sum(), 3))
        atoms.set_array("defect_core", core)
        atoms.set_array("normal_control", distance > 8)
        del atoms[np.argmin(distance)]
        atoms.wrap()
        case_dir = args.output / name
        case_dir.mkdir()
        write(case_dir / "structure.xyz", atoms)
        features = full_node_features(model, atoms)[
            :, model.scalar_indices.cpu().numpy()
        ]
        index = EnvironmentIndex(atoms)
        geometry = geometry_descriptors(index, args.workers)
        distorted, scores, gate = classify_distortion(geometry, reference_geometry)
        full = predict_sites(
            model, index, features, np.arange(len(atoms)), workers=args.workers
        )
        np.savez(
            case_dir / "full_reference.npz",
            k=k,
            spectra=full,
            features=features,
            geometry=geometry,
            distorted=distorted,
            scores=scores,
        )
        trials = []
        radii = (0.8, 0.6, 0.4) if chosen_radius is None else (chosen_radius,)
        for radius in radii:
            labels, representatives, counts, clustering = cluster_environments(
                features, geometry, distorted, radius
            )
            average = np.average(full[representatives], axis=0, weights=counts)
            full_mean = full.mean(axis=0)
            rep_distorted = distorted[representatives]
            defect_average = np.average(
                full[representatives[rep_distorted]],
                axis=0,
                weights=counts[rep_distorted],
            )
            error = relative_spectrum_error(average, full_mean, k)
            defect_error = relative_spectrum_error(
                defect_average, full[distorted].mean(axis=0), k
            )
            trial = {
                **clustering,
                "relative_k2chi": error,
                "distorted_relative_k2chi": defect_error,
            }
            trials.append(trial)
            print(json.dumps({"case": name, **trial}), flush=True)
            if error <= 0.01 and defect_error <= 0.02:
                if chosen_radius is None:
                    chosen_radius = radius
                break
        recall = float(distorted[atoms.arrays["defect_core"]].mean())
        false_positive = float(distorted[atoms.arrays["normal_control"]].mean())
        row = {
            "case": name,
            "atoms": len(atoms),
            "gate": gate,
            "defect_core_recall": recall,
            "normal_control_false_positive": false_positive,
            "trials": trials,
        }
        report["cases"].append(row)
        np.savez(
            case_dir / "clustered.npz",
            labels=labels,
            representatives=representatives,
            representative_masses=counts,
            cluster_counts=clustering["cluster_counts"],
            representative_clusters=clustering["representative_clusters"],
            spectra=full[representatives],
            average=average,
            full_average=full_mean,
            k=k,
        )
        np.savetxt(
            case_dir / "average_chi.dat",
            np.column_stack((k, full_mean, average)),
            header="k full_average clustered_average",
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        assert error <= 0.01 and defect_error <= 0.02, "spectrum error target failed"
        assert len(representatives) < len(atoms) / 2, "too many representatives"
        assert recall >= 0.9 and false_positive <= 0.02, "distortion separation failed"
        cluster_strata = np.empty(clustering["clusters"], dtype=bool)
        cluster_strata[clustering["representative_clusters"]] = distorted[
            representatives
        ]
        assert np.all(distorted == cluster_strata[labels])
        np.testing.assert_allclose(counts.sum(), len(atoms))
    # Equivalent perfect lattice sites must remain one class despite numerical noise.
    perfect_features = full_node_features(model, ideal)[
        :, model.scalar_indices.cpu().numpy()
    ]
    perfect_geometry = geometry_descriptors(EnvironmentIndex(ideal), args.workers)
    flags, _, _ = classify_distortion(perfect_geometry, reference_geometry)
    _, reps, _, perfect_report = cluster_environments(
        perfect_features, perfect_geometry, flags, chosen_radius
    )
    assert len(reps) == 1 and not flags.any()

    # Reference-free compression is calibrated on all five cases, then frozen.
    free_config = CONFIG_DEFAULTS.copy()
    free_trials = []
    free_cases = []
    selected_free = None
    for split, seed in (("calibration", 101), ("held_out", 102)):
        cases = []
        for kind in ("thermal", "uniaxial", "shear", "vacancy", "displacement"):
            atoms = ideal.copy()
            rng = np.random.default_rng(seed)
            atoms.positions += rng.normal(0, 0.025, atoms.positions.shape)
            delta = atoms.positions - np.asarray(atoms.cell).sum(axis=0) / 2
            distance = np.linalg.norm(delta, axis=1)
            if kind == "uniaxial":
                cell = atoms.cell.copy()
                cell[2] *= 0.9
                atoms.set_cell(cell, scale_atoms=True)
            elif kind == "shear":
                atoms.positions[:, 0] += (
                    0.35 * delta[:, 1] * np.clip(1 - distance / 5.5, 0, 1)
                )
            elif kind == "vacancy":
                del atoms[np.argmin(distance)]
            elif kind == "displacement":
                core = distance < 4.2
                atoms.positions[core] += rng.normal(0, 0.22, (core.sum(), 3))
            atoms.wrap()
            folder = args.output / "reference_free" / split / kind
            folder.mkdir(parents=True)
            write(folder / "structure.xyz", atoms)
            features = full_node_features(model, atoms)[
                :, model.scalar_indices.cpu().numpy()
            ]
            geometry = geometry_descriptors(EnvironmentIndex(atoms), args.workers)
            full = predict_sites(
                model,
                EnvironmentIndex(atoms),
                features,
                np.arange(len(atoms)),
                workers=args.workers,
                batch_size=free_config["prediction_batch_size"],
            )
            np.savez(folder / "full_reference.npz", spectra=full, k=k)
            cases.append((kind, features, geometry, full, folder))
        choices = (
            [(radius, limit) for limit in (128, 256) for radius in (0.8, 0.6, 0.4)]
            if selected_free is None
            else [selected_free]
        )
        for radius, limit in choices:
            rows = []
            for kind, features, geometry, full, folder in cases:
                labels, reps, masses, info = cluster_environments(
                    features,
                    geometry,
                    radius=radius,
                    representatives_per_cluster=limit,
                    candidates_per_cluster=free_config["candidates_per_cluster"],
                    seed=free_config["seed"],
                    fit_samples=free_config["fit_samples"],
                    pca_variance=free_config["pca_variance"],
                    equivalence_radius=free_config["equivalence_radius"],
                )
                average = np.average(full[reps], axis=0, weights=masses)
                error = relative_spectrum_error(average, full.mean(axis=0), k)
                np.testing.assert_allclose(masses.sum(), len(features))
                assert np.all(masses >= 0)
                assert sum(info["cluster_counts"]) == len(features)
                rows.append(
                    {
                        "split": split,
                        "case": kind,
                        "atoms": len(features),
                        "clusters": info["clusters"],
                        "representatives": len(reps),
                        "relative_k2chi": error,
                    }
                )
                np.savez(
                    folder / "clustered.npz",
                    labels=labels,
                    representatives=reps,
                    representative_masses=masses,
                    average=average,
                    full_average=full.mean(axis=0),
                )
            maximum = max(row["relative_k2chi"] for row in rows)
            free_trials.append(
                {
                    "split": split,
                    "radius": radius,
                    "representatives_per_cluster": limit,
                    "max_relative_k2chi": maximum,
                }
            )
            print(
                json.dumps({"stage": "reference_free_validation", **free_trials[-1]}),
                flush=True,
            )
            if maximum <= 0.01:
                if selected_free is None:
                    selected_free = (radius, limit)
                free_cases.extend(rows)
                break
        report["reference_free"] = {"cases": free_cases, "trials": free_trials}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        assert maximum <= 0.01, "reference-free spectrum error target failed"
    free_config.update(
        cluster_radius=selected_free[0], representatives_per_cluster=selected_free[1]
    )
    _, free_reps, _, free_perfect = cluster_environments(
        perfect_features,
        perfect_geometry,
        radius=selected_free[0],
        representatives_per_cluster=selected_free[1],
    )
    assert len(free_reps) == free_perfect["clusters"] == 1
    report["reference_free"].update(config=free_config, perfect_lattice=free_perfect)
    (args.output / "reference_free_config.yaml").write_text(
        yaml.safe_dump(free_config, sort_keys=False),
        encoding="utf-8",
    )
    report.update(
        {
            "selected_radius": chosen_radius,
            "perfect_lattice": perfect_report,
            "seconds": time.perf_counter() - started,
            "state": "complete",
        }
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"state": "complete", "radius": chosen_radius, "seconds": report["seconds"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
