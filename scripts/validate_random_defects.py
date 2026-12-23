"""Full-absorber validation of independently generated random defect boxes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write

from pace_net.modules.chunked_encoder import full_node_features, iter_chunked_features
from pace_net.modules.environment_clustering import (
    classify_distortion,
    cluster_environments,
    geometry_descriptors,
)
from pace_net.modules.environment_spectrum import EnvironmentIndex, predict_sites
from pace_net.modules.spectrum import load_spectrum_model
from scripts.generate_random_defects import random_defects
from scripts.audit_environment_spectrum import defect_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normal-representatives", type=int, default=1024)
    parser.add_argument("--representatives-per-cluster", type=int, default=256)
    parser.add_argument("--candidates-per-cluster", type=int, default=4096)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model, _ = load_spectrum_model("outputs/v15/v15_stage2/best.pt", device="cuda")
    k = model.k_grid.cpu().numpy()
    normal_geometry = geometry_descriptors(EnvironmentIndex(read(args.reference)))
    report = {"cases": []}
    selected = None
    for name, seed in (("calibration", 2026102702), ("held_out", 2026102703)):
        start = time.perf_counter()
        atoms, metadata, _ = random_defects(14, seed)
        out = args.output / name
        out.mkdir()
        write(out / "structure.xyz", atoms)
        (out / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
        features = full_node_features(model, atoms)[
            :, model.scalar_indices.cpu().numpy()
        ]
        encoded = np.empty_like(features)
        for indices, block, _ in iter_chunked_features(model, atoms, 12, 12):
            encoded[indices] = block[:, model.scalar_indices.cpu().numpy()]
        np.testing.assert_allclose(encoded, features, rtol=1e-4, atol=5e-5)
        encoding_max_error = float(np.abs(encoded - features).max())
        index = EnvironmentIndex(atoms)
        geometry = geometry_descriptors(index)
        flags, scores, gate = classify_distortion(geometry, normal_geometry)
        diagnostics = defect_diagnostics(atoms, geometry, flags)
        full = predict_sites(model, index, features, np.arange(len(atoms)))
        np.savez(
            out / "full_reference.npz",
            features=features,
            geometry=geometry,
            distorted=flags,
            spectra=full,
            k=k,
        )
        trials = []
        configurations = (
            [
                (radius, normal_limit)
                for normal_limit in (args.normal_representatives,)
                for radius in (1.6, 1.2, 0.8)
            ]
            if selected is None
            else [selected]
        )
        for radius, normal_limit in configurations:
            labels, reps, masses, clustering = cluster_environments(
                features,
                geometry,
                flags,
                radius=radius,
                normal_representatives=normal_limit,
                representatives_per_cluster=args.representatives_per_cluster,
                candidates_per_cluster=args.candidates_per_cluster,
            )
            average = np.average(full[reps], axis=0, weights=masses)
            mean = full.mean(axis=0)
            error = float(
                np.linalg.norm((average - mean) * k**2) / np.linalg.norm(mean * k**2)
            )
            mask = flags[reps]
            defect_average = np.average(full[reps[mask]], axis=0, weights=masses[mask])
            defect_mean = full[flags].mean(axis=0)
            defect_error = float(
                np.linalg.norm((defect_average - defect_mean) * k**2)
                / np.linalg.norm(defect_mean * k**2)
            )
            row = {
                "radius": radius,
                "normal_representatives": normal_limit,
                "clusters": clustering["clusters"],
                "representatives": len(reps),
                "relative_k2chi": error,
                "distorted_relative_k2chi": defect_error,
            }
            trials.append(row)
            print(json.dumps({"case": name, **row}), flush=True)
            if error <= 0.01 and defect_error <= 0.02:
                if selected is None:
                    selected = (radius, normal_limit)
                break
        np.savez(
            out / "clustered.npz",
            labels=labels,
            representatives=reps,
            representative_masses=masses,
            average=average,
            full_average=mean,
            k=k,
        )
        row = {
            "case": name,
            "atoms": len(atoms),
            "seconds": time.perf_counter() - start,
            "chunked_scalar_feature_max_abs_error": encoding_max_error,
            "diagnostics": diagnostics,
            "trials": trials,
            "clustering": clustering,
        }
        report["cases"].append(row)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        assert error <= 0.01 and defect_error <= 0.02, "spectrum tolerance failed"
        assert (
            diagnostics["normal_control_false_positive"] <= 0.02
        ), "normal false-positive target failed"
        assert all(
            x["recall"] >= 0.9 for x in diagnostics["exclusive_recall"].values()
        ), "exclusive defect recall failed"
        assert (
            diagnostics["distinct_descriptor_fraction"] > 0.999
        ), "environments unexpectedly repeated"
    report.update(
        state="complete",
        selected_radius=selected[0],
        selected_normal_representatives=selected[1],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"state": "complete", "selected": selected}), flush=True)


if __name__ == "__main__":
    main()
