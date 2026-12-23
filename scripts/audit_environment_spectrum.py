"""Independent finite-population reference and defect/cluster diagnostics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from pace_net.modules.environment_spectrum import EnvironmentIndex, predict_sites
from pace_net.modules.spectrum import load_spectrum_model


def defect_diagnostics(atoms, geometry, flags):
    tags = atoms.arrays["defect_tags"]
    control = atoms.arrays["normal_control"]
    result = {
        "normal_control_atoms": int(control.sum()),
        "normal_control_false_positive": float(flags[control].mean()),
        "distorted_atoms": int(flags.sum()),
        "recall": {},
        "exclusive_recall": {},
    }
    for name, bit in (("vacancy", 1), ("shear", 2), ("random_displacement", 4)):
        mask = (tags & bit) > 0
        exclusive = tags == bit
        result["recall"][name] = {
            "atoms": int(mask.sum()),
            "recall": float(flags[mask].mean()),
        }
        result["exclusive_recall"][name] = {
            "atoms": int(exclusive.sum()),
            "recall": float(flags[exclusive].mean()),
        }
    quantized = np.rint(geometry[:, :14] / 1e-5).astype(np.int32)
    unique = len(np.unique(quantized, axis=0))
    result.update(
        {
            "bond_length_resolution_A": 1e-5,
            "distinct_14_bond_descriptors": unique,
            "distinct_descriptor_fraction": unique / len(atoms),
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=2026102799)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("samples must be at least 2")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    atoms = read(args.input, index=0)
    prediction = json.loads((args.prediction / "report.json").read_text())
    features = np.load(args.prediction / "scalar_features.npy", mmap_mode="r")
    geometry = np.load(args.prediction / "geometry.npy", mmap_mode="r")
    clusters = np.load(args.prediction / "clusters.npz")
    predicted = np.load(args.prediction / "spectra.npz")
    calibrated = "distorted" in clusters.files
    labels = clusters["labels"]
    reps = clusters["representatives"]
    if calibrated:
        flags = clusters["distorted"]
        diagnostics = defect_diagnostics(atoms, geometry, flags)
        severity_edges = np.quantile(
            clusters["distortion_scores"][flags], [0.5, 0.9, 0.99, 0.999]
        )
        severity = np.where(
            flags, 1 + np.searchsorted(severity_edges, clusters["distortion_scores"]), 0
        )
        strata = (
            atoms.arrays["defect_tags"].astype(int)
            + 8 * atoms.arrays["normal_control"]
            + 16 * flags
            + 32 * severity
        )
    else:
        strata = np.zeros(len(atoms), dtype=int)
    population = np.bincount(strata)
    rng = np.random.default_rng(args.seed)
    sites = []
    sample_strata = []
    for code, count in enumerate(population):
        if count:
            size = (
                min(count, max(512, round(args.samples * count / len(atoms))))
                if calibrated
                else min(count, args.samples)
            )
            selected = rng.choice(np.flatnonzero(strata == code), size, replace=False)
            sites.extend(selected)
            sample_strata.extend([code] * size)
    sites = np.asarray(sites)
    sample_strata = np.asarray(sample_strata)
    model, _ = load_spectrum_model(prediction["model"], device="cuda")
    index = EnvironmentIndex(atoms)
    runtime = (
        prediction["effective_config"]
        if "effective_config" in prediction
        else {"workers": 12, "prediction_batch_size": 32}
    )
    pieces = []
    for start in range(0, len(sites), 2048):
        pieces.append(
            predict_sites(
                model,
                index,
                features,
                sites[start : start + 2048],
                workers=runtime["workers"],
                batch_size=runtime["prediction_batch_size"],
            )
        )
        print(
            json.dumps(
                {
                    "reference_sites": min(start + 2048, len(sites)),
                    "total": len(sites),
                    "seconds": time.perf_counter() - started,
                }
            ),
            flush=True,
        )
    spectra = np.concatenate(pieces)
    k = model.k_grid.cpu().numpy()
    np.savez(
        args.output / "reference_samples.npz",
        sites=sites,
        strata=sample_strata,
        spectra=spectra,
        k=k,
        population=population,
    )
    means = {}
    covariances = {}
    sample_counts = {}
    for code, count in enumerate(population):
        if count:
            y = spectra[sample_strata == code].astype(np.float64) * k**2
            sample_counts[code] = len(y)
            means[code] = y.mean(axis=0)
            if len(y) == count:
                covariances[code] = np.zeros((len(k), len(k)))
            else:
                centered = y - means[code]
                covariances[code] = (
                    (1 - len(y) / count)
                    * (centered.T @ centered)
                    / ((len(y) - 1) * len(y))
                )
    metrics = {}
    bootstrap_rng = np.random.default_rng(args.seed + 1)
    rep_codes = strata[reps]
    comparisons = [("overall", lambda c: True)]
    if calibrated:
        comparisons.append(("distorted", lambda c: bool(c & 16)))
    for name, selector in comparisons:
        codes = [code for code in means if selector(code)]
        total = sum(population[code] for code in codes)
        mean = sum(population[code] / total * means[code] for code in codes)
        covariance = sum(
            (population[code] / total) ** 2 * covariances[code] for code in codes
        )
        use = np.array([selector(code) for code in rep_codes])
        estimate = (
            np.average(
                predicted["representative_spectra"][use],
                axis=0,
                weights=clusters["weights"][use],
            )
            * k**2
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        deviations = (
            bootstrap_rng.normal(size=(4000, len(k)))
            * np.sqrt(np.maximum(eigenvalues, 0))
        ) @ eigenvectors.T
        boot = mean + deviations
        errors = np.linalg.norm(boot - estimate, axis=1) / np.linalg.norm(boot, axis=1)
        confidence_radius = float(np.quantile(np.linalg.norm(deviations, axis=1), 0.95))
        confidence_upper = (
            float(
                (np.linalg.norm(estimate - mean) + confidence_radius)
                / (np.linalg.norm(mean) - confidence_radius)
            )
            if np.linalg.norm(mean) > confidence_radius
            else float("inf")
        )
        metrics[name] = {
            "relative_k2chi": float(
                np.linalg.norm(estimate - mean) / np.linalg.norm(mean)
            ),
            "approximate_95_percent_interval": np.quantile(
                errors, [0.025, 0.975]
            ).tolist(),
            "relative_reference_standard_error_l2": float(
                np.sqrt(np.trace(covariance)) / np.linalg.norm(mean)
            ),
            "population_atoms": int(total),
            "conservative_approximate_95_percent_upper_bound": confidence_upper,
        }
        np.savez(
            args.output / (name + "_comparison.npz"),
            k=k,
            reference_k2chi=mean,
            predicted_k2chi=estimate,
            reference_mean_covariance=covariance,
        )
    # Independent samples also expose spectral variation within each structural class.
    cluster_rows = []
    inclusion_weights = (
        population[sample_strata]
        / np.bincount(sample_strata, minlength=len(population))[sample_strata]
    )
    for cluster, count in enumerate(clusters["cluster_counts"]):
        member = labels[sites] == cluster
        if member.sum() >= 20:
            values = spectra[member] * k**2
            sampling_weights = inclusion_weights[member]
            center = np.average(values, axis=0, weights=sampling_weights)
            rms = float(
                np.sqrt(
                    np.average(
                        np.sum((values - center) ** 2, axis=1), weights=sampling_weights
                    )
                )
                / np.linalg.norm(center)
            )
            cluster_rows.append(
                {
                    "cluster": cluster,
                    "population": int(count),
                    "sampled_atoms": int(member.sum()),
                    "relative_within_cluster_spectral_rms": rms,
                }
            )
    report = {
        "state": "complete",
        "input": str(args.input),
        "prediction": str(args.prediction),
        "samples": len(sites),
        "seed": args.seed,
        "sample_counts": sample_counts,
        "accuracy": metrics,
        "cluster_spectral_variation": cluster_rows,
        "reference_seconds": time.perf_counter() - started,
        "reference_method": "Independent stratified simple random sampling without replacement from this actual million-atom box; finite-population covariance and Gaussian mean bootstrap (4000 draws). No tiled-cell reference.",
    }
    if calibrated:
        report.update(
            diagnostics=diagnostics,
            distortion_score_stratum_edges=severity_edges.tolist(),
        )
    else:
        report["reference_method"] = (
            "Independent simple random sampling without replacement from this input; "
            "finite-population covariance and Gaussian mean bootstrap (4000 draws)."
        )
    report["accuracy_target_passed"] = metrics["overall"][
        "conservative_approximate_95_percent_upper_bound"
    ] <= 0.01 and (
        not calibrated
        or metrics["distorted"]["conservative_approximate_95_percent_upper_bound"]
        <= 0.02
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "state",
                    "samples",
                    "accuracy",
                    "reference_seconds",
                    "accuracy_target_passed",
                )
            }
        ),
        flush=True,
    )

    assert report[
        "accuracy_target_passed"
    ], "spectrum approximation error target failed"


if __name__ == "__main__":
    main()
