"""Full-system MACE, reference-optional representatives and average EXAFS."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ase.io import read

from pace_net.modules.chunked_encoder import iter_chunked_features
from pace_net.modules.environment_clustering import (
    classify_distortion,
    cluster_environments,
    geometry_descriptors,
)
from pace_net.modules.environment_spectrum import EnvironmentIndex, predict_sites
from pace_net.modules.spectrum import load_spectrum_model

CONFIG_DEFAULTS = {
    "cluster_radius": 0.8,
    "fit_samples": 16384,
    "pca_variance": 0.995,
    "equivalence_radius": 0.03,
    "representatives_per_cluster": 128,
    "candidates_per_cluster": 2048,
    "normal_representatives": None,
    "seed": 20261026,
    "thermal_quantile": 0.995,
    "threshold_factor": 1.4,
    "core_size": 24.0,
    "workers": 12,
    "prediction_batch_size": 32,
}


def parse_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config.yaml",
    )
    config_args, _ = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional normal BCC at matching temperature and pressure",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/v15/v15_stage2/best.pt")
    )
    parser.add_argument("--repeat", type=int, nargs=3, default=(1, 1, 1))
    parser.add_argument(
        "--full-reference",
        type=Path,
        help="NPZ containing all-site spectra for the periodic input before repetition",
    )
    config = yaml.safe_load(config_args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        parser.error("config must be a YAML mapping")
    unknown = config.keys() - CONFIG_DEFAULTS.keys()
    if unknown:
        parser.error(f"unknown config keys: {', '.join(sorted(map(str, unknown)))}")
    for name, default in CONFIG_DEFAULTS.items():
        kind = int if default is None else type(default)
        if name in config:
            value = config[name]
            if value is None and name == "normal_representatives":
                pass
            elif type(value) not in ((int, float) if kind is float else (int,)):
                parser.error(f"{name} must be {kind.__name__}")
        parser.add_argument(
            "--" + name.replace("_", "-"), type=kind, default=config.get(name, default)
        )
    args = parser.parse_args(argv)
    effective = {name: getattr(args, name) for name in CONFIG_DEFAULTS}
    for name, value in effective.items():
        if value is None:
            continue
        if not np.isfinite(value):
            parser.error(f"{name} must be finite")
        if name in ("pca_variance", "thermal_quantile"):
            if not 0 < value < 1:
                parser.error(f"{name} must be between 0 and 1")
        elif name == "seed":
            if value < 0:
                parser.error("seed must be nonnegative")
        elif name == "fit_samples":
            if value < 2:
                parser.error("fit_samples must be at least 2")
        elif value <= 0:
            parser.error(f"{name} must be positive")
    if min(args.repeat) < 1:
        parser.error("repeat counts must be positive")
    if args.reference is None and args.normal_representatives is not None:
        parser.error("normal_representatives requires --reference")
    args.effective_config = effective
    return args


def main():
    total_start = time.perf_counter()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "effective_config.yaml").write_text(
        yaml.safe_dump(args.effective_config, sort_keys=False), encoding="utf-8"
    )
    torch.set_num_threads(1)
    start = time.perf_counter()
    original = read(args.input, index=0)
    atoms = original.repeat(args.repeat)
    reference = read(args.reference, index=0) if args.reference is not None else None
    if not np.all(atoms.numbers == 23) or (
        reference is not None and not np.all(reference.numbers == 23)
    ):
        raise ValueError("this v15 pipeline requires pure vanadium")
    model, _ = load_spectrum_model(args.model, device="cuda")
    report = {
        "input": str(args.input),
        "config": str(args.config.resolve()),
        "effective_config": args.effective_config,
        "clustering_mode": (
            "reference_free" if reference is None else "reference_calibrated"
        ),
        "model": str(args.model),
        "repeat": list(args.repeat),
        "atoms": len(atoms),
        "core_size_A": args.core_size,
        "halo_A": 12.0,
        "geometry_radius_A": 9.0,
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": time.perf_counter() - start,
    }
    if reference is not None:
        report["reference"] = str(args.reference)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    scalars = model.scalar_indices.cpu().numpy()
    features = np.lib.format.open_memmap(
        args.output / "scalar_features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(atoms), len(scalars)),
    )
    with (args.output / "blocks.jsonl").open("w") as stream:
        for indices, block, stats in iter_chunked_features(
            model, atoms, args.core_size, 12
        ):
            features[indices] = block[:, scalars]
            stream.write(json.dumps(stats) + "\n")
            if stats["block"] % 25 == 0 or stats["block"] + 1 == stats["blocks"]:
                print(
                    json.dumps(
                        {
                            "stage": "encoder",
                            **stats,
                            "elapsed": time.perf_counter() - start,
                        }
                    ),
                    flush=True,
                )
    features.flush()
    report["encoder_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    index = EnvironmentIndex(atoms)
    geometry = geometry_descriptors(index, args.workers)
    distorted = None
    distortion_output = {}
    if reference is not None:
        normal = geometry_descriptors(EnvironmentIndex(reference), args.workers)
        distorted, scores, gate = classify_distortion(
            geometry,
            normal,
            thermal_quantile=args.thermal_quantile,
            threshold_factor=args.threshold_factor,
        )
        report["gate"] = gate
        distortion_output = {"distorted": distorted, "distortion_scores": scores}
    np.save(args.output / "geometry.npy", geometry)
    report["geometry_seconds"] = time.perf_counter() - start
    geometry_log = {"stage": "geometry", "seconds": report["geometry_seconds"]}
    if distorted is not None:
        geometry_log["distorted_atoms"] = int(distorted.sum())
    print(json.dumps(geometry_log), flush=True)
    start = time.perf_counter()
    labels, representatives, counts, clustering = cluster_environments(
        features,
        geometry,
        distorted,
        args.cluster_radius,
        args.representatives_per_cluster,
        args.candidates_per_cluster,
        normal_representatives=args.normal_representatives,
        seed=args.seed,
        fit_samples=args.fit_samples,
        pca_variance=args.pca_variance,
        equivalence_radius=args.equivalence_radius,
    )
    report["clustering_seconds"] = time.perf_counter() - start
    report["clustering"] = clustering
    print(
        json.dumps(
            {
                "stage": "clustering",
                **clustering,
                "seconds": report["clustering_seconds"],
            }
        ),
        flush=True,
    )
    start = time.perf_counter()
    spectra = predict_sites(
        model,
        index,
        features,
        representatives,
        workers=args.workers,
        batch_size=args.prediction_batch_size,
    )
    weights = counts / counts.sum()
    average = weights @ spectra
    k = model.k_grid.cpu().numpy()
    report["representative_seconds"] = time.perf_counter() - start
    np.savez(
        args.output / "clusters.npz",
        labels=labels,
        representatives=representatives,
        representative_masses=counts,
        cluster_counts=clustering["cluster_counts"],
        representative_clusters=clustering["representative_clusters"],
        weights=weights,
        **distortion_output,
    )
    np.savez(
        args.output / "spectra.npz",
        k=k,
        representative_spectra=spectra,
        average=average,
    )
    np.savetxt(
        args.output / "average_chi.dat",
        np.column_stack((k, average)),
        header="k chi_average",
    )
    if args.full_reference:
        truth = np.load(args.full_reference)["spectra"]
        if len(truth) != len(original) or not np.all(original.pbc):
            raise ValueError(
                "full reference must contain all absorbers of the periodic input"
            )
        full_mean = truth.mean(axis=0)
        report["relative_k2chi"] = float(
            np.linalg.norm((average - full_mean) * k**2)
            / np.linalg.norm(full_mean * k**2)
        )
        if distorted is not None:
            selected = distorted[representatives]
            if selected.any():
                defect_mean = np.average(
                    spectra[selected], axis=0, weights=counts[selected]
                )
                full_defect_mean = truth[distorted[: len(original)]].mean(axis=0)
                report["distorted_relative_k2chi"] = float(
                    np.linalg.norm((defect_mean - full_defect_mean) * k**2)
                    / np.linalg.norm(full_defect_mean * k**2)
                )
        report["reference_method"] = (
            "all absorbers of the periodic base cell; all repeated atoms actually encoded and clustered"
        )
    report.update(
        {
            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
            "total_seconds": time.perf_counter() - total_start,
            "state": "complete",
        }
    )
    if sys.platform != "win32":
        import resource

        report["process_peak_RSS_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
