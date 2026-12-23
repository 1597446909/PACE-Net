"""Configuration and reference-optional environment clustering behavior."""

import numpy as np
import pytest
import yaml
from ase.build import bulk

from pace_net.modules.environment_clustering import (
    classify_distortion,
    cluster_environments,
    geometry_descriptors,
)
from pace_net.modules.environment_spectrum import EnvironmentIndex
from scripts.eval_environment_spectrum import CONFIG_DEFAULTS, parse_args


def test_default_config():
    args = parse_args(["--input", "frame.xyz", "--output", "result"])
    assert args.effective_config == CONFIG_DEFAULTS
    assert args.reference is None


def test_partial_config_and_cli_precedence(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("cluster_radius: 0.4\nfit_samples: 73\nprediction_batch_size: 7\n")
    args = parse_args(
        [
            "--input",
            "frame.xyz",
            "--output",
            "result",
            "--config",
            str(path),
            "--cluster-radius",
            "0.6",
        ]
    )
    assert args.cluster_radius == 0.6
    assert args.fit_samples == 73
    assert args.prediction_batch_size == 7
    assert args.representatives_per_cluster == 128


@pytest.mark.parametrize(
    "values",
    [
        {"unknown": 2},
        {"fit_samples": 2.5},
        {"workers": True},
        {"cluster_radius": "0.4"},
        {"pca_variance": 1.0},
        {"thermal_quantile": 0},
        {"workers": 0},
        {"prediction_batch_size": -1},
        {"fit_samples": 1},
        {"seed": -1},
        {"equivalence_radius": float("nan")},
        {"threshold_factor": None},
        {"normal_representatives": 32},
    ],
)
def test_invalid_config_fails(tmp_path, values):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(SystemExit):
        parse_args(
            ["--input", "frame.xyz", "--output", "result", "--config", str(path)]
        )


def test_normal_representatives_with_reference():
    args = parse_args(
        [
            "--input",
            "frame.xyz",
            "--output",
            "result",
            "--reference",
            "normal.xyz",
            "--normal-representatives",
            "32",
        ]
    )
    assert args.normal_representatives == 32


def test_distinct_environments_and_population_weights():
    rng = np.random.default_rng(20)
    populations = [80, 120, 160]
    centers = rng.normal(size=(3, 8)) * 5
    features = np.concatenate(
        [
            center + rng.normal(0, 0.01, (n, 8))
            for n, center in zip(populations, centers)
        ]
    )
    geometry = np.ones((len(features), 20))
    labels, reps, masses, report = cluster_environments(features, geometry, radius=0.2)
    assert report["clusters"] == 3
    assert len(reps) < len(features)
    assert np.all((reps >= 0) & (reps < len(features)))
    assert np.all(masses >= 0)
    np.testing.assert_allclose(masses.sum(), len(features))
    np.testing.assert_allclose((masses / masses.sum()).sum(), 1)
    boundaries = np.r_[0, np.cumsum(populations)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        assert len(np.unique(labels[start:stop])) == 1
        code = labels[start]
        np.testing.assert_allclose(masses[labels[reps] == code].sum(), stop - start)
    assert "distorted_atoms" not in report and "normal_clusters" not in report


def test_sampling_pca_and_equivalence_parameters_affect_computation():
    rng = np.random.default_rng(21)
    features = rng.normal(size=(400, 16))
    geometry = rng.normal(size=(400, 20))
    _, _, _, reduced = cluster_environments(
        features,
        geometry,
        fit_samples=73,
        pca_variance=0.5,
        radius=100,
    )
    _, reps, _, full = cluster_environments(
        features,
        geometry,
        fit_samples=73,
        pca_variance=0.995,
        radius=100,
    )
    _, equivalent, _, _ = cluster_environments(
        features,
        geometry,
        fit_samples=73,
        radius=100,
        equivalence_radius=100,
    )
    assert reduced["sample_atoms"] == full["sample_atoms"] == 73
    assert reduced["pca_dimensions"] < full["pca_dimensions"]
    assert len(reps) > 1 and len(equivalent) == 1


def test_reference_threshold_parameters_affect_scores():
    atoms = bulk("V", "bcc", a=2.985, cubic=True).repeat((4, 4, 4))
    atoms.positions += np.random.default_rng(22).normal(0, 0.025, atoms.positions.shape)
    geometry = geometry_descriptors(EnvironmentIndex(atoms), workers=1)
    _, score, gate = classify_distortion(geometry, geometry)
    _, wider, _ = classify_distortion(geometry, geometry, threshold_factor=2.8)
    _, _, lower = classify_distortion(geometry, geometry, thermal_quantile=0.9)
    np.testing.assert_allclose(wider, score / 2)
    assert np.all(np.array(lower["distortion_limits"]) <= gate["distortion_limits"])
    assert np.any(np.array(lower["distortion_limits"]) < gate["distortion_limits"])
