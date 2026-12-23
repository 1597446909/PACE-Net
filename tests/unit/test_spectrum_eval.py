import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pace_net.cli import eval_spectrum


class _Grid:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _Predictor:
    def __init__(self, predictions):
        self.k_grid = _Grid([0.0, 1.0, 2.0])
        self.protocol = {"EXAFS": "2.0"}
        self._predictions = predictions
        self.was_evaluated = False

    def eval(self):
        self.was_evaluated = True
        return self

    def predict(self, atoms, absorber_index):
        assert absorber_index == 0
        return self._predictions[atoms]


def _write_sample(root: Path, sample_id: str, with_label: bool = False) -> Path:
    sample = root / sample_id
    sample.mkdir()
    (sample / "feff.inp").write_text("unused\n", encoding="utf-8")
    if with_label:
        (sample / "chi.dat").write_text("unused\n", encoding="utf-8")
    return sample / "feff.inp"


def test_split_directory_predictions_do_not_overwrite_repeated_ids(tmp_path, monkeypatch):
    for split in ("train", "valid", "test"):
        directory = tmp_path / "inputs" / split
        directory.mkdir(parents=True)
        _write_sample(directory, "struc_1")
    predictions = {split: np.full(3, value) for split, value in
                   (("train", 0.1), ("valid", 0.2), ("test", 0.3))}
    predictor = _Predictor(predictions)
    monkeypatch.setattr(eval_spectrum, "load_spectrum_model",
                        lambda path, device: (predictor, {}))
    monkeypatch.setattr(eval_spectrum, "read_feff",
                        lambda path: SimpleNamespace(atoms=path.parent.parent.name,
                                                     absorber_index=0, protocol=predictor.protocol))
    output = tmp_path / "outputs"
    eval_spectrum.main(["--model", "unused.pt", "--input", str(tmp_path / "inputs"),
                        "--output", str(output)])
    for split, expected in predictions.items():
        np.testing.assert_allclose(np.loadtxt(output / split / "struc_1" / "predicted_chi.dat")[:, 1], expected)


def test_unlabeled_single_prediction_writes_model_grid(tmp_path, monkeypatch):
    input_path = _write_sample(tmp_path, "single")
    predictor = _Predictor({"single": np.array([0.2, -0.1, 0.4])})
    monkeypatch.setattr(
        eval_spectrum,
        "load_spectrum_model",
        lambda path, device: (predictor, {"loss_scales": {"s0": 1.0, "s2": 1.0}}),
    )
    monkeypatch.setattr(
        eval_spectrum,
        "read_feff",
        lambda path: SimpleNamespace(
            atoms=path.parent.name, absorber_index=0, protocol={"EXAFS": "2.0"}
        ),
    )
    monkeypatch.setattr(
        eval_spectrum,
        "read_chi",
        lambda path: pytest.fail("unlabeled prediction must not read chi.dat"),
    )

    output = tmp_path / "prediction.dat"
    assert (
        eval_spectrum.main(
            [
                "--model",
                str(tmp_path / "model.pt"),
                "--input",
                str(input_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    assert predictor.was_evaluated
    np.testing.assert_allclose(
        np.loadtxt(output, comments="#"),
        np.array([[0.0, 0.2], [1.0, -0.1], [2.0, 0.4]]),
    )


def test_batch_evaluation_writes_metrics_and_complex_fourier_comparison(
    tmp_path, monkeypatch
):
    first = _write_sample(tmp_path, "sample_1", with_label=True)
    second = _write_sample(tmp_path, "sample_2", with_label=True)
    predictions = {
        "sample_1": np.array([0.0, 1.0, 2.0]),
        "sample_2": np.array([1.0, 1.0, 1.0]),
    }
    references = {
        "sample_1": np.array([0.0, 0.0, 0.0]),
        "sample_2": np.array([1.0, 2.0, 4.0]),
    }
    predictor = _Predictor(predictions)
    monkeypatch.setattr(
        eval_spectrum,
        "load_spectrum_model",
        lambda path, device: (predictor, {"loss_scales": {"s0": 2.0, "s2": 3.0}}),
    )
    monkeypatch.setattr(
        eval_spectrum,
        "read_feff",
        lambda path: SimpleNamespace(
            atoms=path.parent.name, absorber_index=0, protocol={"EXAFS": "2.0"}
        ),
    )
    monkeypatch.setattr(
        eval_spectrum,
        "read_chi",
        lambda path: (np.array([0.0, 1.0, 2.0]), references[path.parent.name]),
    )

    output = tmp_path / "results"
    assert (
        eval_spectrum.main(
            [
                "--model",
                str(tmp_path / "model.pt"),
                "--input",
                str(tmp_path),
                "--output",
                str(output),
                "--evaluate",
            ]
        )
        == 0
    )

    report = json.loads(
        (output / "evaluation_metrics.json").read_text(encoding="utf-8")
    )
    assert report["fourier_transform"]["window"] == "Hann"
    assert report["fourier_transform"]["k_weight"] == 2
    assert [row["sample_id"] for row in report["samples"]] == ["sample_1", "sample_2"]
    assert report["samples"][0]["rmse_chi"] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert report["samples"][0]["rmse_k2_chi"] == pytest.approx(np.sqrt(65.0 / 3.0))
    assert report["samples"][0]["normalized_loss"] == pytest.approx(
        5.0 / 24.0 + 65.0 / 54.0
    )
    assert report["samples"][0]["fourier_complex_rmse"] > 0.0

    residual = np.concatenate(
        (
            predictions["sample_1"] - references["sample_1"],
            predictions["sample_2"] - references["sample_2"],
        )
    )
    repeated_k = np.tile(predictor.k_grid.numpy(), 2)
    assert report["overall"]["rmse_chi"] == pytest.approx(np.sqrt(np.mean(residual**2)))
    assert report["overall"]["rmse_k2_chi"] == pytest.approx(
        np.sqrt(np.mean((repeated_k**2 * residual) ** 2))
    )
    for sample_id in (first.parent.name, second.parent.name):
        assert (output / sample_id / "predicted_chi.dat").is_file()
        assert (output / sample_id / "chi_comparison.png").is_file()
        assert (output / sample_id / "fourier_comparison.png").is_file()


def test_weighted_r_checkpoint_evaluation_reports_its_training_objective(
    tmp_path, monkeypatch
):
    input_path = _write_sample(tmp_path, "single", with_label=True)
    predictor = _Predictor({"single": np.array([0.2, 1.0, -0.5])})
    reference = np.array([0.1, -0.5, 0.3])
    loss_config = {
        "kind": "weighted_r",
        "r_min": 0.0,
        "r_max": 6.0,
        "r_step": 0.05,
        "r_half_weight": 2.0,
        "r_weight": 0.9,
    }
    metadata = {"loss": loss_config, "loss_scales": {"s0": 2.0, "s2": 3.0, "s_r": 0.4}}
    monkeypatch.setattr(
        eval_spectrum, "load_spectrum_model", lambda path, device: (predictor, metadata)
    )
    monkeypatch.setattr(
        eval_spectrum,
        "read_feff",
        lambda path: SimpleNamespace(
            atoms="single", absorber_index=0, protocol=predictor.protocol
        ),
    )
    monkeypatch.setattr(
        eval_spectrum, "read_chi", lambda path: (predictor.k_grid.numpy(), reference)
    )
    output = tmp_path / "results"
    eval_spectrum.main(
        [
            "--model",
            str(tmp_path / "model.pt"),
            "--input",
            str(input_path),
            "--output",
            str(output),
            "--evaluate",
        ]
    )
    report = json.loads(
        (output / "evaluation_metrics.json").read_text(encoding="utf-8")
    )
    r_grid = np.linspace(0.0, 6.0, 121)
    residual = predictor._predictions["single"] - reference
    transformed = eval_spectrum.fourier_transform(
        predictor.k_grid.numpy(), residual, r_grid=r_grid
    )
    weights = 2.0 ** (-r_grid / 2.0)
    expected_r = np.sum(weights * np.abs(transformed) ** 2) / (weights.sum() * 0.4**2)
    expected_k = 0.5 * np.mean((residual / 2.0) ** 2) + 0.5 * np.mean(
        (residual * predictor.k_grid.numpy() ** 2 / 3.0) ** 2
    )
    assert report["loss"] == loss_config
    assert report["loss_scales"]["s_r"] == 0.4
    assert report["fourier_transform"]["n_r"] == 121
    for row in (report["samples"][0], report["overall"]):
        assert row["r_loss"] == pytest.approx(expected_r)
        assert row["spectrum_loss"] == pytest.approx(expected_k)
        assert row["normalized_loss"] == pytest.approx(
            0.9 * expected_r + 0.1 * expected_k
        )
