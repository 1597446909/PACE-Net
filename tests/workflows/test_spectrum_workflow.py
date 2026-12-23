"""Small real-MACE training, checkpoint, and label-free prediction workflow."""

import json

import numpy as np
import pytest
import torch
from mace import modules
from e3nn import o3
from pace_net.cli.run_train_spectrum import read_splits, run_training
from pace_net.modules.spectrum import load_spectrum_model


@pytest.fixture(name="spectrum_training")
def fixture_spectrum_training(tmp_path):
    old_dtype, old_threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(11)
    backbone = modules.ScaleShiftMACE(
        r_max=3.0,
        num_bessel=3,
        num_polynomial_cutoff=5,
        max_ell=1,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("4x0e + 4x1o"),
        MLP_irreps=o3.Irreps("4x0e"),
        gate=torch.nn.functional.silu,
        atomic_energies=np.zeros(2),
        avg_num_neighbors=2.0,
        atomic_numbers=[1, 8],
        correlation=2,
        radial_type="bessel",
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    )
    foundation = tmp_path / "foundation.model"
    torch.save(backbone, foundation)
    root = tmp_path / "data"
    root.mkdir()
    k_grid = np.linspace(0, 3, 7)
    for index in range(1, 31):
        sample = root / f"struc_{index}"
        sample.mkdir()
        # Oxygen is the absorber in the second row; hydrogen is a different potential.
        (sample / "feff.inp").write_text(
            "EDGE K\nS02 1.0\nPOTENTIALS\n0 8 O\n1 1 H\nATOMS\n"
            f"{0.9 + index * 0.001} 0 0 1 H\n0 0 0 0 O\n0 1 0 1 H\nEND\n",
            encoding="utf-8",
        )
        amplitude = 0.1 if index <= 24 else 0.11
        np.savetxt(
            sample / "chi.dat", np.column_stack((k_grid, np.sin(k_grid) * amplitude))
        )
    config = {
        "data_root": str(root),
        "split": {"kind": "debug"},
        "foundation_model": str(foundation),
        "seed": 11,
        "dtype": "float32",
        "device": "cpu",
        "graph_batch_size": 2,
        "feature_batch_size": 32,
        "hidden_sizes": [16],
        "head_lr": 0.02,
        "finetune_head_lr": 0.0001,
        "encoder_lr": 0.00001,
        "weight_decay": 0.0,
        "epochs": 120,
        "patience": 120,
        "min_delta": 0.0,
        "loss": {"kind": "weighted_r"},
    }
    yield config, root, tmp_path
    torch.set_default_dtype(old_dtype)
    torch.set_num_threads(old_threads)


def test_spectrum_training_and_unlabelled_inference(spectrum_training):
    from pace_net.cli.eval_spectrum import main as predict_main

    config, root, output_root = spectrum_training
    frozen = output_root / "frozen"
    report = run_training(config, "frozen", frozen)
    assert report["final_train_loss"] < report["initial_train_loss"] / 100
    history = json.loads((frozen / "history.json").read_text())
    assert report["best_validation_loss"] == min(
        row["validation_loss"] for row in history
    )
    saved_splits = json.loads((frozen / "splits.json").read_text())
    assert saved_splits["train"] == [f"struc_{i}" for i in range(1, 25)]
    assert saved_splits["validation"] == ["struc_25", "struc_26", "struc_27"]
    assert saved_splits["test"] == ["struc_28", "struc_29", "struc_30"]
    assert (frozen / "features.pt").is_file()
    assert (frozen / "loss.png").is_file()
    model, metadata = load_spectrum_model(frozen / "best.pt")
    k_grid = model.k_grid.numpy()
    chi = np.loadtxt(root / "struc_1" / "chi.dat")[:, 1]
    assert metadata["loss_scales"]["s0"] == pytest.approx(np.sqrt(np.mean(chi**2)))
    assert metadata["loss_scales"]["s2"] == pytest.approx(
        np.sqrt(np.mean((chi * k_grid**2) ** 2))
    )
    finetune_config = {**config, "epochs": 1}
    finetuned = output_root / "finetuned"
    run_training(finetune_config, "full", finetuned, frozen / "best.pt")
    assert not (finetuned / "features.pt").exists()

    unlabeled = output_root / "unlabeled"
    unlabeled.mkdir()
    (unlabeled / "feff.inp").write_text((root / "struc_1" / "feff.inp").read_text())
    destination = output_root / "prediction" / "predicted_chi.dat"
    predict_main(
        [
            "--model",
            str(frozen / "best.pt"),
            "--input",
            str(unlabeled / "feff.inp"),
            "--output",
            str(destination),
        ]
    )
    prediction = np.loadtxt(destination)
    assert prediction.shape == (7, 2)
    np.testing.assert_allclose(prediction[:, 0], k_grid)
    assert not (unlabeled / "chi.dat").exists()


def test_weighted_r_config_selects_checkpoints_by_r_loss(spectrum_training):
    config, _, output_root = spectrum_training
    output = output_root / "weighted_r"
    report = run_training(
        {
            **config,
            "epochs": 2,
            "patience": 2,
            "loss": {"kind": "weighted_r"},
        },
        "frozen",
        output,
    )
    history = json.loads((output / "history.json").read_text())
    assert report["selection_metric"] == "validation_r_loss"
    assert report["best_selection_value"] == pytest.approx(
        min(row["validation_r_loss"] for row in history)
    )
    model, metadata = load_spectrum_model(output / "best.pt")
    assert metadata["loss"] == {
        "kind": "weighted_r",
        "r_min": 0.0,
        "r_max": 10.0,
        "r_step": 0.01,
        "r_half_weight": 2.0,
        "r_weight": 0.9,
    }
    assert metadata["selection_metric"] == "validation_r_loss"
    assert metadata["loss_scales"]["s_r"] > 0
    assert model.k_grid.numel() == 7


def test_far_training_defers_test_labels(spectrum_training):
    config, root, output_root = spectrum_training
    for index in (28, 29, 30):
        (root / f"struc_{index}" / "chi.dat").unlink()
    output = output_root / "far_training"
    fixed_ids = output_root / "fixed_ids.json"
    fixed_ids.write_text(
        json.dumps({"sample_ids": ["struc_1", "struc_2", "struc_3"]})
    )
    report = run_training(
        {
            **config,
            "epochs": 1,
            "patience": 1,
            "selection_metric": "validation_long_range",
            "defer_test": True,
            "fixed_tail_samples": str(fixed_ids),
            "loss": {"kind": "weighted_r", "far_training": True},
        },
        "frozen",
        output,
    )
    assert report["test_deferred"]
    assert set(report["splits"]) == {"train", "validation"}
    assert report["loss"]["far_weight"] > 0
    assert report["loss_scales"]["far_5_7"] > 0
    assert report["loss_scales"]["far_7_9"] > 0
    fixed = json.loads((output / "fixed_tail_samples.json").read_text())
    assert fixed["selection"] == "fixed external sample IDs"
    history = json.loads((output / "history.json").read_text())
    assert history[0]["train_loss"] == pytest.approx(2 * history[0]["train_old_loss"])
    with np.load(output / "predictions.npz") as predictions:
        assert "test_prediction" not in predictions

def test_v15_training_cache_checkpoint_and_resume(spectrum_training):
    from pace_net.data.spectrum import SpectrumDataset
    from pace_net.modules.spectrum_path import PathPhaseResidual
    from pace_net.modules.spectrum_path_vertex import PathVertexKernel
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.dataloader import DataLoader as GraphLoader

    config, root, output_root = spectrum_training
    settings = {
        **config, "epochs": 1, "patience": 1, "head_lr": 1e-4,
        "selection_metric": "validation_long_range", "defer_test": True,
        "loss": {"kind": "weighted_r", "far_training": True},
        "shared_kernel": {
            "num_radial": 4, "num_k": 4, "r_max": 3.0,
            "environment_hidden_size": 64, "environment_geometry_frequencies": 2,
            "environment_path_frequencies": 2,
        },
        "environment_correction_only": True,
    }
    initial = output_root / "s1"
    initial_report = run_training(settings, "frozen", initial)
    model, _ = load_spectrum_model(initial / "best.pt")
    cache = torch.load(initial / "features.pt", weights_only=False)
    ids = cache["sample_ids"]
    phase = PathPhaseResidual(model.k_grid, [], [], weighting="per_leg", absorber_angle=True)
    vertex = PathVertexKernel(model.k_grid, torch.ones(64))
    phase_features, moments = {}, {}
    for split, sample_ids in ids.items():
        dataset = SpectrumDataset(
            root, AtomicNumberTable([1, 8]), 3.0, dtype=torch.float32,
            sample_ids=sample_ids, require_targets=False,
            expected_k_grid=model.k_grid.numpy(),
        )
        batches = list(GraphLoader(dataset, batch_size=4))
        phase_features[split] = torch.cat([phase.encode(batch.to_dict()) for batch in batches])
        moments[split] = torch.cat([vertex.encode(batch.to_dict()) for batch in batches])
    basis_file = output_root / "basis.npz"
    phase_scales = output_root / "phase_scales.npz"
    condition_file = output_root / "condition.npz"
    vertex_scales = output_root / "vertex_scales.npz"
    phase_cache = output_root / "phase_cache.pt"
    vertex_cache = output_root / "vertex_moments.pt"
    np.savez(basis_file, basis=np.eye(model.k_grid.numel(), dtype=np.float32))
    np.savez(phase_scales, active=np.arange(2560), scales=np.ones(2560))
    gate_weight = np.zeros((2, 64), dtype=np.float32)
    gate_weight[:, :2] = np.eye(2)
    np.savez(condition_file, gate_weight=gate_weight, gate_bias=np.zeros(2),
             active=np.arange(5120), scales=np.ones(5120))
    np.savez(vertex_scales, scales=np.ones(64))
    torch.save({"sample_ids": ids, "phase_features": phase_features}, phase_cache)
    torch.save({"sample_ids": ids, "moments": moments}, vertex_cache)
    settings.update(
        shared_kernel=model.shared_kernel_config, environment_correction_only=False,
        frozen_feature_cache=str(initial / "features.pt"),
        loss={"kind": "weighted_r", "far_training": True,
              "far_weight": initial_report["loss"]["far_weight"]},
        residual_head={"kind": "all", "hidden_size": 64, "basis_file": str(basis_file)},
        path_phase={"kind": "conditional_rank2_leg_propagation_absorber_angle",
                    "weighting": "per_leg", "absorber_angle": True,
                    "scales_file": str(phase_scales), "condition_file": str(condition_file)},
        path_phase_cache=str(phase_cache),
        path_kernel={"kind": "shared_vertex_product", "scales_file": str(vertex_scales),
                     "cache_file": str(vertex_cache)},
    )
    stage1 = output_root / "v15_stage1"
    report = run_training(settings, "frozen", stage1, initial / "best.pt")
    restored, _ = load_spectrum_model(stage1 / "best.pt")
    assert report["test_deferred"]
    assert set(report["splits"]) == {"train", "validation"}
    assert restored.path_phase.num_shapes == 5
    assert restored.path_phase.gate.weight.shape == (2, 64)
    assert restored.path_kernel_config["kind"] == "shared_vertex_product"
    assert restored.path_kernel.coefficients.numel() + restored.path_kernel.vertex.numel() == 256
    with torch.no_grad():
        cached = restored.readout_cached(
            *[cache[key]["train"][:1] for key in
              ("features", "geometry_features", "kernel_features", "environment_features")],
            phase_features["train"][:1], moments["train"][:1],
        )
        dataset = SpectrumDataset(root, AtomicNumberTable([1, 8]), 3.0,
                                  sample_ids=ids["train"][:1], require_targets=False,
                                  expected_k_grid=model.k_grid.numpy())
        direct = restored(next(iter(GraphLoader(dataset, batch_size=1))).to_dict())
        torch.testing.assert_close(cached, direct, rtol=2e-4, atol=3e-5)
    with np.load(stage1 / "predictions.npz") as predictions:
        assert "test_prediction" not in predictions
    stage2 = output_root / "v15_stage2"
    resumed = run_training({**settings, "head_lr": 1e-5}, "frozen", stage2, stage1 / "best.pt")
    assert resumed["initial_validation_loss"] == pytest.approx(report["best_validation_loss"])
    assert resumed["trainable_parameters"] == report["trainable_parameters"]


@pytest.mark.parametrize("mode", ["frozen", "full"])
def test_accumulation_matches_graph_weighted_large_batches(
    spectrum_training, monkeypatch, mode
):
    config, _, output_root = spectrum_training
    config = {**config, "epochs": 1, "dtype": "float64"}
    recorded = []

    class RecordingSGD(torch.optim.SGD):
        def step(self, closure=None):
            recorded.append(
                [
                    parameter.grad.detach().clone()
                    for group in self.param_groups
                    for parameter in group["params"]
                    if parameter.grad is not None
                ]
            )
            return super().step(closure)

    monkeypatch.setattr(torch.optim, "AdamW", RecordingSGD)
    # The 24 training graphs form optimizer groups of 15 and 9. The latter
    # contains a short microbatch and fewer than three accumulation steps.
    for batch_size, accumulation_steps in ((15, 1), (5, 3)):
        output = output_root / f"{mode}_{batch_size}"
        report = run_training(
            {
                **config,
                "graph_batch_size": batch_size,
                "feature_batch_size": batch_size,
                "accumulation_steps": accumulation_steps,
            },
            mode,
            output,
        )
        assert report["encoder_mode"] == mode
        assert report["accumulation_steps"] == accumulation_steps
        model, metadata = load_spectrum_model(output / "best.pt")
        assert model.encoder_mode == mode
        assert metadata["accumulation_steps"] == accumulation_steps
        with np.load(output / "predictions.npz") as predictions:
            assert predictions["train_prediction"].shape == (24, 7)
            assert predictions["validation_sample_ids"].tolist() == [
                "struc_25",
                "struc_26",
                "struc_27",
            ]
            np.testing.assert_array_equal(predictions["k_grid"], model.k_grid.numpy())
            residual = predictions["test_prediction"] - predictions["test_reference"]
            assert np.sqrt(np.mean(residual**2)) == pytest.approx(
                report["splits"]["test"]["model"]["rmse_chi"]
            )
    assert len(recorded) == 4
    for large_batch, accumulated in zip(recorded[:2], recorded[2:]):
        assert len(large_batch) == len(accumulated)
        for expected, actual in zip(large_batch, accumulated):
            torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)


def test_directory_splits_keep_independent_ids_and_exclude_unpaired_inputs(tmp_path):
    for split in ("train", "valid", "test"):
        sample = tmp_path / split / "struc_1"
        sample.mkdir(parents=True)
        (sample / "feff.inp").touch()
        (sample / "chi.dat").touch()
    unpaired = tmp_path / "train" / "struc_2"
    unpaired.mkdir()
    (unpaired / "feff.inp").touch()
    assert read_splits(tmp_path, {"kind": "directories"}) == {
        "train": ["train/struc_1"],
        "validation": ["valid/struc_1"],
        "test": ["test/struc_1"],
    }


def test_manifest_rejects_group_leakage_and_preserves_explicit_split(tmp_path):
    records = [
        {"sample_id": "a", "group_id": "parent_1", "split": "train"},
        {"sample_id": "b", "group_id": "parent_2", "split": "validation"},
        {"sample_id": "c", "group_id": "parent_3", "split": "test"},
    ]
    (tmp_path / "unlisted").mkdir()
    (tmp_path / "unlisted" / "feff.inp").touch()
    for record in records:
        sample = tmp_path / record["sample_id"]
        sample.mkdir()
        (sample / "feff.inp").touch()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(record) for record in records))
    config = {"kind": "manifest", "manifest": str(manifest)}
    assert read_splits(tmp_path, config) == {
        "train": ["a"],
        "validation": ["b"],
        "test": ["c"],
    }
    records[1]["group_id"] = "parent_1"
    manifest.write_text("\n".join(json.dumps(record) for record in records))
    with pytest.raises(ValueError, match="leaks across splits"):
        read_splits(tmp_path, config)


def test_finetuning_can_convert_float32_checkpoint_to_float64(spectrum_training):
    config, root, output_root = spectrum_training
    for spectrum_path in root.glob("struc_*/chi.dat"):
        spectrum = np.loadtxt(spectrum_path)
        spectrum[:, 0] *= 0.1  # Include 0.05, which float32 cannot represent exactly.
        np.savetxt(spectrum_path, spectrum)
    config = {**config, "epochs": 1}
    frozen = output_root / "frozen"
    run_training(config, "frozen", frozen)
    finetuned = output_root / "finetuned"
    run_training(
        {**config, "dtype": "float64"},
        "full",
        finetuned,
        frozen / "best.pt",
    )
    model, _ = load_spectrum_model(finetuned / "best.pt")
    assert next(model.parameters()).dtype == torch.float64
    label_grid = torch.from_numpy(np.loadtxt(root / "struc_1" / "chi.dat")[:, 0])
    torch.testing.assert_close(model.k_grid, label_grid, rtol=0, atol=0)
    resumed = output_root / "resumed"
    run_training(
        {**config, "dtype": "float64"},
        "full",
        resumed,
        finetuned / "best.pt",
    )
    resumed_model, _ = load_spectrum_model(resumed / "best.pt")
    torch.testing.assert_close(resumed_model.k_grid, label_grid, rtol=0, atol=0)
