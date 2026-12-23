"""Train an absorber-site spectrum head with a frozen or fine-tuned MACE encoder."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, Subset, TensorDataset

from pace_net.data.spectrum import SpectrumDataset, _natural_name_key, read_chi
from pace_net.modules.spectrum import (
    AtomicSpectrumMACE,
    WeightedRSpectrumLoss,
    load_foundation,
    load_spectrum_model,
    save_spectrum_model,
)
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric.dataloader import DataLoader as GraphLoader


def read_splits(root, split_config):
    """Validate the external split boundary; never infer provenance from IDs."""
    root = Path(root)
    if split_config["kind"] == "directories":
        splits = {}
        for name, directory in (("train", "train"), ("validation", "valid"), ("test", "test")):
            inputs = sorted((root / directory).glob("struc_*/feff.inp"), key=lambda p: _natural_name_key(p.parent))
            samples = [p.parent.relative_to(root).as_posix() for p in inputs if p.with_name("chi.dat").is_file()]
            if not samples:
                raise ValueError(f"{root / directory}: no paired feff.inp and chi.dat samples")
            splits[name] = samples
            print(f"{name}: {len(samples)} paired samples, {len(inputs) - len(samples)} inputs without chi.dat excluded", flush=True)
        return splits
    available = {
        p.name for p in root.iterdir() if p.is_dir() and (p / "feff.inp").is_file()
    }
    if split_config["kind"] == "debug":
        expected = [f"struc_{i}" for i in range(1, 31)]
        if available != set(expected):
            raise ValueError("debug split requires exactly struc_1 through struc_30")
        return {
            "train": expected[:24],
            "validation": expected[24:27],
            "test": expected[27:],
        }
    if split_config["kind"] != "manifest":
        raise ValueError("split.kind must be directories, debug or manifest")
    if not split_config.get("manifest"):
        raise ValueError("formal training requires a JSONL source-group manifest")
    splits = {"train": [], "validation": [], "test": []}
    groups, seen = {}, set()
    with Path(split_config["manifest"]).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            sample, group, split = (
                record[key] for key in ("sample_id", "group_id", "split")
            )
            if not isinstance(sample, str) or sample not in available:
                raise ValueError(
                    f"manifest line {line_number}: unknown sample_id {sample!r}"
                )
            if sample in seen:
                raise ValueError(
                    f"manifest line {line_number}: duplicate sample_id {sample!r}"
                )
            if not isinstance(group, str) or not group.strip() or split not in splits:
                raise ValueError(
                    f"manifest line {line_number}: invalid group_id or split"
                )
            if group in groups and groups[group] != split:
                raise ValueError(f"source group {group!r} leaks across splits")
            seen.add(sample)
            groups[group] = split
            splits[split].append(sample)
    if any(not values for values in splits.values()):
        raise ValueError(
            "manifest must contain nonempty train, validation and test splits"
        )
    return splits


def spectrum_metrics(prediction, target, k_grid, loss):
    residual = prediction - target
    metrics = {
        "rmse_chi": float(residual.square().mean().sqrt()),
        "rmse_k2_chi": float((residual * k_grid.square()).square().mean().sqrt()),
        "normalized_loss": float(loss(prediction, target)),
    }
    if isinstance(loss, WeightedRSpectrumLoss):
        components = loss.components(prediction, target)
        metrics.update(
            r_loss=float(components["r_loss"]),
            spectrum_loss=float(components["spectrum_loss"]),
        )
        if "far_loss" in components:
            metrics.update(
                old_loss=float(components["old_loss"]),
                far_loss=float(components["far_loss"]),
                weighted_far_loss=float(components["weighted_far_loss"]),
            )
    return metrics


def relative_r_band_errors(prediction, target, loss):
    """Complex Fourier error divided by reference power over each whole band."""
    error = prediction - target
    error_power = (error @ loss.real_transform).square() + (
        error @ loss.imag_transform
    ).square()
    target_power = (target @ loss.real_transform).square() + (
        target @ loss.imag_transform
    ).square()
    bands = {}
    for low, high in ((0, 3), (3, 5), (5, 7), (7, 9)):
        selected = (loss.r_grid >= low) & (loss.r_grid < high)
        bands[f"{low}-{high}"] = float(
            (error_power[:, selected].sum() / target_power[:, selected].sum()).sqrt()
        )
    return bands


def run_training(config, encoder_mode, output, init_checkpoint=None):
    """Run training and return metrics for the best validation checkpoint."""
    run_started = time.perf_counter()
    if encoder_mode not in ("frozen", "full"):
        raise ValueError("encoder_mode must be frozen or full")
    if config.get("shared_kernel") is not None and encoder_mode != "frozen":
        raise ValueError("shared_kernel training requires encoder-mode frozen")
    if config.get("residual_head") is not None and encoder_mode != "frozen":
        raise ValueError("residual_head training requires encoder-mode frozen")
    if config.get("path_phase") is not None and encoder_mode != "frozen":
        raise ValueError("path_phase training requires encoder-mode frozen")
    if config.get("path_kernel") is not None and encoder_mode != "frozen":
        raise ValueError("path_kernel training requires encoder-mode frozen")
    if not config.get("data_root"):
        raise ValueError("set data_root to the actual dataset directory")
    if config["dtype"] not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    for name in ("epochs", "patience", "graph_batch_size", "feature_batch_size"):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    accumulation_steps = config.get("accumulation_steps", 1)
    if not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if config.get("min_delta", 0.0) < 0:
        raise ValueError("min_delta must be nonnegative")
    long_range_selection = config.get("selection_metric") == "validation_long_range"
    defer_test = config.get("defer_test", False)
    loss_config = config.get("loss")
    if loss_config is None:
        loss_config = {"kind": "weighted_r"}
    if loss_config == "weighted_r":
        loss_config = {"kind": "weighted_r"}
    if not isinstance(loss_config, dict) or loss_config.get("kind") != "weighted_r":
        raise ValueError("loss.kind must be weighted_r")
    loss_parameters = {"kind": "weighted_r"}
    for name, default in (
        ("r_min", 0.0), ("r_max", 10.0), ("r_step", 0.01),
        ("r_weight", 0.9), ("r_half_weight", 2.0),
    ):
        loss_parameters[name] = float(loss_config.get(name, default))
    if loss_config.get("far_training", False):
        if not long_range_selection:
            raise ValueError("far_training requires validation_long_range selection")
        loss_parameters["far_training"] = True
        if "far_weight" in loss_config:
            loss_parameters["far_weight"] = float(loss_config["far_weight"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    dtype = getattr(torch, config["dtype"])
    torch.set_default_dtype(dtype)
    device = torch.device(config["device"])
    splits = read_splits(config["data_root"], config["split"])
    if "training_samples" in config:
        count = config["training_samples"]
        if (
            config["split"]["kind"] != "debug"
            or not isinstance(count, int)
            or not 2 <= count <= 4
        ):
            raise ValueError(
                "training_samples is a 2–4 sample debug-only fitting diagnostic"
            )
        splits["train"] = splits["train"][:count]
    initial_metadata = None
    if init_checkpoint is not None:
        model, initial_metadata = load_spectrum_model(init_checkpoint, device=device)
        backbone = model.backbone
        if initial_metadata["splits"] != splits:
            raise ValueError("initial checkpoint and requested training splits differ")
        if model.shared_kernel is not None and encoder_mode != "frozen":
            raise ValueError("shared_kernel training requires encoder-mode frozen")
    else:
        backbone = load_foundation(
            config["foundation_model"], device=device, dtype=dtype
        )
    active_split_names = tuple(
        name for name in splits if not (defer_test and name == "test")
    )
    sample_ids = [sample for name in active_split_names for sample in splits[name]]
    dataset = SpectrumDataset(
        root=config["data_root"],
        atomic_numbers=AtomicNumberTable(
            backbone.atomic_numbers.detach().cpu().tolist()
        ),
        cutoff=float(backbone.r_max),
        dtype=dtype,
        sample_ids=sample_ids,
        expected_protocol=(
            model.protocol if init_checkpoint is not None else config.get("protocol")
        ),
        expected_k_grid=(
            model.k_grid.detach().cpu().numpy() if init_checkpoint is not None else None
        ),
    )
    if init_checkpoint is None:
        model = AtomicSpectrumMACE(
            backbone,
            dataset.k_grid,
            hidden_sizes=tuple(config["hidden_sizes"]),
            protocol=dataset.protocol,
            cluster_radius=config.get("cluster_radius"),
        ).to(device=device, dtype=dtype)
    else:
        # Validate against the checkpoint's original precision before changing
        # dtype. Keep the validated label grid's precision for future resumes.
        model.to(dtype=dtype)
        label_grid, _ = read_chi(Path(config["data_root"]) / sample_ids[0] / "chi.dat")
        model.k_grid = torch.as_tensor(label_grid, device=device, dtype=dtype)
    if "geometry_branch" in config:
        model.configure_geometry_branch(config["geometry_branch"])
    if "shared_kernel" in config:
        kernel_config = config["shared_kernel"]
        if kernel_config is not None:
            kernel_config = dict(kernel_config)
            if "atomic_numbers" not in kernel_config:
                present = (
                    torch.cat(
                        [
                            dataset[i].node_attrs.argmax(dim=-1)
                            for i in range(len(splits["train"]))
                        ]
                    )
                    .unique()
                    .tolist()
                )
                kernel_config["atomic_numbers"] = [
                    int(backbone.atomic_numbers[i]) for i in present
                ]
        model.configure_shared_kernel(kernel_config)
    model.set_encoder_mode(encoder_mode)
    if config.get("environment_correction_only", False):
        if (
            model.shared_kernel is None
            or model.shared_kernel.environment_readout is None
            or encoder_mode != "frozen"
        ):
            raise ValueError(
                "environment_correction_only requires an environment-corrected "
                "shared kernel and frozen encoder"
            )
        model.readout.requires_grad_(False)
        if model.geometry_branch is not None:
            model.geometry_branch.requires_grad_(False)
        model.shared_kernel.coefficients.requires_grad_(False)
    config = {
        **config,
        "geometry_branch": model.geometry_config,
        "shared_kernel": model.shared_kernel_config,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (output / "config.yml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if config["split"]["kind"] == "manifest":
        (output / "manifest.jsonl").write_text(
            Path(config["split"]["manifest"]).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    indices = {sample: index for index, sample in enumerate(dataset.sample_ids)}
    subsets = {
        name: Subset(dataset, [indices[sample] for sample in names])
        for name, names in splits.items()
        if name in active_split_names
    }
    targets, features, geometry_features, kernel_features, environment_features = {}, {}, {}, {}, {}
    model.eval()
    if config.get("frozen_feature_cache") is not None:
        if encoder_mode != "frozen":
            raise ValueError("frozen_feature_cache requires frozen encoder mode")
        cached = torch.load(config["frozen_feature_cache"], weights_only=False)
        if cached["sample_ids"] != {
            name: splits[name] for name in active_split_names
        }:
            raise ValueError("frozen feature cache sample IDs differ from this split")
        targets = cached["targets"]
        features = cached["features"]
        geometry_features = cached["geometry_features"]
        kernel_features = cached["kernel_features"]
        environment_features = cached["environment_features"]
    else:
        with torch.no_grad():
            for name, subset in subsets.items():
                labels, encoded, geometry, kernels, environments = [], [], [], [], []
                for graph in GraphLoader(
                    subset, batch_size=config["graph_batch_size"], shuffle=False
                ):
                    labels.append(graph.chi.cpu())
                    if encoder_mode == "frozen":
                        h, g, kernel, environment = model.encode_readout_inputs(
                            graph.to(device).to_dict()
                        )
                        encoded.append(h.cpu())
                        geometry.append(g.cpu())
                        kernels.append(kernel.cpu())
                        environments.append(environment.cpu())
                targets[name] = torch.cat(labels)
                if encoder_mode == "frozen":
                    features[name] = torch.cat(encoded)
                    geometry_features[name] = torch.cat(geometry)
                    kernel_features[name] = torch.cat(kernels)
                    environment_features[name] = torch.cat(environments)
    if (
        model.shared_kernel is not None
        and model.shared_kernel.path_frequencies is not None
        and model.shared_kernel_config["environment_path_scales"] is None
    ):
        path_count = 2 * 4 * (1 + 2 * model.shared_kernel.path_frequencies)
        path_rms = environment_features["train"][:, -path_count:].square().mean(dim=0).sqrt()
        path_indices = torch.nonzero(path_rms > 0).flatten()
        path_scales = path_rms[path_indices]
        model.shared_kernel.finalize_environment_paths(
            path_indices.tolist(), path_scales.tolist()
        )
        model.shared_kernel_config["environment_path_indices"] = path_indices.tolist()
        model.shared_kernel_config["environment_path_scales"] = path_scales.tolist()
        for name, environment in environment_features.items():
            environment_features[name] = torch.cat(
                (
                    environment[:, :-path_count],
                    environment[:, -path_count:][:, path_indices] / path_scales,
                ),
                dim=-1,
            )
        (output / "config.yml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
    k_grid = model.k_grid.detach().cpu()
    scales = {
        "s0": float(targets["train"].square().mean().sqrt()),
        "s2": float((targets["train"] * k_grid.square()).square().mean().sqrt()),
    }
    scales["s_r"] = WeightedRSpectrumLoss.training_scale(
        targets["train"], k_grid,
        **{name: loss_parameters[name] for name in ("r_min", "r_max", "r_step", "r_half_weight")},
    )
    if initial_metadata is not None:
        if not np.allclose(
            [scales[key] for key in ("s0", "s2")],
            [initial_metadata["loss_scales"][key] for key in ("s0", "s2")],
            rtol=1e-6,
            atol=0,
        ):
            raise ValueError("training loss scales differ from initial checkpoint")
        scales.update(
            {key: initial_metadata["loss_scales"][key] for key in ("s0", "s2")}
        )
        same_loss = initial_metadata.get("loss", {}).get("kind") == loss_parameters[
            "kind"
        ]
        if (
            loss_parameters["kind"] == "weighted_r"
            and same_loss
            and "s_r" in initial_metadata["loss_scales"]
        ):
            if not np.allclose(
                scales["s_r"],
                initial_metadata["loss_scales"]["s_r"],
                rtol=1e-6,
                atol=0,
            ):
                raise ValueError(
                    "training R-domain scale differs from initial checkpoint"
                )
            scales["s_r"] = initial_metadata["loss_scales"]["s_r"]
    r_parameters = {
        name: loss_parameters[name]
        for name in ("r_min", "r_max", "r_step", "r_half_weight", "r_weight")
    }
    old_scales = {key: scales[key] for key in ("s0", "s2", "s_r")}
    loss = WeightedRSpectrumLoss(model.k_grid, **old_scales, **r_parameters).to(device)
    cpu_loss = WeightedRSpectrumLoss(k_grid, **old_scales, **r_parameters)
    if long_range_selection:
        far_denominators = cpu_loss.far_band_power(targets["train"]).mean(dim=0)
        cpu_loss.configure_far_training(far_denominators)
        loss.configure_far_training(far_denominators)
        scales["far_5_7"], scales["far_7_9"] = far_denominators.tolist()
    if config.get("residual_head") is not None:
        residual_config = config["residual_head"]
        if residual_config["kind"] != "all":
            raise ValueError("residual_head.kind must be all")
        with np.load(residual_config["basis_file"]) as archive:
            selected_basis = archive["basis"]
        if selected_basis.shape[0] != k_grid.numel():
            raise ValueError("residual basis grid differs from the model k grid")
        model.requires_grad_(False)
        residual_settings = {
            "hidden_size": residual_config["hidden_size"], "output_dim": selected_basis.shape[1]
        }
        model.configure_residual_head(
            residual_settings,
            selected_basis,
        )
        model.residual_head.requires_grad_(True)
    phase_features = None
    if config.get("path_phase") is not None:
        phase_config = config["path_phase"]
        if model.path_phase is None:
            with np.load(phase_config["scales_file"]) as archive:
                condition = None
                if phase_config.get("condition_file") is not None:
                    with np.load(phase_config["condition_file"]) as conditional_archive:
                        condition = {
                            "gate_weight": conditional_archive["gate_weight"].tolist(),
                            "gate_bias": conditional_archive["gate_bias"].tolist(),
                            "active": conditional_archive["active"].tolist(),
                            "scales": conditional_archive["scales"].tolist(),
                        }
                model.configure_path_phase(
                    {
                        "kind": phase_config["kind"],
                        "active": archive["active"].tolist(),
                        "scales": archive["scales"].tolist(),
                        "weighting": phase_config.get("weighting", "effective_radius"),
                        "absorber_angle": phase_config.get("absorber_angle", False),
                        **({"condition": condition} if condition is not None else {}),
                    }
                )
        else:
            model.configure_path_phase({"kind": phase_config["kind"]})
        model.path_phase.requires_grad_(True)
        phase_cache = torch.load(config["path_phase_cache"], weights_only=False)
        if phase_cache["sample_ids"] != {
            name: splits[name] for name in active_split_names
        }:
            raise ValueError("path phase cache sample IDs differ from this split")
        phase_features = phase_cache["phase_features"]
    vertex_moments = None
    if config.get("path_kernel") is not None:
        kernel_config = config["path_kernel"]
        if kernel_config["kind"] != "shared_vertex_product":
            raise ValueError("path_kernel.kind must be shared_vertex_product")
        if model.path_kernel is None:
            with np.load(kernel_config["scales_file"]) as archive:
                model.configure_path_kernel({
                    "kind": kernel_config["kind"],
                    "scales": archive["scales"].tolist(),
                    "cache_file": kernel_config["cache_file"],
                })
        else:
            model.configure_path_kernel({"kind": kernel_config["kind"]})
        model.path_kernel.requires_grad_(True)
        cache = torch.load(kernel_config["cache_file"], weights_only=False)
        if cache["sample_ids"] != {name: splits[name] for name in active_split_names}:
            raise ValueError("vertex moment cache sample IDs differ from this split")
        vertex_moments = cache["moments"]
    shuffle_generator = torch.Generator().manual_seed(config["seed"])
    if encoder_mode == "frozen":
        torch.save(
            {
                "sample_ids": {name: splits[name] for name in active_split_names},
                "features": features,
                "targets": targets,
                "geometry_features": geometry_features,
                "kernel_features": kernel_features,
                "environment_features": environment_features,
            },
            output / "features.pt",
        )
        train_loader = DataLoader(
            TensorDataset(
                features["train"],
                geometry_features["train"],
                kernel_features["train"],
                environment_features["train"],
                *([phase_features["train"]] if phase_features is not None else []),
                *([vertex_moments["train"]] if vertex_moments is not None else []),
                targets["train"],
            ),
            batch_size=config["feature_batch_size"],
            shuffle=True,
            generator=shuffle_generator,
        )
    else:
        train_loader = GraphLoader(
            subsets["train"],
            batch_size=config["graph_batch_size"],
            shuffle=True,
            generator=shuffle_generator,
        )
    head_lr = (
        config["head_lr"] if encoder_mode == "frozen" else config["finetune_head_lr"]
    )
    head_parameters = list(model.readout.parameters())
    if model.geometry_branch is not None:
        head_parameters.extend(model.geometry_branch.parameters())
    head_parameters = [p for p in head_parameters if p.requires_grad]
    parameters = [{"params": head_parameters, "lr": head_lr}] if head_parameters else []
    if model.shared_kernel is not None:
        shared_parameters = [
            p for p in model.shared_kernel.parameters() if p.requires_grad
        ]
    else:
        shared_parameters = []
    if shared_parameters:
        parameters.append(
            {
                "params": shared_parameters,
                "lr": config.get("shared_kernel_lr", head_lr),
            }
        )
    if model.residual_head is not None:
        parameters.append({"params": model.residual_head.parameters(), "lr": head_lr})
    if model.path_phase is not None:
        parameters.append({"params": model.path_phase.parameters(), "lr": head_lr})
    if model.path_kernel is not None:
        parameters.append({"params": model.path_kernel.parameters(), "lr": head_lr})
    if encoder_mode != "frozen":
        parameters.append(
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": config["encoder_lr"],
            }
        )
    optimizer = torch.optim.AdamW(parameters, weight_decay=config["weight_decay"])

    def predict_split(name):
        model.eval()
        with torch.no_grad():
            if encoder_mode == "frozen":
                predictions = []
                for batch in DataLoader(
                    TensorDataset(
                        features[name], geometry_features[name], kernel_features[name],
                        environment_features[name],
                        *([phase_features[name]] if phase_features is not None else []),
                        *([vertex_moments[name]] if vertex_moments is not None else []),
                    ), batch_size=config["feature_batch_size"],
                ):
                    if vertex_moments is not None:
                        *inputs, path_records = batch
                        path_records = path_records.to(device)
                    else:
                        inputs, path_records = batch, None
                    predictions.append(model.readout_cached(
                        *(item.to(device) for item in inputs), path_records=path_records
                    ).cpu())
                return torch.cat(predictions)
            return torch.cat(
                [
                    model(batch.to(device).to_dict()).cpu()
                    for batch in GraphLoader(
                        subsets[name],
                        batch_size=config["graph_batch_size"],
                        shuffle=False,
                    )
                ]
            )

    def evaluated_losses(prediction, target):
        per_r_loss = cpu_loss.per_spectrum_r_loss(prediction, target)
        r_value = per_r_loss.mean()
        k_value = cpu_loss.spectrum_loss(prediction, target)
        old_value = cpu_loss.r_weight * r_value + (1 - cpu_loss.r_weight) * k_value
        values = {
            "r_loss": float(r_value),
            "spectrum_loss": float(k_value),
            "loss": float(old_value),
            "r_nrmse_p90": float(torch.quantile(per_r_loss.sqrt(), 0.9)),
            "per_r_loss": per_r_loss,
        }
        if cpu_loss.far_denominators is not None:
            far_value = cpu_loss.far_loss(prediction, target)
            values.update(
                old_loss=float(old_value),
                far_loss=float(far_value),
                weighted_far_loss=float(cpu_loss.far_weight * far_value),
                loss=float(old_value + cpu_loss.far_weight * far_value),
            )
        if long_range_selection:
            bands = relative_r_band_errors(prediction, target, cpu_loss)
            values["r_band_relative_errors"] = bands
            values["long_range"] = (bands["5-7"] + bands["7-9"]) / 2
            values["rmse_k2_chi"] = float(
                ((prediction - target) * k_grid.square()).square().mean().sqrt()
            )
        return values

    initial_train_prediction = predict_split("train")
    initial_val_prediction = predict_split("validation")
    initial_train_values = evaluated_losses(initial_train_prediction, targets["train"])
    initial_val_values = evaluated_losses(initial_val_prediction, targets["validation"])
    if loss_parameters.get("far_training", False):
        far_weight = loss_parameters.get(
            "far_weight",
            initial_train_values["old_loss"] / initial_train_values["far_loss"],
        )
        loss.far_weight = far_weight
        cpu_loss.far_weight = far_weight
        loss_parameters["far_weight"] = far_weight
        initial_train_values = evaluated_losses(initial_train_prediction, targets["train"])
        initial_val_values = evaluated_losses(initial_val_prediction, targets["validation"])
    tail_indices = None
    tail_count = math.ceil(len(splits["train"]) * 0.1)
    difficulty_key = "per_r_loss"
    if config.get("fixed_tail_samples") is not None:
        fixed_tail = json.loads(
            Path(config["fixed_tail_samples"]).read_text(encoding="utf-8")
        )
        fixed_ids = fixed_tail["sample_ids"]
        if (
            len(fixed_ids) != tail_count
            or len(set(fixed_ids)) != tail_count
            or not set(fixed_ids).issubset(splits["train"])
        ):
            raise ValueError(
                "fixed_tail_samples must contain the training top-10% number of unique training IDs"
            )
        index_by_id = {sample: i for i, sample in enumerate(splits["train"])}
        tail_indices = torch.tensor([index_by_id[sample] for sample in fixed_ids])
        if "initial_r_loss" in fixed_tail:
            # Independent float32 CUDA forwards need not be bitwise identical.
            np.testing.assert_allclose(
                initial_train_values[difficulty_key][tail_indices].numpy(),
                fixed_tail["initial_r_loss"],
                rtol=1e-4,
                atol=2e-6,
                err_msg="fixed_tail_samples initial errors differ from this starting model",
            )
    else:
        tail_indices = torch.argsort(
            initial_train_values[difficulty_key], descending=True, stable=True
        )[:tail_count]
    (output / "fixed_tail_samples.json").write_text(
        json.dumps(
            {
                "selection": (
                    "fixed external sample IDs"
                    if config.get("fixed_tail_samples") is not None
                    else f"top 10 percent training {difficulty_key} at epoch 0"
                ),
                "sample_ids": [splits["train"][i] for i in tail_indices.tolist()],
                "initial_r_loss": initial_train_values[difficulty_key][
                    tail_indices
                ].tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    initial_train_loss = initial_train_values["loss"]
    initial_val_loss = initial_val_values["loss"]
    selection_metric = "validation_long_range" if long_range_selection else "validation_r_loss"
    best_selection = initial_val_values[
        "long_range" if long_range_selection else "r_loss"
    ]
    def history_components(train_values, validation_values):
        values = {
            "r_weight": cpu_loss.r_weight,
            "train_r_loss": train_values["r_loss"],
            "validation_r_loss": validation_values["r_loss"],
            "train_spectrum_loss": train_values["spectrum_loss"],
            "validation_spectrum_loss": validation_values["spectrum_loss"],
            "train_r_nrmse_p90": train_values["r_nrmse_p90"],
            "validation_r_nrmse_p90": validation_values["r_nrmse_p90"],
            "train_fixed_tail_r_loss": float(
                train_values["per_r_loss"][tail_indices].mean()
            ),
        }
        if cpu_loss.far_denominators is not None:
            values.update(
                far_weight=cpu_loss.far_weight,
                train_old_loss=train_values["old_loss"],
                validation_old_loss=validation_values["old_loss"],
                train_far_loss=train_values["far_loss"],
                validation_far_loss=validation_values["far_loss"],
                train_weighted_far_loss=train_values["weighted_far_loss"],
                validation_weighted_far_loss=validation_values["weighted_far_loss"],
            )
        if long_range_selection:
            values.update(
                train_r_band_relative_errors=train_values["r_band_relative_errors"],
                validation_r_band_relative_errors=validation_values["r_band_relative_errors"],
                train_long_range=train_values["long_range"],
                validation_long_range=validation_values["long_range"],
                validation_rmse_k2_chi=validation_values["rmse_k2_chi"],
            )
        return values

    history = [
        {
            "epoch": 0,
            "train_loss": initial_train_loss,
            "validation_loss": initial_val_loss,
            **history_components(initial_train_values, initial_val_values),
        }
    ]
    best_epoch, stale = 0, 0
    metadata = {
        "splits": splits,
        "seed": config["seed"],
        "encoder_mode": encoder_mode,
        "geometry_branch": model.geometry_config,
        "shared_kernel": model.shared_kernel_config,
        "residual_head": model.residual_config,
        "path_phase": model.path_phase_config,
        "path_kernel": model.path_kernel_config,
        "environment_correction_only": config.get(
            "environment_correction_only", False
        ),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "accumulation_steps": accumulation_steps,
        "diagnostic": "training_samples" in config,
        "test_deferred": defer_test,
        "data_root": str(Path(config["data_root"]).resolve()),
        "init_checkpoint": (
            str(init_checkpoint) if init_checkpoint is not None else None
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": initial_val_loss,
        "loss": loss_parameters,
        "selection_metric": selection_metric,
        "validation_guard_reference": config.get("validation_guard_reference"),
        "best_selection_value": best_selection,
        **(
            {"best_validation_r_loss": initial_val_values["r_loss"]}
            if loss_parameters["kind"] == "weighted_r"
            else {}
        ),
    }
    save_spectrum_model(
        model, output / "best.pt", loss_scales=scales, metadata=metadata
    )
    for epoch in range(1, config["epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated_samples = 0
        for batch_index, batch in enumerate(train_loader, 1):
            if encoder_mode == "frozen":
                *inputs, target = batch
                if vertex_moments is not None:
                    *inputs, path_records = inputs
                    path_records = path_records.to(device)
                else:
                    path_records = None
                target = target.to(device)
                prediction = model.readout_cached(
                    *(item.to(device) for item in inputs), path_records=path_records
                )
            else:
                batch = batch.to(device)
                target = batch.chi
                prediction = model(batch.to_dict())
            value = loss(prediction, target)
            if accumulation_steps == 1:
                value.backward()
            else:
                (value * target.shape[0]).backward()
                accumulated_samples += target.shape[0]
            if batch_index % accumulation_steps == 0 or batch_index == len(
                train_loader
            ):
                if accumulation_steps > 1:
                    # Weight each graph equally, including short batches and
                    # the final incomplete accumulation group.
                    for group in optimizer.param_groups:
                        for parameter in group["params"]:
                            if parameter.grad is not None:
                                parameter.grad.div_(accumulated_samples)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_samples = 0
        train_values = evaluated_losses(predict_split("train"), targets["train"])
        validation_values = evaluated_losses(
            predict_split("validation"), targets["validation"]
        )
        train_value = train_values["loss"]
        validation_value = validation_values["loss"]
        selection_value = validation_values[
            "long_range" if long_range_selection else "r_loss"
        ]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_value,
                "validation_loss": validation_value,
                "epoch_elapsed_seconds": time.perf_counter() - epoch_started,
                **history_components(train_values, validation_values),
            }
        )
        print(
            f"epoch={epoch} train={train_value:.8g} validation={validation_value:.8g} "
            f"{selection_metric}={selection_value:.8g}",
            flush=True,
        )
        # min_delta controls patience; every strict validation improvement is saved.
        acceptable = (
            validation_values["r_band_relative_errors"]["0-3"]
            <= 1.02 * (
                config["validation_guard_reference"]["0-3"]
                if config.get("validation_guard_reference") is not None
                else initial_val_values["r_band_relative_errors"]["0-3"]
            )
            and validation_values["rmse_k2_chi"]
            <= 1.02 * (
                config["validation_guard_reference"]["rmse_k2_chi"]
                if config.get("validation_guard_reference") is not None
                else initial_val_values["rmse_k2_chi"]
            )
            if long_range_selection
            else True
        )
        improved = acceptable and selection_value < best_selection - config.get("min_delta", 0.0)
        stale = 0 if improved else stale + 1
        should_save = improved if long_range_selection else selection_value < best_selection
        if should_save:
            best_selection, best_epoch = selection_value, epoch
            metadata.update(
                best_epoch=best_epoch,
                best_validation_loss=validation_value,
                best_selection_value=best_selection,
                **(
                    {"best_validation_r_loss": validation_values["r_loss"]}
                    if loss_parameters["kind"] == "weighted_r"
                    else {}
                ),
            )
            save_spectrum_model(
                model, output / "best.pt", loss_scales=scales, metadata=metadata
            )
        if stale >= config["patience"]:
            break
        if config.get("max_wall_seconds") is not None and (
            time.perf_counter() - run_started >= config["max_wall_seconds"]
        ):
            print("training wall-clock limit reached", flush=True)
            break
    (output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    for key in ("train_loss", "validation_loss"):
        axes.plot(
            [row["epoch"] for row in history], [row[key] for row in history], label=key
        )
    axes.set(xlabel="Epoch", ylabel="Normalized spectrum loss", yscale="log")
    axes.legend()
    figure.tight_layout()
    figure.savefig(output / "loss.png", dpi=160)

    model, _ = load_spectrum_model(output / "best.pt", device=device, dtype=dtype)
    mean_spectrum = targets["train"].mean(dim=0)
    np.savetxt(
        output / "mean_chi.dat",
        torch.stack((k_grid, mean_spectrum), dim=1).numpy(),
        header="k chi",
    )
    report = {
        "encoder_mode": encoder_mode,
        "geometry_branch": model.geometry_config,
        "shared_kernel": model.shared_kernel_config,
        "residual_head": model.residual_config,
        "path_phase": model.path_phase_config,
        "path_kernel": model.path_kernel_config,
        "environment_correction_only": config.get(
            "environment_correction_only", False
        ),
        "trainable_parameters": metadata["trainable_parameters"],
        "accumulation_steps": accumulation_steps,
        "diagnostic": metadata["diagnostic"],
        "test_deferred": defer_test,
        "best_epoch": best_epoch,
        "epochs_run": len(history) - 1,
        "initial_train_loss": initial_train_loss,
        "final_train_loss": history[-1]["train_loss"],
        "initial_validation_loss": initial_val_loss,
        "best_validation_loss": metadata["best_validation_loss"],
        "improved_over_initial_validation": best_epoch > 0,
        "loss_scales": scales,
        "loss": loss_parameters,
        **(
            {"evaluation_r_weight": cpu_loss.r_weight}
            if isinstance(cpu_loss, WeightedRSpectrumLoss)
            else {}
        ),
        "selection_metric": selection_metric,
        "validation_guard_reference": config.get("validation_guard_reference"),
        "best_selection_value": best_selection,
        **(
            {"best_validation_r_loss": metadata["best_validation_r_loss"]}
            if loss_parameters["kind"] == "weighted_r"
            else {}
        ),
        "splits": {},
    }
    predictions = {"k_grid": k_grid.numpy()}
    for name in active_split_names:
        prediction = predict_split(name)
        target = targets[name]
        predictions.update(
            {
                f"{name}_sample_ids": np.asarray(splits[name]),
                f"{name}_reference": target.numpy(),
                f"{name}_prediction": prediction.numpy(),
            }
        )
        baseline = mean_spectrum.expand_as(target)
        report["splits"][name] = {
            "model": spectrum_metrics(prediction, target, k_grid, cpu_loss),
            "mean_spectrum": spectrum_metrics(baseline, target, k_grid, cpu_loss),
            "samples": [
                {
                    "sample_id": sample,
                    "model": spectrum_metrics(
                        pred[None], truth[None], k_grid, cpu_loss
                    ),
                    "mean_spectrum": spectrum_metrics(
                        mean_spectrum[None], truth[None], k_grid, cpu_loss
                    ),
                }
                for sample, pred, truth in zip(splits[name], prediction, target)
            ],
        }
        if long_range_selection:
            report["splits"][name]["model"]["r_band_relative_errors"] = (
                relative_r_band_errors(prediction, target, cpu_loss)
            )
        if isinstance(cpu_loss, WeightedRSpectrumLoss):
            per_r_loss = cpu_loss.per_spectrum_r_loss(prediction, target)
            report["splits"][name]["model"]["r_nrmse_p90"] = float(
                torch.quantile(per_r_loss.sqrt(), 0.9)
            )
            if name == "train":
                report["splits"][name]["model"]["fixed_tail_r_loss"] = float(
                    per_r_loss[tail_indices].mean()
                )
    np.savez(output / "predictions.npz", **predictions)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {output / 'best.pt'} (epoch {best_epoch})", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--encoder-mode", choices=("frozen", "full"), default="frozen"
    )
    parser.add_argument("--init-checkpoint")
    parser.add_argument(
        "--fixed-tail-samples",
        help="Reuse baseline's fixed_tail_samples.json for a shared difficult training group",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    with Path(args.config).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if args.fixed_tail_samples is not None:
        config["fixed_tail_samples"] = args.fixed_tail_samples
    run_training(config, args.encoder_mode, args.output, args.init_checkpoint)


if __name__ == "__main__":
    main()
