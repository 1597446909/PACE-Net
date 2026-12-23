"""Build v15 caches and train-only scales from a freshly trained S1 model."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.linalg import eigh

from pace_net.data.spectrum import read_feff
from pace_net.modules.spectrum import WeightedRSpectrumLoss, load_spectrum_model
from pace_net.modules.spectrum_path import PathPhaseResidual, path_geometry_histogram, path_geometry_records
from pace_net.modules.spectrum_path_vertex import PathVertexKernel, path_vertex_moments


def structure_features(sample, k_grid, path_basis, data_root):
    torch.set_num_threads(1)
    structure = read_feff(Path(data_root) / sample / "feff.inp")
    positions = structure.atoms.positions.astype(np.float32)
    absorber = structure.absorber_index
    histogram, _ = path_geometry_histogram(positions, absorber, r_max=9.0, num_radial=256)
    environment = np.einsum("mcj,jf->mcf", histogram[1:], path_basis).ravel().astype(np.float32)
    histogram, _ = path_geometry_histogram(
        positions, absorber, r_max=9.0, num_radial=256,
        weighting="per_leg", absorber_angle=True,
    )
    phase = PathPhaseResidual(torch.from_numpy(k_grid), [], [], weighting="per_leg", absorber_angle=True)
    encoded = phase.geometry_features(torch.from_numpy(histogram[1:]).float()[None])[0]
    records = path_geometry_records(positions, absorber)
    moments = path_vertex_moments(records, torch.from_numpy(k_grid))
    return environment, encoded.numpy(), moments.numpy()


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    started = time.perf_counter()
    model, metadata = load_spectrum_model(root / "s1/best.pt")
    model.eval()
    cache = torch.load(root / "s1/features.pt", weights_only=False)
    ids = cache["sample_ids"]
    names = ids["train"] + ids["validation"]
    train_count = len(ids["train"])
    k_grid = model.k_grid.detach().cpu()
    shared = dict(model.shared_kernel_config, environment_path_frequencies=24)
    model.configure_shared_kernel(shared)
    environment, phases, moments = [], [], []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, (env, phase, vertex) in enumerate(pool.map(
            structure_features, names, repeat(k_grid.numpy()), repeat(model.shared_kernel.path_basis),
            repeat(metadata["data_root"]),
        )):
            environment.append(env)
            phases.append(phase)
            moments.append(vertex)
            if (i + 1) % 100 == 0:
                print("path_cache", i + 1, "/", len(names), "seconds", round(time.perf_counter() - started), flush=True)
    environment = torch.from_numpy(np.stack(environment))
    phases = torch.from_numpy(np.stack(phases))
    moments = torch.from_numpy(np.stack(moments))
    rms = environment[:train_count].square().mean(0).sqrt()
    retained = torch.nonzero(rms > 0).flatten()
    shared.update(environment_path_indices=retained.tolist(), environment_path_scales=rms[retained].tolist())
    model.shared_kernel.finalize_environment_paths(retained.tolist(), rms[retained].tolist())
    model.shared_kernel_config = shared
    environment = environment[:, retained] / rms[retained]
    phase_cache, vertex_cache = {}, {}
    offset = 0
    for split, samples in ids.items():
        stop = offset + len(samples)
        cache["environment_features"][split] = torch.cat((cache["environment_features"][split], environment[offset:stop]), -1)
        phase_cache[split] = phases[offset:stop]
        vertex_cache[split] = moments[offset:stop]
        offset = stop
    torch.save(cache, root / "features.pt")
    torch.save({"sample_ids": ids, "phase_features": phase_cache}, root / "path_phase_cache.pt")
    torch.save({"sample_ids": ids, "moments": vertex_cache}, root / "vertex_moments.pt")

    targets = cache["targets"]["train"]
    scales = metadata["loss_scales"]
    loss = WeightedRSpectrumLoss(k_grid, **{key: scales[key] for key in ("s0", "s2", "s_r")}, r_weight=0.9)
    loss.configure_far_training(loss.far_band_power(targets).mean(0))
    with np.load(root / "s1/predictions.npz") as archive:
        prediction = torch.from_numpy(archive["train_prediction"])
    far_weight = float(loss(prediction, targets) / loss.far_loss(prediction, targets))
    loss.far_weight = far_weight
    loss = loss.double()
    probe = torch.eye(k_grid.numel(), dtype=torch.float64, requires_grad=True)
    loss(probe, torch.zeros_like(probe)).backward()
    q_matrix = probe.grad.detach() * (k_grid.numel() / 2)
    far_probe = torch.eye(k_grid.numel(), dtype=torch.float64, requires_grad=True)
    loss.far_loss(far_probe, torch.zeros_like(far_probe)).backward()
    q_far = far_probe.grad.detach() * (k_grid.numel() / 2)
    eigenvalues, basis = eigh((far_weight * q_far).numpy(), q_matrix.numpy())
    np.savez(root / "basis.npz", basis=basis[:, ::-1].copy(), eigenvalues=eigenvalues[::-1].copy())

    with torch.no_grad():
        inputs = torch.cat((cache["features"]["train"], cache["environment_features"]["train"]), -1)
        hidden = torch.nn.functional.silu(model.shared_kernel.environment_readout[0](inputs))
    mean = hidden.double().mean(0)
    centered = hidden.double() - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / train_count)
    values, vectors = values[-2:].flip(0), vectors[:, -2:].flip(1)
    if values[-1] <= 0:
        raise ValueError("Training hidden features have insufficient rank for the v15 gate")
    for column in range(2):
        vectors[:, column] *= vectors[vectors[:, column].abs().argmax(), column].sign()
    gate_weight = (vectors / values.sqrt()).T.float()
    gate_bias = (-(vectors / values.sqrt()).T @ mean).float()
    gates = torch.nn.functional.linear(hidden, gate_weight, gate_bias).double().cuda()
    phase = PathPhaseResidual(k_grid, [], [], weighting="per_leg", absorber_angle=True).cuda()
    vertex = PathVertexKernel(k_grid, torch.ones(64)).cuda()
    q_matrix = q_matrix.cuda()
    interpolation = phase.k_interpolation.double()
    norms = torch.zeros(2560, dtype=torch.float64, device="cuda")
    conditional_norms = torch.zeros(2, 2560, dtype=torch.float64, device="cuda")
    vertex_norms = torch.zeros(64, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for start in range(0, train_count, 16):
            stop = min(start + 16, train_count)
            geometry = phase_cache["train"][start:stop].cuda().double()
            directions = (geometry.unsqueeze(-2) * interpolation).reshape(stop - start, 2560, -1)
            powers = (directions @ q_matrix * directions).sum(-1)
            norms += powers.sum(0)
            conditional_norms += gates[start:stop].square().T @ powers
            directions = vertex.directions(vertex_cache["train"][start:stop].cuda()).double()
            vertex_norms += (directions @ q_matrix * directions).sum((0, 2))
    active = torch.nonzero(norms > 0).flatten()
    phase_scales = (norms[active] / train_count).sqrt()
    condition_scales = (conditional_norms[:, active] / train_count).sqrt() / phase_scales
    condition_active = torch.nonzero(condition_scales.flatten() > 0).flatten()
    vertex_scales = (vertex_norms / train_count).sqrt()
    if not torch.all(vertex_scales > 0):
        raise ValueError("A vertex output direction has zero training scale")
    np.savez(root / "path_phase_scales.npz", active=active.cpu().numpy(), scales=phase_scales.float().cpu().numpy())
    np.savez(root / "condition_scales.npz", gate_weight=gate_weight.numpy(), gate_bias=gate_bias.numpy(),
             active=condition_active.cpu().numpy(), scales=condition_scales.flatten()[condition_active].float().cpu().numpy())
    np.savez(root / "vertex_scales.npz", scales=vertex_scales.float().cpu().numpy())

    config = yaml.safe_load((root / "s1/config.yml").read_text())
    report = json.loads((root / "s1/metrics.json").read_text())
    reference = report["splits"]["validation"]["model"]
    config.update(
        shared_kernel=shared, environment_correction_only=False,
        frozen_feature_cache=str(root / "features.pt"),
        residual_head={"kind": "all", "hidden_size": 64, "basis_file": str(root / "basis.npz")},
        path_phase={"kind": "conditional_rank2_leg_propagation_absorber_angle", "weighting": "per_leg", "absorber_angle": True,
                    "scales_file": str(root / "path_phase_scales.npz"), "condition_file": str(root / "condition_scales.npz")},
        path_phase_cache=str(root / "path_phase_cache.pt"),
        path_kernel={"kind": "shared_vertex_product", "scales_file": str(root / "vertex_scales.npz"),
                     "cache_file": str(root / "vertex_moments.pt")},
        validation_guard_reference={"0-3": reference["r_band_relative_errors"]["0-3"], "rmse_k2_chi": reference["rmse_k2_chi"]},
        epochs=300, patience=15, min_delta=0.001, head_lr=1e-4, shared_kernel_lr=1e-4,
    )
    config["loss"].update(far_training=True, far_weight=far_weight)
    (root / "v15_stage1.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    summary = {"train": train_count, "validation": len(ids["validation"]), "environment_columns": len(retained),
               "shared_directions": len(active), "conditional_directions": len(condition_active), "vertex_directions": 64,
               "far_weight": far_weight, "seconds": time.perf_counter() - started}
    (root / "preparation.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
