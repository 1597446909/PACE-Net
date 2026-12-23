"""Site selection, scalar invariance, optimization, and portable checkpoints."""

import numpy as np
import pytest
import torch
from ase import Atoms

from mace import modules
from pace_net.data.spectrum import build_spectrum_graph
from pace_net.modules.spectrum import (
    AtomicSpectrumMACE,
    SpectrumLoss,
    WeightedRSpectrumLoss,
    load_foundation,
    load_spectrum_model,
    save_spectrum_model,
)
from pace_net.modules.spectrum_path import PathPhaseResidual
from pace_net.modules.spectrum_path_vertex import PathVertexKernel
from mace.modules.utils import extract_invariant
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric.batch import Batch

from e3nn import o3  # isort: skip


@pytest.fixture
def model():
    torch.manual_seed(19)
    backbone = modules.ScaleShiftMACE(
        r_max=4.0,
        num_bessel=4,
        num_polynomial_cutoff=3,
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
        MLP_irreps=o3.Irreps("8x0e"),
        atomic_energies=np.zeros(2),
        avg_num_neighbors=3.0,
        atomic_numbers=[1, 8],
        correlation=2,
        gate=torch.nn.functional.silu,
        radial_MLP=[8, 8],
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
    ).double()
    return AtomicSpectrumMACE(
        backbone, np.linspace(0, 4, 9), hidden_sizes=(12,), protocol={"EDGE": "K"}
    )


@pytest.fixture
def atoms():
    return Atoms(
        numbers=[1, 8, 1, 8],
        positions=[[0.2, 0.3, 0.1], [1.1, 0, 0], [0, 1.5, 0.2], [0.3, 0.2, 2.0]],
        pbc=False,
    )


def graph(atoms, absorber_index):
    return build_spectrum_graph(
        atoms, absorber_index, AtomicNumberTable([1, 8]), 4.0, dtype=torch.float64
    )


def test_vertex_kernel_gradients_cache_and_checkpoint(model, atoms, tmp_path):
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    model.configure_path_kernel({"kind": "shared_vertex_product", "scales": [1.0] * 64})
    kernel = model.path_kernel
    assert isinstance(kernel, PathVertexKernel)
    moments = kernel.encode(batch.to_dict())
    torch.testing.assert_close(kernel(moments), torch.zeros((2, 9), dtype=torch.float64))
    target = torch.ones((2, 9), dtype=torch.float64)
    optimizer = torch.optim.Adam(kernel.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad()
        (kernel(moments) - target).square().mean().backward()
        assert torch.count_nonzero(kernel.coefficients.grad) > 0
        if step == 0:
            assert torch.count_nonzero(kernel.vertex.grad) == 0
        else:
            assert torch.count_nonzero(kernel.vertex.grad) > 0
        optimizer.step()
    with torch.no_grad():
        direct = model(batch.to_dict())
        cached = model.readout_cached(*model.encode_readout_inputs(batch.to_dict()), path_records=moments)
        torch.testing.assert_close(cached, direct)
    path = tmp_path / "vertex.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    with torch.no_grad():
        torch.testing.assert_close(restored(batch.to_dict()), direct, rtol=0, atol=0)


def test_shared_kernel_zero_cached_invariance_and_batch(model, atoms):
    model.configure_geometry_branch({"num_frequencies": 3, "max_frequency": 3.0})
    expected = model.predict(atoms, 1)
    model.configure_shared_kernel({"atomic_numbers": [1, 8], "r_max": 4.0})
    np.testing.assert_array_equal(model.predict(atoms, 1), expected)
    with torch.no_grad():
        model.shared_kernel.coefficients.normal_(std=0.03)
    actual = model.predict(atoms, 1)
    assert not np.allclose(actual, expected)
    moved = atoms.copy()
    moved.rotate(63, (1, 2, 3))
    moved.translate([3, -2, 1])
    order = [2, 0, 3, 1]
    moved = moved[order]
    np.testing.assert_allclose(model.predict(moved, order.index(1)), actual, atol=1e-10)
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    with torch.no_grad():
        cached = model.encode_readout_inputs(batch.to_dict())
        combined = model.readout_cached(*cached)
        torch.testing.assert_close(combined, model(batch.to_dict()))
    np.testing.assert_allclose(
        combined.numpy(), [actual, model.predict(atoms, 3)], atol=1e-10
    )


def test_shared_kernel_species_distance_cutoff_and_empty(model):
    model.configure_shared_kernel({"atomic_numbers": [8, 1], "r_max": 4.0})
    branch = model.shared_kernel
    with torch.no_grad():
        branch.coefficients[0, 0].fill_(2)
        branch.coefficients[1, 1].fill_(3)
    atoms = Atoms(numbers=[8, 8, 1], positions=[[0, 0, 0], [2, 0, 0], [0, 3, 0]])
    encoded = branch.encode(Batch.from_data_list([graph(atoms, 0)]).to_dict())
    expected = 2 * torch.sin(4 * model.k_grid) / 4 + 3 * torch.cos(6 * model.k_grid) / 9
    torch.testing.assert_close(branch(encoded)[0], expected)
    empty = Atoms(numbers=[8], positions=[[0, 0, 0]])
    encoded = branch.encode(Batch.from_data_list([graph(empty, 0)]).to_dict())
    assert torch.count_nonzero(encoded) == 0
    values = []
    for distance in (3.99, 3.999, 4.0, 4.001):
        pair = Atoms(numbers=[8, 1], positions=[[0, 0, 0], [distance, 0, 0]])
        basis = branch.encode(Batch.from_data_list([graph(pair, 0)]).to_dict())
        values.append(float(basis.abs().max()))
    assert 0 < values[1] < values[0] / 100
    assert values[2:] == [0, 0]


def test_shared_kernel_checkpoint_and_frozen_updates(model, atoms, tmp_path):
    model.configure_geometry_branch({"num_frequencies": 3})
    model.configure_shared_kernel({"atomic_numbers": [1, 8], "r_max": 4.0})
    model.set_encoder_mode("frozen")
    batch = Batch.from_data_list([graph(atoms, 1)])
    with torch.no_grad():
        cached = model.encode_readout_inputs(batch.to_dict())
    before = {name: p.clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.001
    )
    for _ in range(2):
        optimizer.zero_grad()
        model.readout_cached(*cached).square().mean().backward()
        assert model.shared_kernel.coefficients.grad.abs().sum() > 0
        optimizer.step()
    for prefix in ("readout.", "geometry_branch.readout.", "shared_kernel."):
        assert any(
            not torch.equal(p, before[name])
            for name, p in model.named_parameters()
            if name.startswith(prefix)
        )
    for name, p in model.named_parameters():
        if name.startswith(("backbone.", "geometry_branch.element_embedding.")):
            assert torch.equal(p, before[name])
    expected = model.predict(atoms, 1)
    path = tmp_path / "kernel.pt"
    save_spectrum_model(model, path, loss_scales={"s0": 1.0, "s2": 1.0}, metadata={})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 1), expected)
    with pytest.raises(ValueError, match="conflicts"):
        restored.configure_shared_kernel({"atomic_numbers": [1, 8], "r_max": 3.0})
    restored.float()
    assert restored.shared_kernel.radial_nodes.dtype == torch.float32
    assert restored.shared_kernel.k_interpolation.dtype == torch.float32
    # A model without a branch remains loadable when the new field is absent.
    model.shared_kernel = None
    model.shared_kernel_config = None
    save_spectrum_model(model, path, loss_scales={"s0": 1.0, "s2": 1.0}, metadata={})
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["shared_kernel"]
    torch.save(checkpoint, path)
    restored, _ = load_spectrum_model(path)
    assert restored.shared_kernel is None


def test_environment_kernel_zero_start_upgrade_and_checkpoint(model, atoms, tmp_path):
    model.configure_geometry_branch({"num_frequencies": 3})
    base_config = {
        "num_radial": 4,
        "num_k": 5,
        "r_max": 4.0,
        "atomic_numbers": [1, 8],
    }
    model.configure_shared_kernel(base_config)
    with torch.no_grad():
        model.shared_kernel.coefficients.normal_(std=0.03)
    starting = model.predict(atoms, 1)

    model.configure_shared_kernel({**base_config, "environment_hidden_size": 7})
    np.testing.assert_array_equal(model.predict(atoms, 1), starting)
    assert model.shared_kernel_config["environment_hidden_size"] == 7
    model.shared_kernel.coefficients.requires_grad_(False)
    before_kernel = model.shared_kernel.coefficients.detach().clone()
    optimizer = torch.optim.AdamW(
        model.shared_kernel.environment_readout.parameters(), lr=0.01, weight_decay=0
    )
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    optimizer.zero_grad()
    prediction = model(batch.to_dict())
    (prediction - 0.3).square().mean().backward()
    optimizer.step()
    assert not np.allclose(model.predict(atoms, 1), starting)
    torch.testing.assert_close(
        model.shared_kernel.coefficients, before_kernel, rtol=0, atol=0
    )

    changed = atoms.copy()
    changed.rotate(63, (1, 2, 3))
    changed.translate([3.4, -1.7, 2.1])
    permutation = [2, 0, 3, 1]
    changed = changed[permutation]
    expected = model.predict(atoms, 1)
    np.testing.assert_allclose(
        model.predict(changed, permutation.index(1)), expected, rtol=1e-8, atol=1e-10
    )

    path = tmp_path / "environment-kernel.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 1), expected)
    with pytest.raises(ValueError, match="conflicts"):
        restored.configure_shared_kernel(
            {**base_config, "environment_hidden_size": 6}
        )


def test_environment_geometry_upgrade_preserves_prediction_and_cache(model, atoms, tmp_path):
    config = {
        "num_radial": 4,
        "num_k": 5,
        "r_max": 4.0,
        "atomic_numbers": [1, 8],
        "environment_hidden_size": 7,
    }
    model.configure_shared_kernel(config)
    with torch.no_grad():
        model.shared_kernel.coefficients.normal_(std=0.03)
        model.shared_kernel.environment_readout[-1].weight.normal_(std=0.03)
    before = model.predict(atoms, 1)
    model.configure_shared_kernel({**config, "environment_geometry_frequencies": 4})
    np.testing.assert_array_equal(model.predict(atoms, 1), before)
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    cached = model.encode_readout_inputs(batch.to_dict())
    assert cached[3].shape == (2, 9)
    torch.testing.assert_close(model.readout_cached(*cached), model(batch.to_dict()))
    path = tmp_path / "geometry-environment.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 1), before)


def test_closed_path_inputs_detect_angles_and_restore_checkpoint(model, tmp_path):
    atoms = Atoms(
        numbers=[1, 8, 8],
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        pbc=False,
    )
    changed = atoms.copy()
    changed.positions[2] = [0.6, 0.8, 0]
    config = {
        "num_radial": 4,
        "num_k": 5,
        "r_max": 4.0,
        "atomic_numbers": [1, 8],
        "environment_hidden_size": 7,
        "environment_geometry_frequencies": 2,
    }
    model.configure_shared_kernel(config)
    with torch.no_grad():
        model.shared_kernel.environment_readout[-1].weight.normal_(std=0.03)
    before = model.predict(atoms, 0)
    model.configure_shared_kernel({**config, "environment_path_frequencies": 2})
    np.testing.assert_array_equal(model.predict(atoms, 0), before)

    first = model.shared_kernel.encode_environment_geometry(
        Batch.from_data_list([graph(atoms, 0)]).to_dict()
    )
    second = model.shared_kernel.encode_environment_geometry(
        Batch.from_data_list([graph(changed, 0)]).to_dict()
    )
    torch.testing.assert_close(first[:, :5], second[:, :5], rtol=0, atol=1e-12)
    assert not torch.allclose(first[:, 5:], second[:, 5:])

    scales = first[:, 5:].square().sqrt().flatten()
    indices = torch.nonzero(scales > 0).flatten()
    model.shared_kernel.finalize_environment_paths(indices.tolist(), scales[indices].tolist())
    model.shared_kernel_config["environment_path_indices"] = indices.tolist()
    model.shared_kernel_config["environment_path_scales"] = scales[indices].tolist()
    np.testing.assert_array_equal(model.predict(atoms, 0), before)
    batch = Batch.from_data_list([graph(atoms, 0), graph(changed, 0)])
    cached = model.encode_readout_inputs(batch.to_dict())
    torch.testing.assert_close(model.readout_cached(*cached), model(batch.to_dict()))
    (model(batch.to_dict()) - 0.3).square().mean().backward()
    assert model.shared_kernel.environment_readout[0].weight.grad[:, -len(indices):].abs().sum() > 0

    path = tmp_path / "closed-path-input.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 0), model.predict(atoms, 0))


def test_fixed_basis_residual_zero_start_gradient_and_restore(model, atoms, tmp_path):
    model.configure_shared_kernel(
        {
            "num_radial": 4,
            "num_k": 5,
            "r_max": 4.0,
            "atomic_numbers": [1, 8],
            "environment_hidden_size": 7,
            "environment_geometry_frequencies": 2,
            "environment_path_frequencies": 2,
        }
    )
    before = model.predict(atoms, 1)
    model.requires_grad_(False)
    model.configure_residual_head(
        {"hidden_size": 7, "output_dim": 2},
        torch.eye(model.k_grid.numel(), dtype=model.k_grid.dtype)[:, :2],
    )
    np.testing.assert_array_equal(model.predict(atoms, 1), before)
    assert all(not p.requires_grad for p in model.shared_kernel.parameters())
    assert not model.residual_head.basis.requires_grad
    optimizer = torch.optim.AdamW(model.residual_head.parameters(), lr=0.01)
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    optimizer.zero_grad()
    (model(batch.to_dict()) - 0.3).square().mean().backward()
    assert model.residual_head.readout[-1].weight.grad.abs().sum() > 0
    assert model.residual_head.readout[0].weight.grad.abs().sum() == 0
    optimizer.step()
    optimizer.zero_grad()
    (model(batch.to_dict()) - 0.3).square().mean().backward()
    assert model.residual_head.readout[0].weight.grad[:, -40:].abs().sum() > 0

    path = tmp_path / "fixed-residual.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 1), model.predict(atoms, 1))


def test_path_phase_uses_histogram_nodes():
    active = ((3 * 2) * 16) + 5
    path = PathPhaseResidual(
        torch.linspace(0, 4, 9, dtype=torch.float64), [active], [1.0],
        weighting="per_leg", absorber_angle=True,
    )
    histogram = torch.zeros(1, 2, 5, 256, dtype=torch.float64)
    histogram[0, 0, 0, 100] = 1.0
    geometry = path.geometry_features(histogram)
    path.coefficients.data.fill_(1.0)
    expected = path.radial_interpolation[3, 100] * path.carrier[100, 0] * path.k_interpolation[5]
    torch.testing.assert_close(path(geometry)[0], expected)
    path(geometry).square().sum().backward()
    assert path.coefficients.grad.abs().sum() > 0


def test_conditional_path_phase_multiplies_each_gate_by_its_path_direction():
    grid = torch.linspace(0, 10, 201)
    weight = torch.zeros(2, 64)
    weight[0, 0] = 1
    weight[1, 1] = 1
    active = (3 * 2) * 16 + 5
    path = PathPhaseResidual(
        grid,
        [active],
        [2.0],
        {"gate_weight": weight, "gate_bias": [0.0, 0.0], "active": [0, 1], "scales": [3.0, 4.0]},
        weighting="per_leg", absorber_angle=True,
    )
    histogram = torch.zeros(2, 2, 5, 256)
    histogram[:, 0, 0, 100] = 1
    geometry = path.geometry_features(histogram)
    hidden = torch.zeros(2, 64)
    hidden[:, 0] = torch.tensor([1.0, 2.0])
    hidden[:, 1] = torch.tensor([2.0, -1.0])
    path.coefficients.data.fill_(2)
    path.condition_coefficients.data.copy_(torch.tensor([6.0, 8.0]))
    carrier = path.radial_interpolation[3, 100] * path.carrier[100, 0] * path.k_interpolation[5]
    expected = torch.stack((4 * carrier, (2 + 6 * 2 / 3 - 8 / 4) / 2 * carrier))
    torch.testing.assert_close(path(geometry, hidden), expected)
    path(geometry, hidden).square().sum().backward()
    assert path.gate.weight.grad.abs().sum() > 0


def test_scalar_features_and_batched_site_selection(model, atoms):
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    assert batch.absorber_index.tolist() == [1, 7]
    outputs = model.backbone(batch.to_dict(), compute_force=False)
    expected = extract_invariant(outputs["node_feats"], 2, 4, 1)
    selected = model.extract_features(batch.to_dict())
    torch.testing.assert_close(selected, expected[batch.absorber_index])
    assert selected.shape == (2, 8)
    assert not torch.allclose(selected[0], selected[1])
    prediction = model(batch.to_dict()).detach().numpy()
    np.testing.assert_allclose(prediction[0], model.predict(atoms, 1), atol=1e-10)
    np.testing.assert_allclose(prediction[1], model.predict(atoms, 3), atol=1e-10)


def test_translation_rotation_and_permutation(model, atoms):
    expected = model.predict(atoms, 1)
    transformed = atoms.copy()
    transformed.rotate(63, (1, 2, 3))
    transformed.translate([3.4, -1.7, 2.1])
    permutation = [2, 0, 3, 1]
    transformed = transformed[permutation]
    actual = model.predict(transformed, permutation.index(1))
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_structure_prediction_checks_checkpoint_absorber_element(model, atoms):
    model.protocol = {"EDGE": "K", "ABSORBER_Z": "8"}
    assert model.predict(atoms, 1).shape == (9,)
    with pytest.raises(ValueError, match="requires absorber atomic number 8"):
        model.predict(atoms, 0)


@pytest.mark.parametrize("mode", ["frozen", "full"])
def test_gradient_and_parameter_updates(model, atoms, mode):
    model.set_encoder_mode(mode)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-3,
    )
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    prediction = model(batch.to_dict())
    loss = SpectrumLoss(model.k_grid, s0=0.7, s2=3.2)
    loss(prediction, torch.ones_like(prediction)).backward()
    nonzero_gradients = {
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
    }
    optimizer.step()
    changed = set()
    for name, parameter in model.named_parameters():
        if not torch.equal(parameter, before[name]):
            changed.add(name)
        if not parameter.requires_grad:
            assert parameter.grad is None
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert any(name.startswith("readout.") for name in changed)
    assert any(name.startswith("readout.") for name in nonzero_gradients)
    if mode != "frozen":
        prefixes = ["backbone.interactions.1.", "backbone.products.1."]
        if mode == "full":
            prefixes += [
                "backbone.node_embedding.",
                "backbone.interactions.0.",
                "backbone.products.0.",
            ]
        for prefix in prefixes:
            assert any(name.startswith(prefix) for name in changed)
            assert any(name.startswith(prefix) for name in nonzero_gradients)
        assert all(not p.requires_grad for p in model.backbone.readouts.parameters())
    else:
        assert not any(name.startswith("backbone.") for name in changed)


def test_loss_matches_two_normalized_mses():
    k_grid = torch.tensor([0.0, 1.0, 2.0])
    prediction = torch.tensor([[1.0, -2.0, 3.0]])
    target = torch.tensor([[0.2, -1.0, -0.5]])
    error = prediction - target
    expected = (
        0.5 * error.square().mean() / 4
        + 0.5 * (k_grid.square() * error).square().mean() / 25
    )
    torch.testing.assert_close(
        SpectrumLoss(k_grid, 2.0, 5.0)(prediction, target), expected
    )
    with pytest.raises(ValueError, match="positive"):
        SpectrumLoss(k_grid, 0.0, 5.0)
    torch.testing.assert_close(
        SpectrumLoss([0, 1, 2], 0.5, 2.5)(prediction, target),
        SpectrumLoss(k_grid, 0.5, 2.5)(prediction, target),
    )


def test_weighted_r_loss_matches_direct_numpy_trapezoid():
    k_grid = np.linspace(0.0, 8.0, 17)
    target = np.stack((np.sin(k_grid), np.cos(k_grid) / 3))
    prediction = target + np.stack((k_grid / 30, -k_grid / 40))
    loss = WeightedRSpectrumLoss(torch.from_numpy(k_grid), s0=0.7, s2=3.2, s_r=1.3)
    r_grid = loss.r_grid.numpy()
    residual = prediction - target
    transform = np.trapz(
        (k_grid**2 * np.hanning(k_grid.size) * residual)[:, :, None]
        * np.exp(2j * np.outer(k_grid, r_grid))[None],
        x=k_grid,
        axis=1,
    ) / np.sqrt(2 * np.pi)
    weights = 2 ** (-r_grid / 2.0)
    expected = np.mean(np.sum(weights * np.abs(transform) ** 2, axis=1)) / (
        weights.sum() * 1.3**2
    )
    torch.testing.assert_close(
        loss.r_loss(torch.from_numpy(prediction), torch.from_numpy(target)),
        torch.tensor(expected, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )


def test_weighted_r_loss_uses_global_train_scale_and_has_finite_gradients():
    k_grid = torch.linspace(0.0, 6.0, 13, dtype=torch.float64)
    target = torch.stack((torch.sin(k_grid), 0.3 * torch.cos(1.7 * k_grid)))
    s_r = WeightedRSpectrumLoss.training_scale(target, k_grid)
    r_grid = np.linspace(0.0, 10.0, 1001)
    target_np = target.numpy()
    transform = np.trapz(
        (k_grid.numpy() ** 2 * np.hanning(k_grid.numel()) * target_np)[:, :, None]
        * np.exp(2j * np.outer(k_grid.numpy(), r_grid))[None],
        x=k_grid.numpy(),
        axis=1,
    ) / np.sqrt(2 * np.pi)
    weights = 2 ** (-r_grid / 2.0)
    expected_scale = np.sqrt(
        np.mean(np.sum(weights * np.abs(transform) ** 2, axis=1)) / weights.sum()
    )
    assert s_r == pytest.approx(expected_scale)

    loss = WeightedRSpectrumLoss(k_grid, s0=0.7, s2=3.2, s_r=s_r)
    torch.testing.assert_close(
        loss.r_loss(target, target), torch.zeros((), dtype=target.dtype)
    )
    zero_prediction = torch.zeros_like(target)
    reversed_prediction = (-target).requires_grad_()
    assert loss.r_loss(reversed_prediction, target) > loss.r_loss(
        zero_prediction, target
    )
    loss(reversed_prediction, target).backward()
    assert torch.isfinite(reversed_prediction.grad).all()


def test_far_training_uses_fixed_dataset_power_and_preserves_old_loss():
    k_grid = torch.linspace(0, 10, 51, dtype=torch.float64)
    target = torch.stack(
        [torch.sin(k_grid * factor) for factor in (0.8, 1.1, 1.4)]
    )
    prediction = (target + 0.1 * torch.cos(k_grid)[None]).requires_grad_()
    loss = WeightedRSpectrumLoss(k_grid, s0=1.0, s2=1.0, s_r=1.0)
    old = loss(prediction, target)
    denominators = loss.far_band_power(target).mean(dim=0)
    loss.configure_far_training(denominators)
    torch.testing.assert_close(loss(prediction, target), old)
    torch.testing.assert_close(
        loss.far_loss(target, target), torch.zeros((), dtype=target.dtype)
    )
    whole = loss.far_loss(prediction, target)
    batched = (
        loss.far_loss(prediction[:1], target[:1])
        + 2 * loss.far_loss(prediction[1:], target[1:])
    ) / 3
    torch.testing.assert_close(whole, batched)
    loss.far_weight = 1.0
    loss(prediction, target).backward()
    assert torch.count_nonzero(prediction.grad) > 0


@pytest.mark.parametrize("mode", ["frozen", "full"])
def test_complete_checkpoint_restore_and_foundation_rebuild(
    model, atoms, tmp_path, mode
):
    foundation_path = tmp_path / "foundation.model"
    torch.save(model.backbone, foundation_path)
    rebuilt = load_foundation(foundation_path, dtype=torch.float64)
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(rebuilt.state_dict()[name], value, rtol=0, atol=0)
    model.set_encoder_mode(mode)
    model.cluster_radius = 5.0
    expected = model.predict(atoms, 1)
    path = tmp_path / "spectrum.pt"
    save_spectrum_model(model, path, {"s0": 0.7, "s2": 3.2}, {"seed": 19})
    foundation_path.unlink()
    restored, metadata = load_spectrum_model(path)
    assert metadata == {"seed": 19, "loss_scales": {"s0": 0.7, "s2": 3.2}}
    assert restored.protocol == model.protocol
    assert restored.cluster_radius == 5.0
    assert restored.encoder_mode == mode
    assert {
        name
        for name, parameter in restored.named_parameters()
        if parameter.requires_grad
    } == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    torch.testing.assert_close(restored.k_grid, model.k_grid, rtol=0, atol=0)
    np.testing.assert_allclose(restored.predict(atoms, 1), expected, rtol=0, atol=0)


def test_geometry_zero_start_and_nonzero_invariance(model, atoms):
    expected = model.predict(atoms, 1)
    model.configure_geometry_branch({"kind": "fourier"})
    np.testing.assert_array_equal(model.predict(atoms, 1), expected)
    branch = model.geometry_branch
    assert branch.frequencies.dtype == torch.float64
    torch.testing.assert_close(branch.frequencies, torch.arange(1, 17).double())
    with torch.no_grad():
        branch.readout[-1].weight.normal_(std=0.01)
    nonzero = model.predict(atoms, 1)
    assert not np.allclose(nonzero, expected)
    transformed = atoms.copy()
    transformed.rotate(63, (1, 2, 3))
    transformed.translate([3.4, -1.7, 2.1])
    permutation = [2, 0, 3, 1]
    transformed = transformed[permutation]
    np.testing.assert_allclose(
        model.predict(transformed, permutation.index(1)),
        nonzero,
        rtol=1e-8,
        atol=1e-10,
    )
    batch = Batch.from_data_list([graph(atoms, 1), graph(transformed, 2)])
    predictions = model(batch.to_dict()).detach().numpy()
    np.testing.assert_allclose(predictions[0], nonzero, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        predictions[1], model.predict(transformed, 2), rtol=1e-8, atol=1e-10
    )


def test_geometry_element_pooling_empty_neighbours_and_cutoff(model):
    model.configure_geometry_branch(
        {"kind": "fourier", "num_frequencies": 2, "max_frequency": 2.0}
    )
    branch = model.geometry_branch
    with torch.no_grad():
        branch.element_embedding.weight.zero_()
        branch.element_embedding.weight[0, 0] = 1
        branch.element_embedding.weight[1, 1] = 1
    pair = Atoms(numbers=[1, 8, 1], positions=[[0, 0, 0], [1, 0, 0], [0, 2, 0]])
    single = Atoms(numbers=[8], positions=[[8, 9, 10]])
    batch = Batch.from_data_list([graph(pair, 0), graph(single, 0)])
    encoded = branch.encode(
        batch.to_dict(), model.backbone.r_max, model.backbone.radial_embedding.cutoff_fn
    ).reshape(2, 6, 8)
    cutoff = model.backbone.radial_embedding.cutoff_fn
    # Constant radial channel retains each element's weighted coordination.
    torch.testing.assert_close(
        encoded[0, 0, :2], cutoff(torch.tensor([2.0, 1.0], dtype=torch.float64))
    )
    assert torch.count_nonzero(encoded[1]) == 0
    gradients, norms = [], []
    for delta in (1e-3, 1e-4, -1e-4):
        boundary = Atoms(numbers=[1, 8], positions=[[0, 0, 0], [4 - delta, 0, 0]])
        data = Batch.from_data_list([graph(boundary, 0)]).to_dict()
        data["positions"].requires_grad_()
        values = branch.encode(data, model.backbone.r_max, cutoff)
        derivative = torch.autograd.grad(values.sum(), data["positions"])[0]
        gradients.append(derivative.abs().max().item())
        norms.append(values.abs().max().item())
    assert norms[1] < norms[0] / 100
    assert gradients[1] < gradients[0] / 10
    assert norms[2] == gradients[2] == 0


def test_geometry_two_step_updates_and_checkpoint(model, atoms, tmp_path):
    model.configure_geometry_branch({"kind": "fourier"})
    model.set_encoder_mode("full")
    batch = Batch.from_data_list([graph(atoms, 1), graph(atoms, 3)])
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0
    )
    active = set()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch.to_dict())
        (prediction - 1).square().mean().backward()
        active.update(
            name
            for name, p in model.named_parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        optimizer.step()
    for prefix in (
        "geometry_branch.element_embedding.",
        "geometry_branch.readout.0.",
        "geometry_branch.readout.2.",
        "readout.",
        "backbone.node_embedding.",
        "backbone.interactions.0.",
    ):
        assert any(name.startswith(prefix) for name in active)
        assert any(
            name.startswith(prefix) and not torch.equal(p, before[name])
            for name, p in model.named_parameters()
        )
    expected = model.predict(atoms, 1)
    path = tmp_path / "geometry.pt"
    save_spectrum_model(model, path, {"s0": 1.0, "s2": 1.0}, {})
    restored, _ = load_spectrum_model(path)
    np.testing.assert_array_equal(restored.predict(atoms, 1), expected)
    restored.configure_geometry_branch({"kind": "fourier"})
    np.testing.assert_array_equal(restored.predict(atoms, 1), expected)
    with pytest.raises(ValueError, match="conflicts"):
        restored.configure_geometry_branch({"num_frequencies": 8})
    with pytest.raises(ValueError, match="conflicts"):
        restored.configure_geometry_branch(None)
    restored.float()
    assert restored.geometry_branch.frequencies.dtype == torch.float32


@pytest.mark.parametrize(
    "config",
    [
        {"kind": "invalid"},
        {"num_frequencies": 0},
        {"max_frequency": float("nan")},
        {"max_frequency": 0.5},
        {"hidden_size": 12},
        {"typo": 16},
    ],
)
def test_geometry_rejects_invalid_settings(model, config):
    with pytest.raises(ValueError, match="geometry_branch"):
        model.configure_geometry_branch(config)
