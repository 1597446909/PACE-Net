"""Effective EXAFS contributions summed over two- to four-leg paths."""

from __future__ import annotations

import numpy as np
import torch


class PathPhaseResidual(torch.nn.Module):
    """Shared path amplitudes with geometry-fixed sin/cos phase carriers."""

    def __init__(self, k_grid, active, scales, condition=None, weighting="effective_radius", absorber_angle=False):
        super().__init__()
        self.weighting = weighting
        self.absorber_angle = absorber_angle
        self.num_shapes = 5 if absorber_angle else 4
        grid = torch.as_tensor(k_grid)
        radial = torch.linspace(0.0, 9.0, 256, dtype=grid.dtype, device=grid.device)
        r_control = torch.linspace(0.0, 9.0, 8, dtype=grid.dtype, device=grid.device)
        k_control = torch.linspace(0.0, 10.0, 16, dtype=grid.dtype, device=grid.device)
        self.register_buffer(
            "radial_interpolation",
            (1.0 - (radial[None] - r_control[:, None]).abs() / (9.0 / 7.0)).clamp_min(0.0),
        )
        self.register_buffer(
            "k_interpolation",
            (1.0 - (grid[None] - k_control[:, None]).abs() / (10.0 / 15.0)).clamp_min(0.0),
        )
        phase = 2.0 * radial[:, None] * grid[None]
        self.register_buffer("carrier", torch.stack((phase.sin(), phase.cos()), dim=1))
        self.register_buffer("active", torch.as_tensor(active, dtype=torch.long))
        self.register_buffer("scales", torch.as_tensor(scales, dtype=grid.dtype))
        self.coefficients = torch.nn.Parameter(grid.new_zeros(len(active)))
        if condition is not None:
            self.gate = torch.nn.Linear(64, 2, device=grid.device, dtype=grid.dtype)
            with torch.no_grad():
                self.gate.weight.copy_(torch.as_tensor(condition["gate_weight"], dtype=grid.dtype))
                self.gate.bias.copy_(torch.as_tensor(condition["gate_bias"], dtype=grid.dtype))
            self.register_buffer("condition_active", torch.as_tensor(condition["active"], dtype=torch.long))
            self.register_buffer("condition_scales", torch.as_tensor(condition["scales"], dtype=grid.dtype))
            self.condition_coefficients = torch.nn.Parameter(grid.new_zeros(len(condition["active"])))

    def histograms(self, data):
        positions = data["positions"].detach().cpu().numpy()
        batches = data["batch"].detach().cpu().numpy()
        absorbers = data["absorber_index"].detach().cpu().numpy()
        result = []
        for batch_index, absorber in enumerate(absorbers):
            atom_indices = np.flatnonzero(batches == batch_index)
            histogram, _ = path_geometry_histogram(
                positions[atom_indices],
                int(np.searchsorted(atom_indices, absorber)),
                r_max=9.0,
                num_radial=256,
                weighting=self.weighting,
                absorber_angle=self.absorber_angle,
            )
            result.append(histogram[1:])
        return torch.as_tensor(np.stack(result), device=self.carrier.device, dtype=self.carrier.dtype)

    def geometry_features(self, histograms):
        weighted = torch.einsum("bmcr,lr->bmclr", histograms, self.radial_interpolation)
        return torch.einsum("bmclr,rqk->bmclqk", weighted, self.carrier)

    def encode(self, data):
        return self.geometry_features(self.histograms(data))

    def forward(self, geometry_features, hidden=None):
        coefficient_count = 2 * self.num_shapes * 8 * 2 * 16
        if not hasattr(self, "gate"):
            coefficients = torch.zeros(
                coefficient_count, device=self.coefficients.device, dtype=self.coefficients.dtype
            ).scatter(0, self.active, self.coefficients / self.scales)
            coefficients = coefficients.reshape(2, self.num_shapes, 8, 2, 16)
        else:
            gates = self.gate(hidden)
            condition = torch.zeros(
                2 * self.active.numel(), device=gates.device, dtype=gates.dtype
            ).scatter(0, self.condition_active, self.condition_coefficients / self.condition_scales)
            condition = condition.reshape(2, -1)
            active_coefficients = (
                self.coefficients[None] + torch.einsum("br,ra->ba", gates, condition)
            ) / self.scales[None]
            coefficients = torch.zeros(
                gates.shape[0], coefficient_count, device=gates.device, dtype=gates.dtype
            ).scatter(1, self.active[None].expand(gates.shape[0], -1), active_coefficients)
            coefficients = coefficients.reshape(-1, 2, self.num_shapes, 8, 2, 16)
            return torch.einsum(
                "bmclqk,bmclqt,tk->bk",
                geometry_features,
                coefficients,
                self.k_interpolation,
            )
        return torch.einsum(
            "bmclqk,mclqt,tk->bk",
            geometry_features,
            coefficients,
            self.k_interpolation,
        )


def path_geometry_histogram(
    positions: np.ndarray,
    absorber_index: int,
    r_max: float = 9.0,
    num_radial: int = 256,
    weighting: str = "effective_radius",
    absorber_angle: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate reversal-equivalent closed paths into invariant geometry bins.

    The four shape channels are constant, mean turning cosine, product of
    turning cosines, and the coefficient of variation of leg lengths.
    """
    positions = np.asarray(positions, dtype=np.float64)
    # A closed path with length <= 2*r_max cannot visit an atom beyond r_max.
    keep = np.flatnonzero(
        np.linalg.norm(positions - positions[absorber_index], axis=1) <= r_max
    )
    absorber_index = int(np.searchsorted(keep, absorber_index))
    positions = positions[keep]
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1
    )
    radii = distances[absorber_index]
    atom_indices = np.arange(len(positions))
    endpoints = atom_indices[atom_indices != absorber_index]
    histogram = np.zeros((3, 5 if absorber_angle else 4, num_radial), dtype=np.float32)
    counts = np.zeros(3, dtype=np.int64)

    def add_paths(leg_channel, effective_radius, cosines, leg_lengths, degeneracy, absorber_cosine=None):
        selected = effective_radius <= r_max
        effective_radius = effective_radius[selected]
        if not effective_radius.size:
            return
        cosines = cosines[selected]
        leg_lengths = leg_lengths[selected]
        degeneracy = degeneracy[selected]
        counts[leg_channel] += int(degeneracy.sum())

        mean_cosine = cosines.mean(axis=1)
        shape = np.stack(
            (
                np.ones_like(mean_cosine),
                mean_cosine,
                cosines.prod(axis=1),
                leg_lengths.std(axis=1) / leg_lengths.mean(axis=1),
            ),
            axis=1,
        )
        if absorber_angle:
            shape = np.column_stack((shape, absorber_cosine[selected]))
        coordinate = effective_radius * (num_radial - 1) / r_max
        left = np.minimum(coordinate.astype(np.int64), num_radial - 2)
        fraction = coordinate - left
        weight = (
            degeneracy / np.square(effective_radius)
            if weighting == "effective_radius"
            else degeneracy / leg_lengths.prod(axis=1)
        )
        for shape_channel in range(shape.shape[1]):
            values = weight * shape[:, shape_channel]
            np.add.at(
                histogram[leg_channel, shape_channel],
                left,
                values * (1.0 - fraction),
            )
            np.add.at(
                histogram[leg_channel, shape_channel],
                left + 1,
                values * fraction,
            )

    # a -> i -> a.  This path is identical to its reverse.
    r = radii[endpoints]
    add_paths(
        0,
        r,
        -np.ones((len(endpoints), 1)),
        np.stack((r, r), axis=1),
        np.ones(len(endpoints)),
        np.ones(len(endpoints)) if absorber_angle else None,
    )

    # a -> i -> j -> a.  Keep one orientation and use degeneracy two.
    left, right = np.triu_indices(len(endpoints), 1)
    i, j = endpoints[left], endpoints[right]
    dij = distances[i, j]
    leg_lengths = np.stack((radii[i], dij, radii[j]), axis=1)
    incoming_i = positions[i] - positions[absorber_index]
    outgoing_i = positions[j] - positions[i]
    incoming_j = outgoing_i
    outgoing_j = positions[absorber_index] - positions[j]
    cosines = np.stack(
        (
            np.einsum("ij,ij->i", incoming_i, outgoing_i)
            / (radii[i] * dij),
            np.einsum("ij,ij->i", incoming_j, outgoing_j)
            / (dij * radii[j]),
        ),
        axis=1,
    )
    add_paths(
        1,
        leg_lengths.sum(axis=1) / 2.0,
        cosines,
        leg_lengths,
        np.full(len(i), 2.0),
        (
            np.einsum("ij,ij->i", incoming_i, positions[j] - positions[absorber_index])
            / (radii[i] * radii[j])
            if absorber_angle else None
        ),
    )

    # a -> i -> j -> l -> a.  j may be a and i may equal l.  For each
    # middle atom, i <= l selects one member of a reversal pair.
    for j in atom_indices:
        available = endpoints[endpoints != j]
        left, right = np.triu_indices(len(available))
        i, l = available[left], available[right]
        dij = distances[i, j]
        djl = distances[j, l]
        leg_lengths = np.stack((radii[i], dij, djl, radii[l]), axis=1)
        selected = leg_lengths.sum(axis=1) <= 2.0 * r_max
        i, l = i[selected], l[selected]
        leg_lengths = leg_lengths[selected]
        if not len(i):
            continue
        incoming_i = positions[i] - positions[absorber_index]
        outgoing_i = positions[j] - positions[i]
        incoming_j = outgoing_i
        outgoing_j = positions[l] - positions[j]
        incoming_l = outgoing_j
        outgoing_l = positions[absorber_index] - positions[l]
        cosines = np.stack(
            (
                np.einsum("ij,ij->i", incoming_i, outgoing_i)
                / leg_lengths[:, 0:2].prod(axis=1),
                np.einsum("ij,ij->i", incoming_j, outgoing_j)
                / leg_lengths[:, 1:3].prod(axis=1),
                np.einsum("ij,ij->i", incoming_l, outgoing_l)
                / leg_lengths[:, 2:4].prod(axis=1),
            ),
            axis=1,
        )
        add_paths(
            2,
            leg_lengths.sum(axis=1) / 2.0,
            cosines,
            leg_lengths,
            np.where(i == l, 1.0, 2.0),
            (
                np.einsum("ij,ij->i", incoming_i, positions[l] - positions[absorber_index])
                / (radii[i] * radii[l])
                if absorber_angle else None
            ),
        )
    return histogram, counts


def path_geometry_records(positions, absorber_index, r_max=9.0, num_radial=256):
    """Three- and four-leg representative paths before geometry aggregation."""
    positions = np.asarray(positions, dtype=np.float64)
    # Apply the same path bound before constructing pairwise distances.
    keep = np.flatnonzero(
        np.linalg.norm(positions - positions[absorber_index], axis=1) <= r_max
    )
    absorber_index = int(np.searchsorted(keep, absorber_index))
    positions = positions[keep]
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1
    )
    radii = distances[absorber_index]
    endpoints = np.arange(len(positions))
    endpoints = endpoints[endpoints != absorber_index]

    def record(lengths, diagonals, degeneracy):
        radius = lengths.sum(axis=1) / 2.0
        selected = radius <= r_max
        lengths, radius, degeneracy = lengths[selected], radius[selected], degeneracy[selected]
        geometry = lengths if diagonals is None else np.column_stack((lengths, diagonals[selected]))
        coordinate = radius * (num_radial - 1) / r_max
        node = np.minimum(coordinate.astype(np.int32), num_radial - 2)
        return {
            "x": (geometry / 9.0).astype(np.float32),
            "weight": (degeneracy / lengths.prod(axis=1)).astype(np.float32),
            "node": node,
            "fraction": (coordinate - node).astype(np.float32),
        }

    left, right = np.triu_indices(len(endpoints), 1)
    i, j = endpoints[left], endpoints[right]
    three_lengths = np.column_stack((radii[i], distances[i, j], radii[j]))
    three = record(three_lengths, None, np.full(len(i), 2.0))

    four_parts = []
    for j in range(len(positions)):
        available = endpoints[endpoints != j]
        left, right = np.triu_indices(len(available))
        i, l = available[left], available[right]
        lengths = np.column_stack((radii[i], distances[i, j], distances[j, l], radii[l]))
        diagonals = np.column_stack((np.full(len(i), radii[j]), distances[i, l]))
        four_parts.append(record(lengths, diagonals, np.where(i == l, 1.0, 2.0)))
    four = {
        key: np.concatenate([part[key] for part in four_parts]) for key in three
    }
    return three, four


