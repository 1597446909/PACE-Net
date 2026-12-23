"""A low-capacity, shared radial scattering residual learned from total spectra."""

import numpy as np
import torch

from pace_net.modules.spectrum_path import path_geometry_histogram
from mace.tools.scatter import scatter_sum


class SharedRadialKernel(torch.nn.Module):
    """Element/radius/k kernel with an optional environment correction.

    The shared coefficients provide the reference kernel.  When configured,
    absorber features generate a zero-start correction while atomic distances
    still determine the oscillatory phase exactly.  These are effective total-
    spectrum corrections, not identifiable FEFF path amplitudes.
    """

    def __init__(self, backbone_elements, feature_dim, k_grid, config):
        super().__init__()
        self.config = dict(config)
        self.r_max = config["r_max"]
        self.cutoff_width = config["cutoff_width"]
        elements = config["atomic_numbers"]
        self.register_buffer("atomic_numbers", torch.tensor(elements, dtype=torch.long))
        self.register_buffer(
            "element_mapping",
            torch.tensor(
                [elements.index(z) if z in elements else -1 for z in backbone_elements],
                dtype=torch.long,
            ),
        )
        self.register_buffer("k_grid", k_grid.detach().clone())
        self.register_buffer(
            "radial_nodes",
            torch.linspace(0, self.r_max, config["num_radial"], dtype=k_grid.dtype),
        )
        control_k = torch.linspace(
            k_grid[0],
            k_grid[-1],
            config["num_k"],
            dtype=k_grid.dtype,
            device=k_grid.device,
        )
        self.register_buffer("control_k", control_k)
        self.register_buffer(
            "k_interpolation",
            (
                1 - (control_k[:, None] - k_grid).abs() / (control_k[1] - control_k[0])
            ).clamp_min(0),
        )
        self.coefficients = torch.nn.Parameter(
            k_grid.new_zeros(len(elements), 2, config["num_radial"], config["num_k"])
        )
        self.environment_readout = None
        self.register_buffer("environment_frequencies", None)
        self.register_buffer("path_indices", None)
        self.register_buffer("path_scales", None)
        self.path_frequencies = None
        if config["environment_hidden_size"] is not None:
            self.configure_environment(feature_dim, config["environment_hidden_size"])
        if config.get("environment_geometry_frequencies") is not None:
            self.configure_environment_geometry(config["environment_geometry_frequencies"])
        if config.get("environment_path_frequencies") is not None:
            self.configure_environment_paths(
                config["environment_path_frequencies"],
                config.get("environment_path_indices"),
                config.get("environment_path_scales"),
            )

    def configure_environment(self, feature_dim, hidden_size):
        """Attach the zero-start environment-dependent kernel correction."""
        if self.environment_readout is not None:
            raise ValueError("environment correction is already configured")
        output_dim = self.coefficients.numel()
        self.environment_readout = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, hidden_size),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_size, output_dim),
        ).to(device=self.coefficients.device, dtype=self.coefficients.dtype)
        torch.nn.init.zeros_(self.environment_readout[-1].weight)
        torch.nn.init.zeros_(self.environment_readout[-1].bias)

    def configure_environment_geometry(self, num_frequencies):
        """Add fixed 9 Å radial features without changing the old prediction."""
        old = self.environment_readout[0]
        expanded = torch.nn.Linear(
            old.in_features + 1 + 2 * num_frequencies,
            old.out_features,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        with torch.no_grad():
            expanded.weight[:, : old.in_features].copy_(old.weight)
            expanded.weight[:, old.in_features :].zero_()
            expanded.bias.copy_(old.bias)
        self.environment_readout[0] = expanded
        self.environment_frequencies = torch.arange(
            1, num_frequencies + 1, device=old.weight.device, dtype=old.weight.dtype
        )
        self.config["environment_geometry_frequencies"] = num_frequencies

    def configure_environment_paths(self, num_frequencies, indices=None, scales=None):
        """Append closed-path geometry without changing the current prediction."""
        old = self.environment_readout[0]
        count = 2 * 4 * (1 + 2 * num_frequencies)
        selected = list(range(count)) if indices is None else indices
        expanded = torch.nn.Linear(
            old.in_features + len(selected),
            old.out_features,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        with torch.no_grad():
            expanded.weight[:, : old.in_features].copy_(old.weight)
            expanded.weight[:, old.in_features :].zero_()
            expanded.bias.copy_(old.bias)
        self.environment_readout[0] = expanded
        self.path_frequencies = num_frequencies
        self.path_indices = torch.tensor(selected, device=old.weight.device)
        self.path_scales = torch.tensor(
            [1.0] * len(selected) if scales is None else scales,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        nodes = np.linspace(0.0, self.r_max, 256)
        phase = 2 * np.pi * np.outer(nodes / self.r_max, np.arange(1, num_frequencies + 1))
        self.path_basis = np.concatenate(
            (nodes[:, None] / self.r_max, np.sin(phase), np.cos(phase)), axis=1
        ).astype(np.float32)
        self.config["environment_path_frequencies"] = num_frequencies
        self.config["environment_path_indices"] = indices
        self.config["environment_path_scales"] = scales

    def finalize_environment_paths(self, indices, scales):
        """Remove train-zero columns and fix train-only RMS scaling."""
        old = self.environment_readout[0]
        original_count = 2 * 4 * (1 + 2 * self.path_frequencies)
        original_input = old.in_features - original_count
        retained = torch.tensor(indices, device=old.weight.device)
        narrowed = torch.nn.Linear(
            original_input + len(indices),
            old.out_features,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        with torch.no_grad():
            narrowed.weight[:, :original_input].copy_(old.weight[:, :original_input])
            narrowed.weight[:, original_input:].copy_(old.weight[:, original_input + retained])
            narrowed.bias.copy_(old.bias)
        self.environment_readout[0] = narrowed
        self.path_indices = retained
        self.path_scales = torch.as_tensor(scales, device=old.weight.device, dtype=old.weight.dtype)
        self.config["environment_path_indices"] = list(indices)
        self.config["environment_path_scales"] = list(scales)

    def encode_environment_paths(self, data):
        positions = data["positions"].detach().cpu().numpy()
        batches = data["batch"].detach().cpu().numpy()
        absorbers = data["absorber_index"].detach().cpu().numpy()
        paths = []
        for batch_index, absorber in enumerate(absorbers):
            atom_indices = np.flatnonzero(batches == batch_index)
            histogram, _ = path_geometry_histogram(
                positions[atom_indices],
                int(np.searchsorted(atom_indices, absorber)),
                r_max=self.r_max,
                num_radial=256,
            )
            paths.append(np.einsum("mcj,jf->mcf", histogram[1:], self.path_basis).ravel())
        raw = torch.as_tensor(np.stack(paths), device=self.path_scales.device, dtype=self.path_scales.dtype)
        return raw[:, self.path_indices] / self.path_scales

    def encode_environment_radial(self, data):
        batch = data["batch"]
        absorbers = data["absorber_index"]
        centres = absorbers[batch]
        distances = torch.linalg.vector_norm(
            data["positions"] - data["positions"][centres], dim=-1
        )
        selected = (torch.arange(batch.numel(), device=batch.device) != centres) & (
            distances < self.r_max
        )
        radii = distances[selected]
        x = radii[:, None] / self.r_max
        phase = 2 * torch.pi * x * self.environment_frequencies
        basis = torch.cat((x, phase.sin(), phase.cos()), dim=-1)
        t = ((radii - (self.r_max - self.cutoff_width)) / self.cutoff_width).clamp(0, 1)
        cutoff = (1 - t) ** 3 * (1 + 3 * t + 6 * t**2)
        radial = scatter_sum(
            basis * cutoff[:, None], batch[selected], dim=0, dim_size=absorbers.numel()
        )
        return radial

    def encode_environment_geometry(self, data):
        radial = self.encode_environment_radial(data)
        if self.path_frequencies is None:
            return radial
        return torch.cat((radial, self.encode_environment_paths(data)), dim=-1)

    def encode(self, data):
        """Geometry-only basis; safe to cache while training the coefficients."""
        batch = data["batch"]
        absorbers = data["absorber_index"]
        centres = absorbers[batch]
        distances = torch.linalg.vector_norm(
            data["positions"] - data["positions"][centres], dim=-1
        )
        selected = torch.arange(batch.numel(), device=batch.device) != centres
        selected &= distances < self.r_max
        radii = distances[selected]
        species = self.element_mapping[data["node_attrs"][selected].argmax(dim=-1)]
        if torch.any(species < 0):
            raise ValueError(
                "shared_kernel encountered an element absent from its training elements"
            )
        radial = (
            1
            - (radii[:, None] - self.radial_nodes).abs()
            / (self.radial_nodes[1] - self.radial_nodes[0])
        ).clamp_min(0)
        t = ((radii - (self.r_max - self.cutoff_width)) / self.cutoff_width).clamp(0, 1)
        cutoff = (1 - t) ** 3 * (1 + 3 * t + 6 * t**2)
        phase = 2 * radii[:, None] * self.k_grid
        oscillation = torch.stack((phase.sin(), phase.cos()), dim=1)
        contribution = (
            (cutoff / radii.square())[:, None, None, None]
            * radial[:, None, :, None]
            * oscillation[:, :, None, :]
        )
        count = self.atomic_numbers.numel()
        summed = scatter_sum(
            contribution,
            batch[selected] * count + species,
            dim=0,
            dim_size=absorbers.numel() * count,
        )
        return summed.reshape(
            absorbers.numel(), count, 2, self.radial_nodes.numel(), self.k_grid.numel()
        )

    def forward(self, encoded, features=None):
        coefficients = self.coefficients.unsqueeze(0)
        if self.environment_readout is not None:
            if features is None:
                raise ValueError("environment correction requires absorber features")
            correction = self.environment_readout(features).reshape(
                features.shape[0], *self.coefficients.shape
            )
            coefficients = coefficients + correction
        coefficients = coefficients @ self.k_interpolation
        return (encoded * coefficients).sum(dim=(1, 2, 3))
