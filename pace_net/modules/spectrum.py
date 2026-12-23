"""Absorber-site spectra from the invariant features of a MACE encoder."""

import math
from contextlib import nullcontext
from pathlib import Path

import torch
from mace.modules.models import ScaleShiftMACE
from e3nn import o3
from pace_net.modules.spectrum_kernel import SharedRadialKernel
from pace_net.modules.spectrum_path import PathPhaseResidual
from pace_net.modules.spectrum_path_vertex import PathVertexKernel
from mace.tools.scatter import scatter_sum
from mace.tools.scripts_utils import extract_config_mace_model


class GeometryFourierBranch(torch.nn.Module):
    """Invariant absorber-centred radial features and a zero-start residual."""

    def __init__(self, num_elements, scalar_dim, spectrum_dim, config):
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.linspace(1.0, config["max_frequency"], config["num_frequencies"]),
        )
        self.element_embedding = torch.nn.Embedding(
            num_elements, config["element_embedding_dim"]
        )
        geometry_dim = (2 + 2 * config["num_frequencies"]) * config[
            "element_embedding_dim"
        ]
        self.readout = torch.nn.Sequential(
            torch.nn.Linear(scalar_dim + geometry_dim, config["hidden_size"]),
            torch.nn.SiLU(),
            torch.nn.Linear(config["hidden_size"], spectrum_dim),
        )
        torch.nn.init.zeros_(self.readout[-1].weight)
        torch.nn.init.zeros_(self.readout[-1].bias)

    def encode(self, data, r_max, cutoff_fn):
        batch = data["batch"]
        absorbers = data["absorber_index"]
        centres = absorbers[batch]
        neighbours = torch.arange(batch.numel(), device=batch.device) != centres
        distances = torch.linalg.vector_norm(
            data["positions"][neighbours] - data["positions"][centres[neighbours]],
            dim=-1,
            keepdim=True,
        )
        x = distances / r_max
        phase = 2 * torch.pi * x * self.frequencies
        basis = torch.cat(
            (
                torch.ones_like(x),
                x,
                torch.stack((phase.sin(), phase.cos()), -1).flatten(1),
            ),
            dim=-1,
        )
        elements = data["node_attrs"][neighbours] @ self.element_embedding.weight
        # Embedding before summing is the same linear contraction as summing
        # by element first, without allocating a node x basis x element tensor.
        contributions = (basis * cutoff_fn(distances)).unsqueeze(
            -1
        ) * elements.unsqueeze(1)
        return scatter_sum(
            contributions, batch[neighbours], dim=0, dim_size=absorbers.numel()
        ).flatten(1)

    def forward(self, features, data, r_max, cutoff_fn):
        geometry = self.encode(data, r_max, cutoff_fn)
        return self.readout(torch.cat((features, geometry), dim=-1))


class SpectrumResidualHead(torch.nn.Module):
    """Zero-start spectrum correction in a fixed output basis."""

    def __init__(self, input_dim, hidden_size, basis):
        super().__init__()
        self.register_buffer("basis", basis.detach().clone())
        self.readout = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_size),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_size, basis.shape[1]),
        )
        torch.nn.init.zeros_(self.readout[-1].weight)
        torch.nn.init.zeros_(self.readout[-1].bias)

    def forward(self, inputs, return_hidden=False):
        hidden = self.readout[1](self.readout[0](inputs))
        spectrum = self.readout[2](hidden) @ self.basis.T
        return (spectrum, hidden) if return_hidden else spectrum


class AtomicSpectrumMACE(torch.nn.Module):
    """Read the even scalar channels at one designated atom per graph."""

    def __init__(
        self,
        backbone,
        k_grid,
        hidden_sizes=(256, 256),
        protocol=None,
        cluster_radius=None,
        geometry_branch=None,
        shared_kernel=None,
        residual_head=None,
        path_phase=None,
        path_kernel=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_sizes = tuple(hidden_sizes)
        self.protocol = protocol
        self.cluster_radius = cluster_radius
        parameter = next(backbone.parameters())
        self.register_buffer(
            "k_grid",
            torch.as_tensor(k_grid, dtype=parameter.dtype, device=parameter.device),
        )
        if (
            self.k_grid.ndim != 1
            or self.k_grid.numel() == 0
            or not torch.isfinite(self.k_grid).all()
            or not torch.all(self.k_grid[1:] > self.k_grid[:-1])
        ):
            raise ValueError("k_grid must be a finite, strictly increasing 1D grid")

        # forward concatenates each product's output, whose irreps need not
        # share the same width (the final layer is usually scalar only).
        indices = []
        offset = 0
        for product in backbone.products:
            irreps = o3.Irreps(product.linear.irreps_out)
            for (_, irrep), component in zip(irreps, irreps.slices()):
                if irrep == o3.Irrep("0e"):
                    indices.extend(
                        range(offset + component.start, offset + component.stop)
                    )
            offset += irreps.dim
        if not indices:
            raise ValueError("The encoder has no 0e features for a scalar spectrum")
        self.register_buffer(
            "scalar_indices",
            torch.tensor(indices, dtype=torch.long, device=parameter.device),
        )
        layers = []
        width = len(indices)
        for hidden in self.hidden_sizes:
            layers.extend([torch.nn.Linear(width, hidden), torch.nn.SiLU()])
            width = hidden
        layers.append(torch.nn.Linear(width, self.k_grid.numel()))
        self.readout = torch.nn.Sequential(*layers).to(
            device=parameter.device, dtype=parameter.dtype
        )
        self.geometry_branch = None
        self.geometry_config = None
        self.shared_kernel = None
        self.shared_kernel_config = None
        self.residual_head = None
        self.residual_config = None
        self.path_phase = None
        self.path_phase_config = None
        self.path_kernel = None
        self.path_kernel_config = None
        if geometry_branch is not None:
            self.configure_geometry_branch(geometry_branch)
        if shared_kernel is not None:
            self.configure_shared_kernel(shared_kernel)
        if residual_head is not None:
            self.configure_residual_head(residual_head)
        if path_phase is not None:
            self.configure_path_phase(path_phase)
        if path_kernel is not None:
            self.configure_path_kernel(path_kernel)
        self.set_encoder_mode("frozen")

    def configure_path_phase(self, config):
        """Attach the fixed-geometry phase basis with zero-start coefficients."""
        if config["kind"] != "conditional_rank2_leg_propagation_absorber_angle":
            raise ValueError("path_phase.kind must be conditional_rank2_leg_propagation_absorber_angle")
        if self.path_phase is not None:
            if config["kind"] != self.path_phase_config["kind"]:
                raise ValueError("path_phase conflicts with the saved checkpoint")
            return
        parameter = next(self.parameters())
        condition = config["condition"]
        self.path_phase = PathPhaseResidual(
            self.k_grid, config["active"], config["scales"], condition,
            config["weighting"],
            config["absorber_angle"],
        ).to(device=parameter.device, dtype=parameter.dtype)
        self.path_phase_config = {
            "kind": config["kind"],
            "num_radial": 256,
            "num_r_control": 8,
            "num_k_control": 16,
            "r_max": 9.0,
            "active": list(config["active"]),
            "scales": list(config["scales"]),
            "weighting": config["weighting"],
            "absorber_angle": config["absorber_angle"],
            **({"condition": condition} if condition is not None else {}),
        }

    def configure_path_kernel(self, config):
        if self.path_kernel is not None:
            if config["kind"] != self.path_kernel_config["kind"]:
                raise ValueError("path_kernel conflicts with the saved checkpoint")
            return
        parameter = next(self.parameters())
        if config["kind"] != "shared_vertex_product":
            raise ValueError("path_kernel.kind must be shared_vertex_product")
        self.path_kernel = PathVertexKernel(self.k_grid, config["scales"])
        self.path_kernel_config = {
            "kind": config["kind"], "scales": list(config["scales"]),
            "cache_file": config.get("cache_file"),
        }
        self.path_kernel.to(device=parameter.device, dtype=parameter.dtype)

    def configure_residual_head(self, config, basis=None):
        """Attach a fixed-basis head while preserving the existing prediction."""
        if self.residual_head is not None:
            if config != self.residual_config:
                raise ValueError("residual_head conflicts with the saved checkpoint")
            return
        input_layer = self.shared_kernel.environment_readout[0]
        parameter = input_layer.weight
        if basis is None:
            basis = parameter.new_zeros((self.k_grid.numel(), config["output_dim"]))
        else:
            basis = torch.as_tensor(basis, device=parameter.device, dtype=parameter.dtype)
        self.residual_head = SpectrumResidualHead(
            input_layer.in_features, config["hidden_size"], basis
        ).to(device=parameter.device, dtype=parameter.dtype)
        with torch.no_grad():
            self.residual_head.readout[0].weight.copy_(input_layer.weight)
            self.residual_head.readout[0].bias.copy_(input_layer.bias)
        self.residual_config = dict(config)

    def configure_geometry_branch(self, config):
        """Attach the geometry stage or restore its saved settings."""
        if config is None:
            if self.geometry_branch is not None:
                raise ValueError("geometry_branch conflicts with the saved checkpoint")
            return
        if not isinstance(config, dict):
            raise ValueError("geometry_branch must be a mapping or null")
        resolved = {
            "kind": "fourier",
            "num_frequencies": 16,
            "max_frequency": 16.0,
            "element_embedding_dim": 8,
            "hidden_size": 128,
        }
        if set(config) - set(resolved):
            raise ValueError("unknown geometry_branch setting")
        resolved.update(config)
        if (
            resolved["kind"] != "fourier"
            or type(resolved["num_frequencies"]) is not int
            or resolved["num_frequencies"] < 1
            or not math.isfinite(resolved["max_frequency"])
            or resolved["max_frequency"] < 1
            or resolved["element_embedding_dim"] != 8
            or resolved["hidden_size"] != 128
        ):
            raise ValueError("invalid geometry_branch configuration")
        if self.geometry_branch is not None:
            if resolved != self.geometry_config:
                raise ValueError("geometry_branch conflicts with the saved checkpoint")
            return
        parameter = next(self.parameters())
        self.geometry_branch = GeometryFourierBranch(
            len(self.backbone.atomic_numbers),
            self.scalar_indices.numel(),
            self.k_grid.numel(),
            resolved,
        ).to(device=parameter.device, dtype=parameter.dtype)
        self.geometry_config = resolved

    def configure_shared_kernel(self, config):
        if config is None:
            if self.shared_kernel is not None:
                raise ValueError("shared_kernel conflicts with the saved checkpoint")
            return
        if not isinstance(config, dict):
            raise ValueError("shared_kernel must be a mapping or null")
        resolved = {
            "num_radial": 8,
            "num_k": 16,
            "r_max": 9.0,
            "cutoff_width": 0.5,
            "atomic_numbers": None,
            "environment_hidden_size": None,
            "environment_geometry_frequencies": None,
            "environment_path_frequencies": None,
            "environment_path_indices": None,
            "environment_path_scales": None,
        }
        if set(config) - set(resolved):
            raise ValueError("unknown shared_kernel setting")
        resolved.update(config)
        elements = resolved["atomic_numbers"]
        if (
            any(
                type(resolved[key]) is not int or resolved[key] < 2
                for key in ("num_radial", "num_k")
            )
            or not math.isfinite(resolved["r_max"])
            or not math.isfinite(resolved["cutoff_width"])
            or not 0 < resolved["cutoff_width"] <= resolved["r_max"]
            or not isinstance(elements, list)
            or not elements
            or any(type(z) is not int for z in elements)
            or len(set(elements)) != len(elements)
            or not set(elements).issubset(self.backbone.atomic_numbers.tolist())
            or (
                resolved["environment_hidden_size"] is not None
                and (
                    type(resolved["environment_hidden_size"]) is not int
                    or resolved["environment_hidden_size"] < 1
                )
            )
            or (
                resolved["environment_geometry_frequencies"] is not None
                and (
                    type(resolved["environment_geometry_frequencies"]) is not int
                    or resolved["environment_geometry_frequencies"] < 1
                    or resolved["environment_hidden_size"] is None
                )
            )
            or (
                resolved["environment_path_frequencies"] is not None
                and (
                    type(resolved["environment_path_frequencies"]) is not int
                    or resolved["environment_path_frequencies"] < 1
                    or resolved["environment_hidden_size"] is None
                )
            )
            or self.k_grid.numel() < 2
            or (
                self.cluster_radius is not None
                and resolved["r_max"] > self.cluster_radius
            )
        ):
            raise ValueError("invalid shared_kernel configuration")
        if self.shared_kernel is not None:
            saved = self.shared_kernel_config
            requested_hidden = resolved["environment_hidden_size"]
            saved_hidden = saved.get("environment_hidden_size")
            same_base = {
                key: value
                for key, value in resolved.items()
                if key not in (
                    "environment_hidden_size", "environment_geometry_frequencies",
                    "environment_path_frequencies", "environment_path_indices",
                    "environment_path_scales",
                )
            } == {
                key: value
                for key, value in saved.items()
                if key not in (
                    "environment_hidden_size", "environment_geometry_frequencies",
                    "environment_path_frequencies", "environment_path_indices",
                    "environment_path_scales",
                )
            }
            saved_geometry = saved.get("environment_geometry_frequencies")
            requested_geometry = resolved["environment_geometry_frequencies"]
            saved_path = saved.get("environment_path_frequencies")
            requested_path = resolved["environment_path_frequencies"]
            if (
                not same_base
                or (
                    saved_hidden is not None
                    and requested_hidden != saved_hidden
                )
                or saved_geometry not in (None, requested_geometry)
                or saved_path not in (None, requested_path)
                or (
                    saved_path is not None
                    and (
                        saved.get("environment_path_indices") != resolved["environment_path_indices"]
                        or saved.get("environment_path_scales") != resolved["environment_path_scales"]
                    )
                )
            ):
                raise ValueError("shared_kernel conflicts with the saved checkpoint")
            if saved_hidden is None and requested_hidden is not None:
                self.shared_kernel.configure_environment(
                    self.scalar_indices.numel(), requested_hidden
                )
            if saved_geometry is None and requested_geometry is not None:
                self.shared_kernel.configure_environment_geometry(requested_geometry)
            if saved_path is None and requested_path is not None:
                self.shared_kernel.configure_environment_paths(
                    requested_path,
                    resolved["environment_path_indices"],
                    resolved["environment_path_scales"],
                )
            self.shared_kernel_config = resolved
            return
        self.shared_kernel_config = resolved
        parameter = next(self.parameters())
        self.shared_kernel = SharedRadialKernel(
            self.backbone.atomic_numbers.tolist(),
            self.scalar_indices.numel(),
            self.k_grid,
            resolved,
        ).to(device=parameter.device, dtype=parameter.dtype)

    def set_encoder_mode(self, mode):
        if mode not in ("frozen", "full"):
            raise ValueError("encoder mode must be 'frozen' or 'full'")
        self.encoder_mode = mode
        if self.geometry_branch is not None:
            # Cached geometry remains fixed during frozen-encoder training.
            self.geometry_branch.element_embedding.requires_grad_(mode != "frozen")
        self.backbone.requires_grad_(False)
        if mode == "full":
            # Train every module on the node-feature path. Energy-only readouts,
            # atomic energies, repulsion, and scale/shift remain frozen.
            for name, module in self.backbone.named_children():
                if name in (
                    "node_embedding",
                    "radial_embedding",
                    "spherical_harmonics",
                    "joint_embedding",
                    "interactions",
                    "products",
                ):
                    module.requires_grad_(True)

    def extract_features(self, data_dict):
        context = torch.no_grad() if self.encoder_mode == "frozen" else nullcontext()
        with context:
            outputs = self.backbone(
                data_dict,
                training=self.training,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
                compute_displacement=False,
                compute_hessian=False,
                compute_edge_forces=False,
                compute_atomic_stresses=False,
            )
            nodes = outputs["node_feats"][data_dict["absorber_index"]]
            scalars = nodes[:, self.scalar_indices]
            return scalars

    def encode_readout_inputs(self, data_dict):
        features = self.extract_features(data_dict)
        geometry = features.new_empty((features.shape[0], 0))
        kernel = features.new_empty((features.shape[0], 0))
        environment_geometry = features.new_empty((features.shape[0], 0))
        if self.geometry_branch is not None:
            geometry = self.geometry_branch.encode(
                data_dict,
                self.backbone.r_max,
                self.backbone.radial_embedding.cutoff_fn,
            )
        if self.shared_kernel is not None:
            kernel = self.shared_kernel.encode(data_dict)
            if (
                self.shared_kernel.environment_frequencies is not None
                or self.shared_kernel.path_frequencies is not None
            ):
                environment_geometry = self.shared_kernel.encode_environment_geometry(data_dict)
        return features, geometry, kernel, environment_geometry

    def readout_cached(self, features, geometry, kernel, environment_geometry=None, phase_geometry=None, path_records=None):
        hidden = None
        prediction = self.readout(features)
        if self.geometry_branch is not None:
            prediction = prediction + self.geometry_branch.readout(
                torch.cat((features, geometry), dim=-1)
            )
        if self.shared_kernel is not None:
            kernel_features = (
                torch.cat((features, environment_geometry), dim=-1)
                if (
                    self.shared_kernel.environment_frequencies is not None
                    or self.shared_kernel.path_frequencies is not None
                )
                else features
            )
            prediction = prediction + self.shared_kernel(kernel, kernel_features)
            if self.residual_head is not None:
                if self.path_phase is not None and hasattr(self.path_phase, "gate"):
                    correction, hidden = self.residual_head(kernel_features, return_hidden=True)
                else:
                    correction, hidden = self.residual_head(kernel_features), None
                prediction = prediction + correction
        if self.path_phase is not None:
            prediction = prediction + self.path_phase(phase_geometry, hidden)
        if self.path_kernel is not None:
            prediction = prediction + self.path_kernel(path_records)
        return prediction

    def forward(self, data_dict):
        inputs = self.encode_readout_inputs(data_dict)
        phase_geometry = (
            self.path_phase.encode(data_dict) if self.path_phase is not None else None
        )
        path_records = (
            self.path_kernel.encode(data_dict) if self.path_kernel is not None else None
        )
        prediction = self.readout_cached(*inputs, phase_geometry, path_records)
        return prediction

    def predict(self, atoms, absorber_index):
        """Return one raw chi spectrum; no reference spectrum is required."""
        from pace_net.data.spectrum import build_spectrum_graph
        from mace.tools import AtomicNumberTable
        from mace.tools.torch_geometric.batch import Batch

        parameter = next(self.parameters())
        graph = build_spectrum_graph(
            atoms,
            absorber_index,
            atomic_numbers=AtomicNumberTable(self.backbone.atomic_numbers.tolist()),
            cutoff=float(self.backbone.r_max),
            dtype=parameter.dtype,
            cluster_radius=self.cluster_radius,
        )
        if self.protocol is not None and "ABSORBER_Z" in self.protocol:
            expected_z = int(self.protocol["ABSORBER_Z"])
            if atoms.numbers[absorber_index] != expected_z:
                raise ValueError(
                    f"The checkpoint requires absorber atomic number {expected_z}, "
                    f"received {atoms.numbers[absorber_index]}"
                )
        batch = Batch.from_data_list([graph]).to(device=parameter.device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            prediction = self(batch.to_dict())[0].cpu().numpy()
        self.train(was_training)
        return prediction


class SpectrumLoss(torch.nn.Module):
    """Equal contributions from train-RMS-normalized chi and k² chi errors."""

    def __init__(self, k_grid, s0, s2):
        super().__init__()
        grid = torch.as_tensor(k_grid)
        if not grid.is_floating_point():
            grid = grid.to(torch.get_default_dtype())
        self.register_buffer("k_squared", grid.square())
        scales = torch.as_tensor(
            [s0, s2], dtype=self.k_squared.dtype, device=self.k_squared.device
        )
        if not torch.isfinite(scales).all() or not torch.all(scales > 0):
            raise ValueError(
                "Spectrum RMS scales s0 and s2 must be finite and positive"
            )
        self.register_buffer("scales", scales)

    def forward(self, prediction, target):
        error = prediction - target
        return (
            0.5 * (error / self.scales[0]).square().mean()
            + 0.5 * (self.k_squared * error / self.scales[1]).square().mean()
        )


class WeightedRSpectrumLoss(torch.nn.Module):
    """Low-R-weighted complex Fourier loss plus chi and k²chi fidelity."""

    def __init__(
        self,
        k_grid,
        s0,
        s2,
        s_r,
        r_min=0.0,
        r_max=10.0,
        r_step=0.01,
        r_half_weight=2.0,
        r_weight=0.9,
    ):
        super().__init__()
        if (r_half_weight is not None and r_half_weight <= 0) or not 0 <= r_weight <= 1:
            raise ValueError(
                "r_half_weight must be positive or null and r_weight must be in [0, 1]"
            )
        self.spectrum_loss = SpectrumLoss(k_grid, s0, s2)
        grid = torch.as_tensor(k_grid)
        if not grid.is_floating_point():
            grid = grid.to(torch.get_default_dtype())
        r_grid, real_transform, imag_transform, r_weights = self._r_domain_matrices(
            grid, r_min, r_max, r_step, r_half_weight
        )
        self.register_buffer("r_grid", r_grid)
        self.register_buffer("real_transform", real_transform)
        self.register_buffer("imag_transform", imag_transform)
        self.register_buffer("r_weights", r_weights)
        scale = torch.as_tensor(s_r, dtype=grid.dtype, device=grid.device)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Spectrum R-domain RMS scale s_r must be finite and positive"
            )
        self.register_buffer("s_r", scale)
        self.r_weight = float(r_weight)
        self.register_buffer("far_denominators", None)
        self.far_weight = 0.0

    @staticmethod
    def _r_domain_matrices(k_grid, r_min, r_max, r_step, r_half_weight):
        grid = torch.as_tensor(k_grid)
        if not grid.is_floating_point():
            grid = grid.to(torch.get_default_dtype())
        n_r = round((r_max - r_min) / r_step) + 1
        r_grid = torch.linspace(r_min, r_max, n_r, dtype=grid.dtype, device=grid.device)
        integration_weights = torch.empty_like(grid)
        intervals = grid[1:] - grid[:-1]
        integration_weights[0] = intervals[0] / 2
        integration_weights[-1] = intervals[-1] / 2
        integration_weights[1:-1] = (intervals[1:] + intervals[:-1]) / 2
        window = torch.hann_window(
            grid.numel(), periodic=False, dtype=grid.dtype, device=grid.device
        )
        prefactor = (
            grid.square()
            * window
            * integration_weights
            / torch.sqrt(
                torch.as_tensor(2.0 * torch.pi, dtype=grid.dtype, device=grid.device)
            )
        )
        phase = 2 * torch.outer(grid, r_grid)
        if r_half_weight is None:
            r_weights = torch.ones_like(r_grid)
        else:
            r_weights = torch.exp(
                -torch.log(torch.tensor(2.0, dtype=grid.dtype, device=grid.device))
                * r_grid
                / r_half_weight
            )
        return (
            r_grid,
            prefactor[:, None] * torch.cos(phase),
            prefactor[:, None] * torch.sin(phase),
            r_weights,
        )

    @classmethod
    def training_scale(
        cls,
        targets,
        k_grid,
        r_min=0.0,
        r_max=10.0,
        r_step=0.01,
        r_half_weight=2.0,
    ):
        """Return the single low-R-weighted RMS scale from all train labels."""
        _, real_transform, imag_transform, r_weights = cls._r_domain_matrices(
            torch.as_tensor(k_grid, dtype=targets.dtype, device=targets.device),
            r_min,
            r_max,
            r_step,
            r_half_weight,
        )
        power = (targets @ real_transform).square() + (
            targets @ imag_transform
        ).square()
        return float((power.mul(r_weights).sum(dim=-1).mean() / r_weights.sum()).sqrt())

    def per_spectrum_r_loss(self, prediction, target):
        error = prediction - target
        power = (error @ self.real_transform).square() + (
            error @ self.imag_transform
        ).square()
        return power.mul(self.r_weights).sum(dim=-1) / (
            self.r_weights.sum() * self.s_r.square()
        )

    def r_loss(self, prediction, target):
        return self.per_spectrum_r_loss(prediction, target).mean()

    def far_band_power(self, values):
        power = (values @ self.real_transform).square() + (
            values @ self.imag_transform
        ).square()
        return torch.stack(
            [
                power[:, (self.r_grid >= low) & (self.r_grid < high)].sum(dim=-1)
                for low, high in ((5, 7), (7, 9))
            ],
            dim=-1,
        )

    def configure_far_training(self, denominators, weight=0.0):
        denominators = torch.as_tensor(
            denominators, dtype=self.s_r.dtype, device=self.s_r.device
        )
        if denominators.shape != (2,) or not torch.all(denominators > 0):
            raise ValueError("training far-band reference powers must be positive")
        self.far_denominators = denominators
        self.far_weight = float(weight)

    def far_loss(self, prediction, target):
        return (self.far_band_power(prediction - target).mean(dim=0) / self.far_denominators).mean()

    def components(self, prediction, target):
        r_loss = self.r_loss(prediction, target)
        spectrum_loss = self.spectrum_loss(prediction, target)
        old_loss = self.r_weight * r_loss + (1 - self.r_weight) * spectrum_loss
        values = {
            "r_loss": r_loss,
            "spectrum_loss": spectrum_loss,
            "loss": old_loss,
        }
        if self.far_denominators is not None:
            far_loss = self.far_loss(prediction, target)
            values.update(
                old_loss=old_loss,
                far_loss=far_loss,
                weighted_far_loss=self.far_weight * far_loss,
                loss=old_loss + self.far_weight * far_loss,
            )
        return values

    def forward(self, prediction, target):
        return self.components(prediction, target)["loss"]


def load_foundation(path, device="cpu", dtype=torch.float32):
    """Rebuild a trusted serialized foundation model with the current classes."""
    original = torch.load(path, map_location="cpu", weights_only=False)
    if type(original) is not ScaleShiftMACE:
        raise ValueError("Spectrum foundation checkpoints must contain ScaleShiftMACE")
    config = extract_config_mace_model(original)
    backbone = ScaleShiftMACE(**config).to(dtype=next(original.parameters()).dtype)
    state = original.state_dict()
    # Older MACE files predate these deterministic contraction-path markers.
    for name, value in backbone.named_buffers():
        if ".symmetric_contractions." in name and name.endswith("_zeroed"):
            if name not in state:
                state[name] = value
    # The current ZBL energy module no longer uses its old radial cutoff.
    # These energy-only buffers never contribute to the node descriptors.
    for name in (
        "pair_repulsion_fn.r_max",
        "pair_repulsion_fn.cutoff.p",
        "pair_repulsion_fn.cutoff.r_max",
    ):
        if name in state:
            del state[name]
    backbone.load_state_dict(state, strict=True)
    return backbone.to(device=device, dtype=dtype)


def save_spectrum_model(model, path, loss_scales, metadata):
    """Save the complete encoder and readout, including reconstruction data."""
    checkpoint = {
        "backbone_config": extract_config_mace_model(model.backbone),
        "hidden_sizes": model.hidden_sizes,
        "k_grid": model.k_grid.detach().cpu(),
        "protocol": model.protocol,
        "cluster_radius": model.cluster_radius,
        "encoder_mode": model.encoder_mode,
        "geometry_branch": model.geometry_config,
        "shared_kernel": model.shared_kernel_config,
        "residual_head": model.residual_config,
        "path_phase": model.path_phase_config,
        "path_kernel": model.path_kernel_config,
        "dtype": next(model.parameters()).dtype,
        "state_dict": model.state_dict(),
        "metadata": {
            **metadata,
            "loss_scales": {
                key: float(value) for key, value in loss_scales.items()
            },
        },
    }
    torch.save(checkpoint, Path(path))


def load_spectrum_model(path, device="cpu", dtype=None):
    """Restore a trusted spectrum checkpoint without its original foundation file."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    backbone = ScaleShiftMACE(**checkpoint["backbone_config"]).to(
        dtype=checkpoint["dtype"]
    )
    model = AtomicSpectrumMACE(
        backbone,
        checkpoint["k_grid"],
        checkpoint["hidden_sizes"],
        checkpoint["protocol"],
        checkpoint["cluster_radius"],
        geometry_branch=checkpoint.get("geometry_branch"),
        shared_kernel=checkpoint.get("shared_kernel"),
        residual_head=checkpoint.get("residual_head"),
        path_phase=checkpoint.get("path_phase"),
        path_kernel=checkpoint.get("path_kernel"),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.set_encoder_mode(checkpoint["encoder_mode"])
    model.to(device=device, dtype=dtype or checkpoint["dtype"])
    model.eval()
    return model, checkpoint["metadata"]
