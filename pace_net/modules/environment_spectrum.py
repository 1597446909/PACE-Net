"""Periodic local environments and spectra using full-system MACE features."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree

from pace_net.modules.spectrum_statistics import path_statistics


class EnvironmentIndex:
    """One spatial index for descriptors and absorber-centred image clusters."""

    def __init__(self, atoms, radius=9.0):
        if np.any(atoms.pbc) and not np.all(atoms.pbc):
            raise ValueError("partial PBC is not supported")
        if np.all(atoms.pbc):
            cell = np.asarray(atoms.cell)
            inverse = np.linalg.inv(cell)
            fractional = (atoms.positions @ inverse) % 1.0
            self.positions = fractional @ cell
            margin = radius * np.linalg.norm(inverse, axis=0)
            images = [self.positions]
            ranges = [range(int(np.floor(-h)), int(np.ceil(1 + h))) for h in margin]
            for shift in product(*ranges):
                if shift == (0, 0, 0):
                    continue
                shifted = fractional + shift
                keep = np.all((shifted >= -margin) & (shifted <= 1 + margin), axis=1)
                images.append(shifted[keep] @ cell)
            self.images = np.concatenate(images)
        else:
            self.positions = np.asarray(atoms.positions)
            self.images = self.positions
        self.tree = cKDTree(self.images)

    def cluster(self, site, radius=9.0):
        indices = np.asarray(self.tree.query_ball_point(self.positions[site], radius))
        indices = np.r_[site, np.sort(indices[indices != site])]
        positions = (
            (self.images[indices] - self.positions[site])
            .astype(np.float32)
            .astype(np.float64)
        )
        return positions[np.linalg.norm(positions, axis=1) <= radius]

    def statistics(self, site):
        positions = self.cluster(site)
        return positions, path_statistics(positions)


def predict_sites(model, index, scalar_features, sites, workers=12, batch_size=32):
    """All geometry heads retain 9 A; MACE features come from the full system."""
    sites = np.asarray(sites, dtype=int)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    # Compile once before worker threads enter the fused, GIL-free path loop.
    path_statistics(index.cluster(int(sites[0])))
    z_index = model.backbone.atomic_numbers.cpu().tolist().index(23)
    basis = torch.as_tensor(model.shared_kernel.path_basis, device=device, dtype=dtype)
    radius = torch.linspace(0, 9, 256, device=device, dtype=dtype)
    phase = 2 * radius[:, None] * model.k_grid[None]
    carrier = torch.stack((phase.sin(), phase.cos()), dim=1)
    predictions = []
    with ThreadPoolExecutor(max_workers=workers) as pool, torch.no_grad():
        for start in range(0, len(sites), batch_size):
            selected = sites[start : start + batch_size]
            prepared = list(pool.map(index.statistics, selected.tolist()))
            sizes = np.array([len(x[0]) for x in prepared])
            positions = np.concatenate([x[0] for x in prepared])
            attrs = torch.zeros(
                (len(positions), len(model.backbone.atomic_numbers)),
                device=device,
                dtype=dtype,
            )
            attrs[:, z_index] = 1
            data = {
                "positions": torch.as_tensor(positions, device=device, dtype=dtype),
                "node_attrs": attrs,
                "batch": torch.as_tensor(
                    np.repeat(np.arange(len(selected)), sizes), dtype=torch.long, device=device
                ),
                "absorber_index": torch.as_tensor(
                    np.r_[0, np.cumsum(sizes)[:-1]], dtype=torch.long, device=device
                ),
            }
            features = torch.as_tensor(
                np.asarray(scalar_features[selected]), device=device, dtype=dtype
            )
            geometry = model.geometry_branch.encode(
                data, model.backbone.r_max, model.backbone.radial_embedding.cutoff_fn
            )
            kernel = model.shared_kernel.encode(data)
            env_hist = torch.as_tensor(
                np.stack([x[1][0] for x in prepared]), device=device, dtype=dtype
            )
            paths = torch.einsum("bmcr,rf->bmcf", env_hist, basis).reshape(
                len(selected), -1
            )
            paths = (
                paths[:, model.shared_kernel.path_indices]
                / model.shared_kernel.path_scales
            )
            environment = torch.cat(
                (model.shared_kernel.encode_environment_radial(data), paths), dim=1
            )
            phase_hist = torch.as_tensor(
                np.stack([x[1][1] for x in prepared]), device=device, dtype=dtype
            )
            phase_features = model.path_phase.geometry_features(phase_hist)
            vertex_hist = torch.as_tensor(
                np.stack([x[1][2] for x in prepared]), device=device, dtype=dtype
            )
            vertex = torch.einsum("bor,rqk->boqk", vertex_hist, carrier)
            result = model.readout_cached(
                features, geometry, kernel, environment, phase_features, vertex
            )
            predictions.append(result.cpu().numpy())
    return np.concatenate(predictions)
