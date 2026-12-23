"""Spatially chunked inference for the local MACE backbone in v15."""

from itertools import product
from time import perf_counter

import numpy as np
import torch
from ase import Atoms
from scipy.spatial import cKDTree

from mace.data import AtomicData
from mace.data.utils import Configuration
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric.batch import Batch


def build_encoder_graph(atoms, model):
    """Build an uncropped graph, preserving the supplied cell and PBC."""
    parameter = next(model.parameters())
    configuration = Configuration(
        atomic_numbers=atoms.numbers,
        positions=atoms.positions,
        properties={},
        property_weights={},
        cell=np.asarray(atoms.cell),
        pbc=tuple(atoms.pbc),
    )
    graph = AtomicData.from_config(
        configuration,
        AtomicNumberTable(model.backbone.atomic_numbers.cpu().tolist()),
        float(model.backbone.r_max),
    )
    for key, value in graph:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            graph[key] = value.to(dtype=parameter.dtype)
    # Construct geometry directly in the requested precision; converting a
    # default-float32 graph to float64 cannot recover rounded coordinates.
    graph.positions = torch.as_tensor(atoms.positions, dtype=parameter.dtype)
    graph.shifts = torch.as_tensor(
        graph.unit_shifts.numpy() @ np.asarray(atoms.cell), dtype=parameter.dtype
    )
    if np.any(atoms.pbc):
        graph.cell = torch.as_tensor(np.asarray(atoms.cell), dtype=parameter.dtype)
    return graph


@torch.no_grad()
def full_node_features(model, atoms):
    """Reference: all concatenated node channels from one complete graph."""
    model.eval()
    graph = build_encoder_graph(atoms, model)
    batch = Batch.from_data_list([graph]).to(next(model.parameters()).device)
    return (
        model.backbone(batch.to_dict(), compute_force=False)["node_feats"].cpu().numpy()
    )


def iter_chunked_features(model, atoms, core_size=16.0, halo=12.0):
    """Yield (original atom indices, full node features, timing/size statistics).

    Supports finite structures and fully periodic orthogonal/triclinic cells.
    core_size is the target block width in Angstrom; halo must cover all message
    passing layers. Only core atoms are emitted. CPU spatial indexing and output
    streaming keep GPU memory independent of total system size.
    """
    cutoff = float(model.backbone.r_max)
    layers = len(model.backbone.interactions)
    if not np.isfinite(core_size) or core_size <= 0:
        raise ValueError("core_size must be positive and finite")
    if not np.isfinite(halo) or halo < cutoff * layers:
        raise ValueError(f"halo must be at least {cutoff * layers:g} Angstrom")
    if len(atoms) == 0 or not np.isfinite(atoms.positions).all():
        raise ValueError("atoms must contain finite positions")
    if np.any(atoms.pbc) and not np.all(atoms.pbc):
        raise ValueError("partial PBC is not supported by this encoder")

    model.eval()
    parameter = next(model.parameters())
    device = parameter.device
    started = perf_counter()
    if np.all(atoms.pbc):
        cell = np.asarray(atoms.cell)
        inverse = np.linalg.inv(cell)
        heights = 1.0 / np.linalg.norm(inverse, axis=0)
        fractional = (atoms.positions @ inverse) % 1.0
        coordinates = fractional * heights
        extent = heights
        halo_fraction = halo / heights
        image_coordinates = [coordinates]
        image_indices = [np.arange(len(atoms))]
        ranges = [range(int(np.floor(-h)), int(np.ceil(1 + h))) for h in halo_fraction]
        for shift in product(*ranges):
            if shift == (0, 0, 0):
                continue
            shifted = fractional + shift
            selected = np.flatnonzero(
                np.all(
                    (shifted >= -halo_fraction) & (shifted <= 1 + halo_fraction), axis=1
                )
            )
            image_coordinates.append(shifted[selected] * heights)
            image_indices.append(selected)
        search_coordinates = np.concatenate(image_coordinates)
        source_indices = np.concatenate(image_indices)
        del image_coordinates, image_indices
        # Each coordinate is distance along the normal to a cell face. A
        # Cartesian displacement of length halo changes every coordinate by
        # at most halo, including in triclinic cells.
        to_cartesian = cell / heights[:, None]
    else:
        coordinates = atoms.positions - atoms.positions.min(axis=0)
        extent = np.maximum(np.ptp(coordinates, axis=0), core_size)
        search_coordinates = coordinates
        source_indices = np.arange(len(atoms))
        to_cartesian = np.eye(3)

    grid = np.maximum(np.floor(extent / core_size).astype(int), 1)
    widths = extent / grid
    bins = np.minimum((coordinates / widths).astype(int), grid - 1)
    labels = np.ravel_multi_index(bins.T, tuple(grid))
    order = np.argsort(labels, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(atoms)]
    tree = cKDTree(search_coordinates)
    setup_seconds = perf_counter() - started

    for block_number, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        started = perf_counter()
        core = order[start:stop]
        block_bin = np.asarray(np.unravel_index(labels[core[0]], tuple(grid)))
        center = (block_bin + 0.5) * widths
        half_width = widths / 2
        candidates = np.asarray(
            tree.query_ball_point(center, np.max(half_width + halo), p=np.inf)
        )
        offsets = search_coordinates[candidates] - center
        selected = np.sort(
            candidates[np.all(np.abs(offsets) <= half_width + halo, axis=1)]
        )
        offsets = search_coordinates[selected] - center
        local_core = np.searchsorted(selected, core)
        local_atoms = Atoms(
            numbers=atoms.numbers[source_indices[selected]],
            positions=offsets @ to_cartesian,
        )
        graph = build_encoder_graph(local_atoms, model)
        # Outer halo atoms need only supply their initial embeddings. Their
        # incoming edges cannot reach the core in the available number of
        # layers. Retain all incoming edges for the (layers-1)*cutoff region.
        inner = np.all(np.abs(offsets) <= half_width + (layers - 1) * cutoff, axis=1)
        keep = torch.from_numpy(inner)[graph.edge_index[1]]
        graph.edge_index = graph.edge_index[:, keep]
        graph.shifts = graph.shifts[keep]
        graph.unit_shifts = graph.unit_shifts[keep]
        graph_seconds = perf_counter() - started

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        batch = Batch.from_data_list([graph]).to(device)
        with torch.no_grad():
            features = model.backbone(batch.to_dict(), compute_force=False)[
                "node_feats"
            ]
            core_features = (
                features[torch.as_tensor(local_core, device=device)].cpu().numpy()
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        encode_seconds = perf_counter() - started
        stats = {
            "block": block_number,
            "blocks": len(boundaries) - 1,
            "core_atoms": len(core),
            "graph_atoms": len(selected),
            "edges": int(graph.edge_index.shape[1]),
            "setup_seconds": setup_seconds if block_number == 0 else 0.0,
            "graph_seconds": graph_seconds,
            "encode_seconds": encode_seconds,
        }
        del features, batch, graph
        yield core, core_features, stats
