"""FEFF structure--spectrum data loading for site-resolved EXAFS models."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from ase import Atoms

from mace.tools import AtomicNumberTable

from mace.data.atomic_data import AtomicData
from mace.data.utils import Configuration


PathLike = Union[str, Path]
_UNSUPPORTED_PROTOCOL_CARDS = {"POLARIZATION", "ELLIPTICITY", "CFAVERAGE"}


@dataclass
class FeffStructure:
    """A finite FEFF atom cluster and its selected absorbing atom."""

    atoms: Atoms
    absorber_index: int
    protocol: Dict[str, str]


def _input_error(path: Path, detail: str) -> ValueError:
    return ValueError(f"{path}: {detail}")


def read_feff(path: PathLike) -> FeffStructure:
    """Read the potential map, atom cluster, and calculation cards in FEFF input."""

    path = Path(path)
    protocol: Dict[str, str] = {}
    potential_numbers: Dict[int, int] = {}
    positions = []
    potentials = []
    section: Optional[str] = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", maxsplit=1)[0].strip()
        if not line or line.startswith("*"):
            continue
        fields = line.split()
        keyword = fields[0].upper()

        if keyword == "POTENTIALS":
            section = "potentials"
            continue
        if keyword == "ATOMS":
            section = "atoms"
            continue
        if keyword == "END":
            break

        if section == "potentials":
            if len(fields) < 2:
                raise _input_error(path, "POTENTIALS row needs ipot and atomic number")
            potential_numbers[int(fields[0])] = int(fields[1])
            continue

        if section == "atoms":
            if len(fields) < 4:
                raise _input_error(path, "ATOMS row needs x, y, z, and ipot")
            positions.append([float(value) for value in fields[:3]])
            potentials.append(int(fields[3]))
            continue

        if keyword in _UNSUPPORTED_PROTOCOL_CARDS:
            raise _input_error(path, f"unsupported FEFF card {keyword}")
        protocol[keyword] = " ".join(fields[1:])

    if not potential_numbers:
        raise _input_error(path, "missing POTENTIALS section")
    if not positions:
        raise _input_error(path, "missing ATOMS section")

    atom_potentials = np.asarray(potentials, dtype=int)
    missing_potentials = sorted(set(atom_potentials) - set(potential_numbers))
    if missing_potentials:
        raise _input_error(
            path, f"ATOMS refers to undefined ipot values {missing_potentials}"
        )

    absorber_indices = np.flatnonzero(atom_potentials == 0)
    if len(absorber_indices) != 1:
        raise _input_error(
            path, f"expected exactly one ipot=0 absorber, found {len(absorber_indices)}"
        )

    coordinates = np.asarray(positions, dtype=float)
    if not np.isfinite(coordinates).all():
        raise _input_error(path, "ATOMS coordinates must be finite")

    numbers = np.asarray(
        [potential_numbers[ipot] for ipot in atom_potentials], dtype=int
    )
    protocol["ABSORBER_Z"] = str(potential_numbers[0])
    return FeffStructure(
        atoms=Atoms(numbers=numbers, positions=coordinates, pbc=False),
        absorber_index=int(absorber_indices[0]),
        protocol=protocol,
    )


def read_chi(path: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """Read the k and chi columns while leaving FEFF's comment/path table out."""

    path = Path(path)
    values = np.loadtxt(path, comments="#", usecols=(0, 1), ndmin=2)
    k_grid = np.asarray(values[:, 0], dtype=float)
    chi = np.asarray(values[:, 1], dtype=float)
    if not np.isfinite(k_grid).all() or not np.isfinite(chi).all():
        raise _input_error(path, "chi.dat values must be finite")
    if len(k_grid) == 0 or np.any(np.diff(k_grid) <= 0):
        raise _input_error(path, "k grid must be strictly increasing")
    return k_grid, chi


def _periodic_cluster(
    atoms: Atoms, absorber_index: int, cluster_radius: float
) -> Tuple[Atoms, int]:
    """Expand periodic images intersecting a ball centred on the absorber."""

    radius = float(cluster_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("cluster_radius must be a positive finite value")

    positions = np.asarray(atoms.get_positions(), dtype=float)
    center = positions[absorber_index]
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    periodic_cell = np.asarray(atoms.get_cell(), dtype=float)[pbc]
    if np.linalg.matrix_rank(periodic_cell) != len(periodic_cell):
        raise ValueError("periodic atoms require independent cell vectors")

    dual_basis = np.linalg.pinv(periodic_cell)
    fractional_offsets = (positions - center) @ dual_basis
    coordinate_limits = radius * np.linalg.norm(dual_basis, axis=0)
    translation_ranges = [
        range(
            int(np.floor(np.min(-fractional_offsets[:, dim] - coordinate_limits[dim]))),
            int(np.ceil(np.max(-fractional_offsets[:, dim] + coordinate_limits[dim])))
            + 1,
        )
        for dim in range(len(periodic_cell))
    ]

    translations = [(0,) * len(periodic_cell)]
    translations.extend(
        translation for translation in product(*translation_ranges) if any(translation)
    )

    cluster_positions = []
    cluster_numbers = []
    cluster_absorber_index = absorber_index
    numbers = np.asarray(atoms.numbers, dtype=int)
    for translation in translations:
        image_positions = positions + np.asarray(translation) @ periodic_cell - center
        selected = np.flatnonzero(np.linalg.norm(image_positions, axis=1) <= radius)
        if not len(selected):
            continue
        if not any(translation):
            cluster_absorber_index = len(cluster_numbers) + int(
                np.searchsorted(selected, absorber_index)
            )
        cluster_positions.extend(image_positions[selected])
        cluster_numbers.extend(numbers[selected])

    return (
        Atoms(
            numbers=np.asarray(cluster_numbers, dtype=int),
            positions=np.asarray(cluster_positions, dtype=float),
            pbc=False,
        ),
        cluster_absorber_index,
    )


def _cast_floating_graph_fields(graph: AtomicData, dtype: torch.dtype) -> None:
    for key, value in graph:
        if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
            graph[key] = value.to(dtype=dtype)


def build_spectrum_graph(
    atoms: Atoms,
    absorber_index: int,
    atomic_numbers: AtomicNumberTable,
    cutoff: float,
    dtype: torch.dtype = torch.float32,
    chi: Optional[Union[np.ndarray, torch.Tensor, Sequence[float]]] = None,
    cluster_radius: Optional[float] = None,
) -> AtomicData:
    """Build a non-periodic MACE graph with an absorber and optional spectrum."""

    if not 0 <= absorber_index < len(atoms):
        raise ValueError("absorber_index is outside the input atoms")

    graph_atoms = atoms
    graph_absorber_index = absorber_index
    if np.any(atoms.get_pbc()):
        if cluster_radius is None:
            raise ValueError("periodic atoms require an explicit cluster_radius")
        graph_atoms, graph_absorber_index = _periodic_cluster(
            atoms, absorber_index, cluster_radius
        )

    configuration = Configuration(
        atomic_numbers=np.asarray(graph_atoms.numbers, dtype=int),
        positions=np.asarray(graph_atoms.get_positions(), dtype=float),
        properties={},
        property_weights={},
        pbc=(False, False, False),
        cell=None,
    )
    graph = AtomicData.from_config(configuration, z_table=atomic_numbers, cutoff=cutoff)
    _cast_floating_graph_fields(graph, dtype)
    graph.positions = torch.as_tensor(configuration.positions, dtype=dtype)
    graph.absorber_index = torch.tensor([graph_absorber_index], dtype=torch.long)

    if chi is not None:
        target = torch.as_tensor(chi, dtype=dtype)
        if target.ndim != 1:
            raise ValueError("chi must have shape [N_k]")
        graph.chi = target.unsqueeze(0)
    return graph


def _natural_name_key(path: Path) -> Tuple[Union[str, int], ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    )


def _matches_expected_k_grid(
    sample_k_grid: np.ndarray, expected_k_grid: np.ndarray
) -> bool:
    if np.array_equal(sample_k_grid, expected_k_grid):
        return True
    if not np.issubdtype(expected_k_grid.dtype, np.floating):
        return False
    tolerance = np.finfo(expected_k_grid.dtype).eps * max(
        1.0, float(np.max(np.abs(expected_k_grid)))
    )
    return bool(np.allclose(sample_k_grid, expected_k_grid, rtol=0.0, atol=tolerance))


class SpectrumDataset(torch.utils.data.Dataset):
    """An eagerly validated collection of FEFF clusters and optional chi labels."""

    def __init__(
        self,
        root: PathLike,
        atomic_numbers: AtomicNumberTable,
        cutoff: float,
        dtype: torch.dtype = torch.float32,
        sample_ids: Optional[Iterable[str]] = None,
        require_targets: bool = True,
        expected_protocol: Optional[Dict[str, str]] = None,
        expected_k_grid: Optional[np.ndarray] = None,
    ):
        self.root = Path(root)
        sample_paths = self._sample_paths(self.root)
        is_collection = self.root.is_dir() and sample_paths[0].parent != self.root
        sample_path_by_id = {
            (path.parent.relative_to(self.root).as_posix()
             if is_collection else path.parent.name): path
            for path in sample_paths
        }

        if sample_ids is not None:
            requested_ids = list(sample_ids)
            missing_ids = [
                sample_id
                for sample_id in requested_ids
                if sample_id not in sample_path_by_id
            ]
            if missing_ids:
                raise ValueError(f"missing requested sample_ids: {missing_ids}")
            sample_paths = [sample_path_by_id[sample_id] for sample_id in requested_ids]

        structures = [read_feff(path) for path in sample_paths]
        if expected_protocol is None:
            protocol = dict(structures[0].protocol)
        else:
            protocol = dict(expected_protocol)
        self.protocol = protocol

        if require_targets:
            spectra = [read_chi(path.with_name("chi.dat")) for path in sample_paths]
            if expected_k_grid is None:
                k_grid = spectra[0][0]
                for path, (sample_k_grid, sample_chi) in zip(sample_paths, spectra):
                    if not np.array_equal(sample_k_grid, k_grid):
                        raise _input_error(path, "k grid does not match the dataset")
                    if len(sample_chi) != len(k_grid):
                        raise _input_error(path, "chi length does not match the k grid")
            else:
                expected_k_grid = np.asarray(expected_k_grid)
                k_grid = np.asarray(expected_k_grid, dtype=float)
                for path, (sample_k_grid, sample_chi) in zip(sample_paths, spectra):
                    if not np.array_equal(sample_k_grid, spectra[0][0]):
                        raise _input_error(path, "k grid does not match the dataset")
                    if not _matches_expected_k_grid(sample_k_grid, expected_k_grid):
                        raise _input_error(
                            path, "k grid does not match expected_k_grid"
                        )
                    if len(sample_chi) != len(k_grid):
                        raise _input_error(path, "chi length does not match the k grid")
        else:
            if expected_k_grid is None:
                raise ValueError("unlabelled SpectrumDataset requires expected_k_grid")
            k_grid = np.asarray(expected_k_grid, dtype=float)
            spectra = [None] * len(structures)

        if k_grid.ndim != 1 or len(k_grid) == 0:
            raise ValueError("k grid must have shape [N_k] with N_k > 0")
        if not np.isfinite(k_grid).all() or np.any(np.diff(k_grid) <= 0):
            raise ValueError("k grid must be finite and strictly increasing")

        self.k_grid = np.asarray(k_grid, dtype=float)
        self.sample_ids = [
            path.parent.relative_to(self.root).as_posix()
            if is_collection else path.parent.name
            for path in sample_paths
        ]
        self._graphs = [
            build_spectrum_graph(
                structure.atoms,
                structure.absorber_index,
                atomic_numbers,
                cutoff,
                dtype=dtype,
                chi=None if spectrum is None else spectrum[1],
            )
            for structure, spectrum in zip(structures, spectra)
        ]

    @staticmethod
    def _sample_paths(root: Path) -> Sequence[Path]:
        if root.is_file():
            return [root]
        if not root.is_dir():
            raise ValueError(f"{root}: expected feff.inp or a directory of samples")

        if (root / "feff.inp").is_file():
            return [root / "feff.inp"]

        if (root / "train").is_dir():
            inputs = [
                path for directory in ("train", "valid", "test")
                for path in sorted((root / directory).glob("struc_*/feff.inp"), key=lambda p: _natural_name_key(p.parent))
            ]
            if not inputs:
                raise ValueError(f"{root}: no sample feff.inp files found")
            return inputs

        sample_directories = sorted(
            (
                path
                for path in root.iterdir()
                if path.is_dir() and path.name.startswith("struc_")
            ),
            key=_natural_name_key,
        )
        if not sample_directories:
            raise ValueError(f"{root}: no struc_* sample directories found")
        missing_inputs = [
            directory
            for directory in sample_directories
            if not (directory / "feff.inp").is_file()
        ]
        if missing_inputs:
            raise ValueError(f"{missing_inputs[0]}: missing feff.inp")
        return [directory / "feff.inp" for directory in sample_directories]

    def __len__(self) -> int:
        return len(self._graphs)

    def __getitem__(self, index: int) -> AtomicData:
        return self._graphs[index]
