from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

from pace_net.data.spectrum import (
    SpectrumDataset,
    build_spectrum_graph,
    read_chi,
    read_feff,
)
from mace.tools import AtomicNumberTable, torch_geometric

DEMO_TRAIN = Path(__file__).resolve().parents[2] / 'pred_demo' / 'train'


def _write_feff(
    path: Path, *, absorber_row: int = 1, polarization: bool = False
) -> None:
    atom_rows = [
        "0.0 0.0 0.0 1 O 0.0",
        "1.0 0.0 0.0 0 Si 1.0",
        "0.0 1.0 0.0 1 O 1.0",
    ]
    absorber = atom_rows.pop(1)
    atom_rows.insert(absorber_row, absorber)
    cards = "EDGE K\nCOREHOLE FSR\nRPATH 9\n"
    if polarization:
        cards += "POLARIZATION 1 0 0\n"
    path.write_text(
        cards
        + "POTENTIALS\n"
        + "0 14 Siabs\n"
        + "1 8 O\n"
        + "ATOMS\n"
        + "* x y z ipot tag distance\n"
        + "\n".join(atom_rows)
        + "\nEND\n",
        encoding="utf-8",
    )


def _write_chi(path: Path, offset: float = 0.0) -> None:
    path.write_text(
        "# FEFF path table, not spectral data\n"
        "# k chi mag phase\n"
        f"0.0 {offset + 1.0} 1.0 0.0\n"
        f"0.5 {offset + 2.0} 2.0 0.0\n"
        f"1.0 {offset + 3.0} 3.0 0.0\n",
        encoding="utf-8",
    )


def test_feff_parser_uses_potential_mapping_and_absorber_row(tmp_path):
    path = tmp_path / "feff.inp"
    _write_feff(path, absorber_row=2)

    structure = read_feff(path)

    assert structure.atoms.numbers.tolist() == [8, 8, 14]
    assert structure.absorber_index == 2
    assert structure.atoms.get_pbc().tolist() == [False, False, False]
    assert structure.protocol == {
        "EDGE": "K",
        "COREHOLE": "FSR",
        "RPATH": "9",
        "ABSORBER_Z": "14",
    }


def test_feff_rejects_polarized_input(tmp_path):
    path = tmp_path / "feff.inp"
    _write_feff(path, polarization=True)

    with pytest.raises(ValueError, match="POLARIZATION"):
        read_feff(path)


def test_read_chi_ignores_comment_path_table(tmp_path):
    path = tmp_path / "chi.dat"
    _write_chi(path)

    k_grid, chi = read_chi(path)

    np.testing.assert_array_equal(k_grid, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(chi, [1.0, 2.0, 3.0])


def test_graph_batch_offsets_absorber_index_once():
    table = AtomicNumberTable([8, 14])
    first = build_spectrum_graph(
        Atoms(numbers=[8, 14, 8], positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        absorber_index=1,
        atomic_numbers=table,
        cutoff=2.0,
        chi=np.array([1.0, 2.0]),
    )
    second = build_spectrum_graph(
        Atoms(numbers=[14, 8], positions=[[0, 0, 0], [0, 1, 0]]),
        absorber_index=0,
        atomic_numbers=table,
        cutoff=2.0,
        chi=np.array([3.0, 4.0]),
    )

    batch = next(
        iter(torch_geometric.dataloader.DataLoader([first, second], batch_size=2))
    )

    assert first.chi.shape == (1, 2)
    assert batch.chi.shape == (2, 2)
    assert batch.absorber_index.tolist() == [1, first.num_nodes]
    assert batch.absorber_index.dtype == torch.long


def test_periodic_graph_uses_explicit_centered_cluster_without_deduplication():
    atoms = Atoms(
        numbers=[29], positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 2.0, pbc=True
    )
    table = AtomicNumberTable([29])

    with pytest.raises(ValueError, match="cluster_radius"):
        build_spectrum_graph(atoms, 0, table, cutoff=2.1)

    graph = build_spectrum_graph(atoms, 0, table, cutoff=2.1, cluster_radius=2.01)

    assert graph.num_nodes == 7
    assert graph.absorber_index.tolist() == [0]
    assert graph.pbc.tolist() == [[False, False, False]]
    assert (graph.positions == 0).all(dim=1).sum().item() == 1


def test_split_directory_dataset_preserves_qualified_sample_ids(tmp_path):
    for split in ("train", "valid", "test"):
        sample = tmp_path / split / "struc_1"
        sample.mkdir(parents=True)
        _write_feff(sample / "feff.inp")
        _write_chi(sample / "chi.dat")
    ids = ["train/struc_1", "valid/struc_1", "test/struc_1"]
    dataset = SpectrumDataset(tmp_path, AtomicNumberTable([8, 14]), cutoff=2.0, sample_ids=ids)
    assert dataset.sample_ids == ids
    assert len(dataset) == 3
    assert all(hasattr(sample, "chi") for sample in dataset)


@pytest.mark.skipif(not DEMO_TRAIN.is_dir(), reason="Requires local pred_demo/train samples")
def test_spectrum_dataset_validates_demo():
    table = AtomicNumberTable([23])
    dataset = SpectrumDataset(
        DEMO_TRAIN,
        table,
        cutoff=6.0,
        # Keep this regression fixture fixed as the training dataset grows.
        sample_ids=[f"struc_{index}" for index in range(1, 31)],
        expected_k_grid=np.arange(201, dtype=np.float32) * np.float32(0.05),
    )

    assert len(dataset) == 30
    assert dataset.sample_ids == [f"struc_{index}" for index in range(1, 31)]
    assert dataset[0].chi.shape == (1, 201)
    np.testing.assert_allclose(
        dataset.k_grid, np.arange(201) * 0.05, rtol=0.0, atol=1e-6
    )
    assert dataset.protocol["EDGE"] == "K"
    assert "POLARIZATION" not in dataset.protocol


def test_spectrum_dataset_validates_unlabelled_inputs(tmp_path):
    sample_directory = tmp_path / "struc_1"
    sample_directory.mkdir()
    _write_feff(sample_directory / "feff.inp")
    unlabelled = SpectrumDataset(
        tmp_path,
        AtomicNumberTable([8, 14]),
        cutoff=2.0,
        require_targets=False,
        expected_k_grid=np.array([0.0, 0.5, 1.0]),
    )
    assert not hasattr(unlabelled[0], "chi")

    _write_chi(sample_directory / "chi.dat")
    SpectrumDataset(
        tmp_path,
        AtomicNumberTable([8, 14]),
        cutoff=2.0,
        expected_protocol={"EDGE": "K"},
    )
    with pytest.raises(ValueError, match="expected_k_grid"):
        SpectrumDataset(
            tmp_path,
            AtomicNumberTable([8, 14]),
            cutoff=2.0,
            expected_k_grid=np.array([0.0, 0.5, 1.1]),
        )

    with pytest.raises(ValueError, match="missing requested sample_ids"):
        SpectrumDataset(
            tmp_path,
            AtomicNumberTable([8, 14]),
            cutoff=2.0,
            sample_ids=["struc_2"],
        )
