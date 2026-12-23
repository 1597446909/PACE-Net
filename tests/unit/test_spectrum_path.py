import numpy as np
import pytest

from pace_net.modules.spectrum_path import path_geometry_histogram, path_geometry_records


def test_path_histogram_counts_repeated_vertices_and_invariance():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.4, 0.3]]
    )
    histogram, counts = path_geometry_histogram(
        positions, absorber_index=0, r_max=9.0, num_radial=64
    )
    np.testing.assert_array_equal(counts, [2, 2, 6])

    rotation, _ = np.linalg.qr(
        np.array([[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5], [0.5, -1.0, 1.0]])
    )
    transformed = (positions @ rotation + [2.0, -3.0, 1.5])[[2, 0, 1]]
    transformed_histogram, transformed_counts = path_geometry_histogram(
        transformed, absorber_index=1, r_max=9.0, num_radial=64
    )
    np.testing.assert_array_equal(transformed_counts, counts)
    np.testing.assert_allclose(transformed_histogram, histogram, rtol=1e-6, atol=1e-6)


def test_per_leg_propagation_weight_keeps_counts_and_default_histogram():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    old, old_counts = path_geometry_histogram(positions, 0)
    explicit_old, _ = path_geometry_histogram(positions, 0, weighting="effective_radius")
    new, new_counts = path_geometry_histogram(positions, 0, weighting="per_leg")
    np.testing.assert_array_equal(old, explicit_old)
    np.testing.assert_array_equal(new_counts, old_counts)
    np.testing.assert_allclose(new[0], old[0])
    rotation, _ = np.linalg.qr(np.array([[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5], [0.5, -1.0, 1.0]]))
    transformed = (positions @ rotation + [2.0, -3.0, 1.5])[[2, 0, 1]]
    transformed_new, _ = path_geometry_histogram(transformed, 1, weighting="per_leg")
    np.testing.assert_allclose(transformed_new, new, rtol=1e-6, atol=1e-6)
    legs = np.array([1.0, np.sqrt(5.0), 2.0])
    np.testing.assert_allclose(new[1, 0].sum(), 2.0 / legs.prod(), rtol=1e-6)
    np.testing.assert_allclose(old[1, 0].sum(), 2.0 / (legs.sum() / 2) ** 2, rtol=1e-6)

    one_neighbor = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    old_one, counts = path_geometry_histogram(one_neighbor, 0)
    new_one, new_counts = path_geometry_histogram(one_neighbor, 0, weighting="per_leg")
    np.testing.assert_array_equal(counts, new_counts)
    np.testing.assert_allclose(new_one[0], old_one[0])
    np.testing.assert_allclose(new_one[2, 0].sum(), 1.0 / 1.5**4, rtol=1e-6)
    scaled, _ = path_geometry_histogram(2 * one_neighbor, 0, weighting="per_leg")
    np.testing.assert_allclose(scaled[2, 0].sum() / new_one[2, 0].sum(), 2**-4, rtol=1e-6)


@pytest.mark.parametrize(
    "weighting,absorber_angle", [("effective_radius", False), ("per_leg", True)]
)
def test_far_atoms_preserve_paths_with_nonzero_absorber_index(weighting, absorber_angle):
    local = np.array([[1.2, 0.1, 0.0], [0.0, 0.0, 0.0], [0.2, 1.4, 0.3]])
    full = np.array(
        [[20.0, 0.0, 0.0], local[0], local[1], [-20.0, 0.0, 0.0], local[2]]
    )
    expected, expected_counts = path_geometry_histogram(
        local, 1, weighting=weighting, absorber_angle=absorber_angle
    )
    actual, counts = path_geometry_histogram(
        full, 2, weighting=weighting, absorber_angle=absorber_angle
    )
    np.testing.assert_array_equal(counts, [2, 2, 6])
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(actual, expected)
    for actual_record, expected_record in zip(
        path_geometry_records(full, 2), path_geometry_records(local, 1)
    ):
        for key in expected_record:
            np.testing.assert_array_equal(actual_record[key], expected_record[key])


@pytest.mark.parametrize(
    "radius,expected_counts", [(4.5, [1, 0, 1]), (9.0, [1, 0, 0]), (9.001, [0, 0, 0])]
)
def test_atom_cutoff_and_closed_path_length_boundary(radius, expected_counts):
    positions = np.array([[30.0, 0.0, 0.0], [0.0, 0.0, 0.0], [radius, 0.0, 0.0]])
    _, counts = path_geometry_histogram(positions, 1, r_max=9.0, num_radial=64)
    np.testing.assert_array_equal(counts, expected_counts)
    three, four = path_geometry_records(positions, 1, r_max=9.0, num_radial=64)
    assert len(three["x"]) == 0
    assert len(four["x"]) == expected_counts[2]
    if radius == 4.5:
        np.testing.assert_array_equal(four["x"], [[0.5, 0.5, 0.5, 0.5, 0.0, 0.0]])
        np.testing.assert_array_equal(four["node"], [62])
        np.testing.assert_array_equal(four["fraction"], [1.0])
