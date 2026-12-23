"""Reference-optional clustering and representative environments for vanadium."""

import numpy as np
from numba import njit
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from sklearn.cluster import Birch
from sklearn.decomposition import PCA


@njit(nogil=True)
def _geometry(vectors):
    result = np.empty((len(vectors), 20), dtype=np.float32)
    ideal = np.ones(14)
    ideal[:8] = np.sqrt(3) / 2
    for row in range(len(vectors)):
        v = vectors[row]
        radii = np.sqrt((v * v).sum(axis=1))
        unit = v / radii.reshape(14, 1)
        result[row, :14] = radii
        q = np.zeros(3)
        pairs = np.empty(91)
        pair = 0
        for i in range(14):
            for j in range(14):
                z = min(1.0, max(-1.0, np.dot(unit[i], unit[j])))
                q[0] += (3 * z * z - 1) / 2
                q[1] += (35 * z**4 - 30 * z * z + 3) / 8
                q[2] += (231 * z**6 - 315 * z**4 + 105 * z * z - 5) / 16
                if j > i:
                    pairs[pair] = np.sum((v[i] + v[j]) ** 2)
                    pair += 1
        # Remove cancellation noise at exact crystal symmetry before the square root.
        q[np.abs(q) < 1e-12] = 0
        result[row, 14:17] = np.sqrt(np.maximum(q / 196, 0))
        result[row, 17] = np.sort(pairs)[:7].sum() / (radii * radii).sum()
        lattice = np.dot(radii, ideal) / np.dot(ideal, ideal)
        result[row, 18] = np.sqrt(np.mean((radii / lattice - ideal) ** 2))
        result[row, 19] = lattice
    return result


def geometry_descriptors(index, workers=12):
    result = np.empty((len(index.positions), 20), dtype=np.float32)
    for start in range(0, len(result), 32768):
        positions = index.positions[start : start + 32768]
        _, neighbors = index.tree.query(positions, k=15, workers=workers)
        vectors = index.images[neighbors[:, 1:]] - positions[:, None]
        result[start : start + len(positions)] = _geometry(vectors)
    return result


def classify_distortion(
    descriptors, reference, *, thermal_quantile=0.995, threshold_factor=1.4
):
    """Positive distortions, calibrated against thermal noise in normal BCC."""
    lattice = np.median(reference[:, 19])
    # BCC q4 and q6 for the first fourteen neighbors.
    ideal_q4, ideal_q6 = 0.03636964837266542, 0.5106882308569509

    def measures(x):
        return np.column_stack(
            (
                x[:, 14],
                abs(x[:, 15] - ideal_q4),
                abs(x[:, 16] - ideal_q6),
                x[:, 17],
                x[:, 18],
                abs(x[:, 19] / lattice - 1),
            )
        )

    normal = measures(reference)
    limits = threshold_factor * np.quantile(normal, thermal_quantile, axis=0)
    if np.any(limits <= 0):
        raise ValueError("normal reference must include thermal fluctuations")
    scores = np.max(measures(descriptors) / limits, axis=1)
    return (
        scores > 1,
        scores.astype(np.float32),
        {
            "reference_atoms": len(reference),
            "reference_lattice_A": float(lattice),
            "thermal_quantile": thermal_quantile,
            "threshold_factor": threshold_factor,
            "distortion_limits": limits.tolist(),
            "reference_flagged_fraction": float(
                np.mean(np.max(normal / limits, axis=1) > 1)
            ),
        },
    )


def cluster_environments(
    features,
    geometry,
    distorted=None,
    radius=0.8,
    representatives_per_cluster=128,
    candidates_per_cluster=2048,
    seed=20261026,
    normal_representatives=None,
    *,
    fit_samples=16384,
    pca_variance=0.995,
    equivalence_radius=0.03,
):
    """Cluster all environments, or separate reference-calibrated strata."""
    rng = np.random.default_rng(seed)
    groups = (False, True) if distorted is not None else (None,)
    samples = []
    for group in groups:
        indices = (
            np.arange(len(features))
            if group is None
            else np.flatnonzero(distorted == group)
        )
        if len(indices):
            size = (
                min(len(indices), fit_samples)
                if group is None
                else min(
                    len(indices),
                    max(256, round(fit_samples * len(indices) / len(features))),
                )
            )
            samples.append(rng.choice(indices, size, replace=False))
    sample = np.concatenate(samples)
    raw = np.asarray(features[sample], dtype=np.float64)
    mean = raw.mean(axis=0)
    # A global signal floor keeps symmetry-zero channels from amplifying FP32 noise.
    scale = np.maximum(raw.std(axis=0), 1e-3 * np.sqrt(np.mean(raw**2)))
    pca = PCA(n_components=pca_variance, svd_solver="full").fit((raw - mean) / scale)
    geom_mean = geometry[sample].mean(axis=0)
    geom_scale = np.maximum(
        geometry[sample].std(axis=0),
        1e-3 * np.mean(abs(geometry[sample]), axis=0) + 1e-8,
    )

    def transform(indices):
        encoded = pca.transform((np.asarray(features[indices]) - mean) / scale)
        structural = (geometry[indices] - geom_mean) / geom_scale
        return np.concatenate(
            (
                encoded / np.sqrt(features.shape[1]),
                structural / np.sqrt(geometry.shape[1]),
            ),
            axis=1,
        ).astype(np.float32)

    projected = transform(sample)
    centers, strata = [], []
    for group in groups:
        selected = projected if group is None else projected[distorted[sample] == group]
        if not len(selected):
            continue
        if group is False:
            # The normal-reference gate already identifies one thermally broadened
            # BCC class. Its internal distribution is covered by quadrature below.
            centers.append(selected.mean(axis=0))
            strata.append(False)
            continue
        prototypes = (
            Birch(threshold=radius, n_clusters=None).fit(selected).subcluster_centers_
        )
        if len(prototypes) > 1:
            merged = fcluster(
                linkage(prototypes, method="complete"), radius / 2, criterion="distance"
            )
            prototypes = np.array(
                [prototypes[merged == k].mean(axis=0) for k in np.unique(merged)]
            )
        centers.extend(prototypes)
        strata.extend([group] * len(prototypes))
    centers = np.asarray(centers)
    strata = np.asarray(strata)
    labels = np.empty(len(features), dtype=np.int32)
    max_radius = np.zeros(len(centers))
    squared_radius_sum = np.zeros(len(centers))
    for start in range(0, len(features), 16384):
        indices = np.arange(start, min(start + 16384, len(features)))
        x = transform(indices)
        for group in groups:
            subset = (
                np.arange(len(indices))
                if group is None
                else np.flatnonzero(distorted[indices] == group)
            )
            candidates = np.flatnonzero(strata == group)
            if not len(subset):
                continue
            distances = cdist(x[subset], centers[candidates], metric="sqeuclidean")
            local = distances.argmin(axis=1)
            nearest = distances[np.arange(len(subset)), local]
            assigned = candidates[local]
            labels[indices[subset]] = assigned
            np.maximum.at(max_radius, assigned, nearest)
            squared_radius_sum += np.bincount(
                assigned, weights=nearest, minlength=len(centers)
            )
    counts = np.bincount(labels, minlength=len(centers))
    used = counts > 0
    remap = np.cumsum(used) - 1
    labels = remap[labels].astype(np.int32)
    counts = counts[used]
    order = np.argsort(labels)
    offsets = np.r_[0, np.cumsum(counts)]
    representatives, masses, representative_clusters = [], [], []
    equivalence_distance2 = equivalence_radius**2
    cluster_strata = strata[used]
    for cluster, count in enumerate(counts):
        members = order[offsets[cluster] : offsets[cluster + 1]]
        candidates = rng.choice(
            members, min(count, candidates_per_cluster), replace=False
        )
        x = transform(candidates)
        distances = cdist(x, x, metric="sqeuclidean")
        # A much smaller radius than the class radius suppresses duplicate sites,
        # including FP32 coordinate/feature noise in perfect periodic crystals.
        if distances.max() < equivalence_distance2:
            selected = [0]
            quadrature_weights = np.ones(1)
        else:
            width = np.median(distances[distances > equivalence_distance2])
            kernel = np.exp(-distances / width)
            target = kernel.mean(axis=0)
            accumulated = np.zeros(len(candidates))
            available = np.ones(len(candidates), dtype=bool)
            selected = []
            limit = representatives_per_cluster
            if (
                distorted is not None
                and not cluster_strata[cluster]
                and normal_representatives is not None
            ):
                limit = normal_representatives
            for step in range(min(limit, len(candidates))):
                score = (step + 1) * target - accumulated
                score[~available] = -np.inf
                best = score.argmax()
                selected.append(best)
                accumulated += kernel[best]
                available[distances[best] < equivalence_distance2] = False
                if not available.any():
                    break
            # Positive quadrature preserves unequal populations of repeated environments.
            quadrature_weights, _ = nnls(
                np.vstack(
                    (
                        kernel[:, selected],
                        np.full((1, len(selected)), np.sqrt(len(candidates))),
                    )
                ),
                np.r_[target, np.sqrt(len(candidates))],
                maxiter=10 * len(selected),
            )
            quadrature_weights /= quadrature_weights.sum()
        retained = quadrature_weights > 1e-8
        sites = candidates[np.asarray(selected)[retained]]
        quadrature_weights = quadrature_weights[retained]
        quadrature_weights /= quadrature_weights.sum()
        representatives.extend(sites)
        masses.extend(count * quadrature_weights)
        representative_clusters.extend([cluster] * len(sites))
    report = {
        "clusters": int(used.sum()),
        "radius": radius,
        "sample_atoms": len(sample),
        "pca_dimensions": int(pca.n_components_),
        "pca_retained_variance": float(pca.explained_variance_ratio_.sum()),
        "max_assignment_radius": float(np.sqrt(max_radius.max())),
        "representatives": len(representatives),
        "representatives_per_cluster_limit": representatives_per_cluster,
        "candidates_per_cluster_limit": candidates_per_cluster,
        "equivalence_radius": float(np.sqrt(equivalence_distance2)),
        "cluster_counts": counts.tolist(),
        "representative_clusters": representative_clusters,
        "cluster_rms_radius": np.sqrt(squared_radius_sum[used] / counts).tolist(),
        "singleton_population_fraction": float(
            counts[counts == 1].sum() / len(features)
        ),
    }
    if distorted is not None:
        report.update(
            normal_clusters=int(np.sum(used & ~strata)),
            distorted_clusters=int(np.sum(used & strata)),
            distorted_atoms=int(distorted.sum()),
            normal_representatives_limit=normal_representatives,
        )
        distorted_centers = centers[used & strata]
        if len(distorted_centers) > 1:
            separations = cdist(distorted_centers, distorted_centers)
            np.fill_diagonal(separations, np.inf)
            report["distorted_centroid_nearest_distance_quantiles"] = np.quantile(
                separations.min(axis=1), [0, 0.1, 0.5, 0.9, 1]
            ).tolist()
    return labels, np.asarray(representatives), np.asarray(masses), report
