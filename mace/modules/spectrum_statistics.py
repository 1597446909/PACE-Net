"""Fused CPU path statistics for the existing v15 inference heads."""

import numpy as np
from numba import njit


@njit(nogil=True)
def _add_path(env, phase, vertex, channel, lengths, e, f, degeneracy, revisit):
    total = lengths.sum()
    radius = total * 0.5
    if radius > 9.0:
        return
    coordinate = radius * (255.0 / 9.0)
    left = min(int(coordinate), 254)
    fraction = coordinate - left
    a, b, c = lengths[:3]
    if channel == 0:
        mu = np.array(
            [
                (c * c - a * a - b * b) / (2 * a * b),
                (a * a - b * b - c * c) / (2 * b * c),
            ]
        )
        ca = (a * a + c * c - b * b) / (2 * a * c)
    else:
        d = lengths[3]
        mu = np.array(
            [
                (e * e - a * a - b * b) / (2 * a * b),
                (f * f - b * b - c * c) / (2 * b * c),
                (e * e - c * c - d * d) / (2 * c * d),
            ]
        )
        ca = (a * a + d * d - f * f) / (2 * a * d)
    shape = np.array([1.0, mu.mean(), mu.prod(), lengths.std() / lengths.mean(), ca])
    propagation = degeneracy / lengths.prod()
    for k in range(5):
        value = propagation * shape[k]
        phase[channel, k, left] += value * (1 - fraction)
        phase[channel, k, left + 1] += value * fraction
        if k < 4:
            value = degeneracy / (radius * radius) * shape[k]
            env[channel, k, left] += value * (1 - fraction)
            env[channel, k, left + 1] += value * fraction

    # Preserve the vertex branch's float32 normalized path-record convention.
    x = (lengths / 9.0).astype(np.float32).astype(np.float64)
    a, b, c = x[:3]
    if channel == 0:
        mu = np.array(
            [
                (c * c - a * a - b * b) / (2 * a * b),
                (a * a - b * b - c * c) / (2 * b * c),
            ]
        )
        ca = (a * a + c * c - b * b) / (2 * a * c)
    else:
        d = x[3]
        e = float(np.float32(e / 9.0))
        f = float(np.float32(f / 9.0))
        mu = np.array(
            [
                (e * e - a * a - b * b) / (2 * a * b),
                (f * f - b * b - c * c) / (2 * b * c),
                (e * e - c * c - d * d) / (2 * c * d),
            ]
        )
        ca = (a * a + d * d - f * f) / (2 * a * d)
    polynomials = np.empty((len(mu), 3), dtype=np.float32)
    for j in range(len(mu)):
        z = min(1.0, max(-1.0, mu[j]))
        polynomials[j, 0] = 1.0
        polynomials[j, 1] = z
        polynomials[j, 2] = (3 * z * z - 1) / 2
    weight = np.float32(np.float32(propagation) * np.float32(ca))
    frac32 = np.float32(fraction)
    offset = 0 if channel == 0 else (36 if revisit else 9)
    for p in range(3):
        for q in range(3):
            if channel == 0:
                value = np.float32(
                    0.5
                    * np.float32(
                        polynomials[0, p] * polynomials[1, q]
                        + polynomials[1, p] * polynomials[0, q]
                    )
                )
                value = np.float32(value * weight)
                index = offset + 3 * p + q
                vertex[index, left] += np.float32(value * np.float32(1 - frac32))
                vertex[index, left + 1] += np.float32(value * frac32)
            else:
                for r in range(3):
                    forward = np.float32(
                        np.float32(polynomials[0, p] * polynomials[1, q])
                        * polynomials[2, r]
                    )
                    reverse = np.float32(
                        np.float32(polynomials[2, p] * polynomials[1, q])
                        * polynomials[0, r]
                    )
                    value = np.float32(
                        np.float32(0.5 * np.float32(forward + reverse)) * weight
                    )
                    index = offset + 9 * p + 3 * q + r
                    vertex[index, left] += np.float32(value * np.float32(1 - frac32))
                    vertex[index, left + 1] += np.float32(value * frac32)


@njit(nogil=True)
def path_statistics(positions):
    """Absorber is row zero; positions already contain the 9 A image cluster."""
    n = len(positions)
    distances = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            distances[i, j] = np.sqrt(np.sum((positions[i] - positions[j]) ** 2))
    radii = distances[0]
    env = np.zeros((2, 4, 256))
    phase = np.zeros((2, 5, 256))
    vertex = np.zeros((63, 256))
    for i in range(1, n):
        for j in range(i + 1, n):
            legs = np.array([radii[i], distances[i, j], radii[j]])
            _add_path(env, phase, vertex, 0, legs, 0.0, 0.0, 2.0, False)
    for j in range(n):
        for i in range(1, n):
            if i == j:
                continue
            first = radii[i] + distances[i, j]
            if first + radii[j] > 18.0:
                continue
            for l in range(i, n):
                if l == j or first + distances[j, l] + radii[l] > 18.0:
                    continue
                legs = np.array([radii[i], distances[i, j], distances[j, l], radii[l]])
                _add_path(
                    env,
                    phase,
                    vertex,
                    1,
                    legs,
                    radii[j],
                    distances[i, l],
                    1.0 if i == l else 2.0,
                    j == 0,
                )
    return env.astype(np.float32), phase.astype(np.float32), vertex.astype(np.float32)
