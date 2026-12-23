"""Compare isolated defects using shared-site reference means and paired uncertainty."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = ("control", "vacancy", "shear", "screw", "edge")
LABELS = ("BCC control", "Vacancies", "Local shear", "Screw dipole", "Edge dipole")
COLORS = ("#222222", "#c33e38", "#da8a20", "#8c58a8", "#25859b")


def first_peak(curves, r):
    """First R peak height, position, and absolute half-height width."""
    curves = np.asarray(curves)
    shape = curves.shape[:-1]
    flat = curves.reshape(-1, len(r))
    window = np.flatnonzero((r >= 1.5) & (r <= 3.1))
    indices = window[flat[:, window].argmax(axis=1)]
    heights = flat[np.arange(len(flat)), indices]
    widths = []
    for row, peak, height in zip(flat, indices, heights):
        half = height / 2
        left = np.flatnonzero(row[:peak] < half)[-1]
        right = peak + np.flatnonzero(row[peak:] < half)[0]
        xl = r[left] + (half - row[left]) / (row[left + 1] - row[left]) * (
            r[left + 1] - r[left]
        )
        xr = r[right - 1] + (half - row[right - 1]) / (row[right] - row[right - 1]) * (
            r[right] - r[right - 1]
        )
        widths.append(xr - xl)
    return (
        heights.reshape(shape),
        r[indices].reshape(shape),
        np.asarray(widths).reshape(shape),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sample = np.load(args.root / "reference/sampling.npz")
    strata, population = sample["strata"], sample["population"]
    spectra = []
    for case in CASES:
        archive = np.load(args.root / "reference" / case / "spectra.npz")
        spectra.append(archive["spectra"])
    spectra = np.stack(spectra, axis=1).astype(float)
    k = archive["k"].astype(float)
    n_k = len(k)
    totals = np.array(
        [
            int(sample["total_atoms"]),
            int(sample["vacancy_atoms"]),
            int(sample["total_atoms"]),
            int(sample["total_atoms"]),
            int(sample["total_atoms"]),
        ]
    )
    means = np.zeros((5, n_k))
    covariance = np.zeros((5 * n_k, 5 * n_k))
    for code, count in enumerate(population):
        if count:
            selected = spectra[strata == code]
            weighted = selected * (count / totals)[None, :, None]
            means += weighted.mean(axis=0)
            if len(selected) < count:
                y = (weighted * k**2).reshape(len(selected), -1)
                y -= y.mean(axis=0)
                covariance += (
                    (1 - len(selected) / count)
                    * (y.T @ y)
                    / (len(selected) * (len(selected) - 1))
                )
    y = means * k**2
    rng = np.random.default_rng(2026103102)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    deviations = (
        rng.normal(size=(1000, 5 * n_k)) * np.sqrt(np.maximum(eigenvalues, 0))
    ) @ eigenvectors.T
    draws = y[None, :, :] + deviations.reshape(1000, 5, n_k)
    r = np.linspace(0, 8, 801)
    intervals = np.diff(k)
    weights = np.r_[
        intervals[0] / 2, (intervals[:-1] + intervals[1:]) / 2, intervals[-1] / 2
    ]
    transform = (weights * np.hanning(n_k) / np.sqrt(2 * np.pi))[:, None] * np.exp(
        2j * np.outer(k, r)
    )
    ft = y @ transform
    ft_draws = (draws.reshape(-1, n_k) @ transform).reshape(1000, 5, len(r))
    magnitude, draw_magnitude = abs(ft), abs(ft_draws)
    height, position, width = first_peak(magnitude, r)
    bh, bp, bw = first_peak(draw_magnitude, r)
    height_change = 100 * (height[1:] / height[0] - 1)
    width_change = 100 * (width[1:] / width[0] - 1)
    bh_change = 100 * (bh[:, 1:] / bh[:, 0, None] - 1)
    bw_change = 100 * (bw[:, 1:] / bw[:, 0, None] - 1)
    band = (r >= 1) & (r <= 8)
    ref = magnitude[0, band]
    bref = draw_magnitude[:, 0, band]
    metrics, shape_changes, bootstrap_shapes = [], [], []
    representative_errors = {}
    for i, case in enumerate(CASES):
        prediction = np.load(args.root / "prediction" / case / "spectra.npz")
        np.testing.assert_array_equal(prediction["k"], k)
        estimate = prediction["average"] * k**2
        radius = np.quantile(np.linalg.norm(draws[:, i] - y[i], axis=1), 0.95)
        representative_errors[case] = {
            "relative_k2chi": float(
                np.linalg.norm(estimate - y[i]) / np.linalg.norm(y[i])
            ),
            "conservative_approximate_95_percent_upper_bound": float(
                (np.linalg.norm(estimate - y[i]) + radius)
                / (np.linalg.norm(y[i]) - radius)
            ),
        }
        if i == 0:
            continue
        curve = magnitude[i, band]
        scale = curve @ ref / (ref @ ref)
        shape_change = 100 * np.linalg.norm(curve - scale * ref) / np.linalg.norm(curve)
        bcurve = draw_magnitude[:, i, band]
        bscale = np.sum(bcurve * bref, axis=1) / np.sum(bref * bref, axis=1)
        bshape = (
            100
            * np.linalg.norm(bcurve - bscale[:, None] * bref, axis=1)
            / np.linalg.norm(bcurve, axis=1)
        )
        shape_changes.append(shape_change)
        bootstrap_shapes.append(bshape)
        dk = 100 * np.linalg.norm(y[i] - y[0]) / np.linalg.norm(y[0])
        bdk = (
            100
            * np.linalg.norm(draws[:, i] - draws[:, 0], axis=1)
            / np.linalg.norm(draws[:, 0], axis=1)
        )
        row = {
            "case": case,
            "atoms": int(totals[i]),
            "k2_relative_difference_percent": float(dk),
            "k2_difference_95_percent_interval": np.quantile(
                bdk, [0.025, 0.975]
            ).tolist(),
            "first_peak_R_A": float(position[i]),
            "first_peak_height": float(height[i]),
            "first_peak_height_change_percent": float(height_change[i - 1]),
            "first_peak_height_change_95_percent_interval": np.quantile(
                bh_change[:, i - 1], [0.025, 0.975]
            ).tolist(),
            "first_peak_fwhm_A": float(width[i]),
            "first_peak_fwhm_change_percent": float(width_change[i - 1]),
            "first_peak_fwhm_change_95_percent_interval": np.quantile(
                bw_change[:, i - 1], [0.025, 0.975]
            ).tolist(),
            "R_shape_change_after_amplitude_fit_percent": float(shape_change),
            "R_shape_change_95_percent_interval": np.quantile(
                bshape, [0.025, 0.975]
            ).tolist(),
        }
        metrics.append(row)
    bshape = np.column_stack(bootstrap_shapes)
    report = {
        "method": "Shared-site stratified population means. Joint finite-population covariance and 1000 Gaussian mean bootstrap draws preserve cross-case correlation. Figures use these reference means, not representative compression means.",
        "reference_parent_sites": len(strata),
        "strata": int(np.count_nonzero(population)),
        "first_peak_window_A": [1.5, 3.1],
        "width_definition": "Absolute half-height crossing on each side of the first peak; no baseline subtraction.",
        "shape_definition": "Relative L2 difference of R magnitudes on 1-8 A after fitting a single least-squares amplitude factor to the control. Separates profile changes from uniform amplitude changes.",
        "fourier": {
            "k_range": [0.0, 10.0],
            "k_weight": 2,
            "window": "Hann",
            "phase_correction": False,
            "normalization": "1/sqrt(2 pi)",
        },
        "control": {
            "atoms": int(totals[0]),
            "first_peak_R_A": float(position[0]),
            "first_peak_height": float(height[0]),
            "first_peak_fwhm_A": float(width[0]),
        },
        "metrics": metrics,
        "representative_errors": representative_errors,
        "largest_peak_strength_change_probabilities": {
            case: float(np.mean(np.abs(bh_change).argmax(axis=1) == i))
            for i, case in enumerate(CASES[1:])
        },
        "largest_R_shape_change_probabilities": {
            case: float(np.mean(bshape.argmax(axis=1) == i))
            for i, case in enumerate(CASES[1:])
        },
        "conditions": {
            case: json.loads(
                (args.root / "input" / case / "generation.json").read_text()
            )
            for case in CASES
        },
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        args.output / "comparison.npz",
        cases=CASES,
        k=k,
        r=r,
        mean_chi=means,
        k2chi=y,
        ft=ft,
        joint_mean_k2_covariance=covariance,
    )
    np.savetxt(
        args.output / "k_space.dat",
        np.column_stack((k, y.T)),
        header="k " + " ".join(CASES) + " (k2chi)",
    )
    np.savetxt(
        args.output / "r_space.dat",
        np.column_stack((r, magnitude.T)),
        header="R " + " ".join(CASES) + " (abs_FT_k2chi)",
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    for i, label in enumerate(LABELS):
        axes[0, 0].plot(k, y[i], color=COLORS[i], lw=1.35, label=label)
        axes[0, 1].plot(r, magnitude[i], color=COLORS[i], lw=1.35, label=label)
        if i:
            axes[1, 0].plot(k, y[i] - y[0], color=COLORS[i], lw=1.1)
            axes[1, 1].plot(r, magnitude[i] - magnitude[0], color=COLORS[i], lw=1.1)
    axes[0, 0].set(
        title=r"$k^2$-weighted $k$ space", ylabel=r"$k^2\chi(k)$ ($\mathrm{\AA}^{-2}$)"
    )
    axes[0, 1].set(
        title=r"$R$ space: magnitude of FT[$k^2\chi(k)$]",
        ylabel=r"$|\widetilde\chi_2(R)|$ ($\mathrm{\AA}^{-3}$)",
    )
    axes[1, 0].set(title="Defect - control", ylabel=r"$\Delta[k^2\chi(k)]$")
    axes[1, 1].set(
        title="Difference of FT magnitudes", ylabel=r"$\Delta|\widetilde\chi_2(R)|$"
    )
    for ax in axes[:, 0]:
        ax.set(xlim=(0, 10), xlabel=r"$k$ ($\mathrm{\AA}^{-1}$)")
    for ax in axes[:, 1]:
        ax.set(xlim=(0, 8), xlabel=r"$R$ ($\mathrm{\AA}$; no phase correction)")
    for ax in axes[0]:
        ax.legend(frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.axhline(0, color=".5", lw=0.7)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.13)
    fig.suptitle(
        "Isolated defects in BCC V: matched global thermal noise\n"
        "Vacancies 2.34375% | 264 shear patches | Screw / edge dipoles: approximately 3.53e15 m$^{-2}$",
        fontsize=12,
    )
    fig.savefig(args.output / "defect_types_k_R.png", dpi=190)
    fig.savefig(args.output / "defect_types_k_R.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for ax, values, boot, title, ylabel in zip(
        axes,
        (height_change, width_change, shape_changes),
        (bh_change, bw_change, bshape),
        (
            "First R peak height",
            "First R peak width",
            "R profile after amplitude fitting",
        ),
        ("Change (%)", "FWHM change (%)", "Relative shape difference (%)"),
    ):
        ci = np.quantile(boot, [0.025, 0.975], axis=0)
        values = np.asarray(values)
        ax.bar(np.arange(4), values, color=COLORS[1:], alpha=0.85)
        ax.errorbar(
            np.arange(4),
            ci.mean(axis=0),
            yerr=(ci[1] - ci[0]) / 2,
            fmt="none",
            ecolor="black",
            capsize=3,
        )
        ax.set(xticks=np.arange(4), xticklabels=LABELS[1:], title=title, ylabel=ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.axhline(0, color=".5", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Peak strength and shape changes | paired approximate 95% confidence intervals",
        fontsize=12,
    )
    fig.savefig(args.output / "defect_type_metrics.png", dpi=190)
    fig.savefig(args.output / "defect_type_metrics.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for i in (3, 4):
        difference = draws[:, i] - draws[:, 0]
        lo, hi = np.quantile(difference, [0.025, 0.975], axis=0)
        axes[0].fill_between(k, lo, hi, color=COLORS[i], alpha=0.18)
        axes[0].plot(k, y[i] - y[0], color=COLORS[i], label=LABELS[i])
        difference = draw_magnitude[:, i] - draw_magnitude[:, 0]
        lo, hi = np.quantile(difference, [0.025, 0.975], axis=0)
        axes[1].fill_between(r, lo, hi, color=COLORS[i], alpha=0.18)
        axes[1].plot(r, magnitude[i] - magnitude[0], color=COLORS[i], label=LABELS[i])
    axes[0].set(
        xlabel=r"$k$ ($\mathrm{\AA}^{-1}$)",
        ylabel=r"$\Delta[k^2\chi(k)]$",
        xlim=(0, 10),
    )
    axes[1].set(
        xlabel=r"$R$ ($\mathrm{\AA}$; no phase correction)",
        ylabel=r"$\Delta|\widetilde\chi_2(R)|$",
        xlim=(0, 8),
    )
    for ax in axes:
        ax.axhline(0, color=".5", lw=0.7)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle(
        "Dislocation differences at expanded scale | paired pointwise 95% intervals",
        fontsize=12,
    )
    fig.savefig(args.output / "dislocation_difference_zoom.png", dpi=190)
    fig.savefig(args.output / "dislocation_difference_zoom.pdf")
    print(
        json.dumps(
            {"metrics": metrics, "representative_errors": representative_errors}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
