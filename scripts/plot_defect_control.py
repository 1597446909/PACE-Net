"""Compare per-absorber means in k space and k-squared weighted R space."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pace_net.cli.eval_spectrum import fourier_transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defect", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    defect = np.load(args.defect / "spectra.npz")
    control = np.load(args.control / "spectra.npz")
    np.testing.assert_array_equal(defect["k"], control["k"])
    k = defect["k"].astype(float)
    chi_d, chi_c = defect["average"], control["average"]
    r = np.linspace(0, 10, 1001)
    ft_d = fourier_transform(k, chi_d, r_grid=r)
    ft_c = fourier_transform(k, chi_c, r_grid=r)
    y_d, y_c = k**2 * chi_d, k**2 * chi_c
    np.savez(
        args.output / "comparison.npz",
        k=k,
        r=r,
        defect_chi=chi_d,
        control_chi=chi_c,
        defect_ft=ft_d,
        control_ft=ft_c,
    )
    np.savetxt(
        args.output / "k_space.dat",
        np.column_stack((k, chi_c, chi_d, y_c, y_d, y_d - y_c)),
        header="k chi_control chi_defect k2chi_control k2chi_defect delta_k2chi",
    )
    np.savetxt(
        args.output / "r_space.dat",
        np.column_stack(
            (r, abs(ft_c), abs(ft_d), ft_c.real, ft_c.imag, ft_d.real, ft_d.imag)
        ),
        header="R abs_FT_control abs_FT_defect Re_FT_control Im_FT_control Re_FT_defect Im_FT_defect",
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 7.4),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    blue, orange = "#235a91", "#cb6226"
    axes[0, 0].plot(k, y_c, color=blue, lw=1.6, label="BCC control (1,024,000 atoms)")
    axes[0, 0].plot(
        k, y_d, color=orange, lw=1.4, label="With defects (1,000,000 atoms)"
    )
    axes[0, 0].set(
        title=r"$k$ space: $k^2\chi(k)$", ylabel=r"$k^2\chi(k)$ ($\mathrm{\AA}^{-2}$)"
    )
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 1].plot(r, abs(ft_c), color=blue, lw=1.6, label="BCC control")
    axes[0, 1].plot(r, abs(ft_d), color=orange, lw=1.4, label="With defects")
    axes[0, 1].set(
        title=r"$R$ space: magnitude of FT[$k^2\chi(k)$]",
        ylabel=r"$|\widetilde\chi_2(R)|$ ($\mathrm{\AA}^{-3}$)",
    )
    axes[0, 1].legend(frameon=False, fontsize=9)
    axes[1, 0].plot(k, y_d - y_c, color=orange, lw=1.1)
    axes[1, 0].set(
        xlabel=r"$k$ ($\mathrm{\AA}^{-1}$)",
        ylabel=r"$\Delta[k^2\chi(k)]$",
        title="Defect - control",
    )
    axes[1, 1].plot(r, abs(ft_d) - abs(ft_c), color=orange, lw=1.1)
    axes[1, 1].set(
        xlabel=r"$R$ ($\mathrm{\AA}$; no phase correction)",
        ylabel=r"$\Delta|\widetilde\chi_2(R)|$",
        title="Difference of FT magnitudes",
    )
    for ax in axes[1]:
        ax.axhline(0, color="0.5", lw=0.7)
    for ax in axes[:, 0]:
        ax.set_xlim(k[0], k[-1])
    for ax in axes[:, 1]:
        ax.set_xlim(0, 8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle(
        "BCC V: matched thermal disorder, with and without added defects\n"
        r"Per-absorber means | $a=2.985$ $\mathrm{\AA}$, $\sigma=0.04$ $\mathrm{\AA}$ | FT: Hann window, $k=0$-$10$ $\mathrm{\AA}^{-1}$",
        fontsize=12,
    )
    fig.savefig(args.output / "defect_vs_control.png", dpi=200)
    fig.savefig(args.output / "defect_vs_control.pdf")
    report = {
        "defect_prediction": str(args.defect),
        "control_prediction": str(args.control),
        "k2chi_relative_difference": float(
            np.linalg.norm(y_d - y_c) / np.linalg.norm(y_c)
        ),
        "r_magnitude_relative_difference_0_8A": float(
            np.linalg.norm((abs(ft_d) - abs(ft_c))[r <= 8])
            / np.linalg.norm(abs(ft_c)[r <= 8])
        ),
        "fourier": {
            "k_min": float(k[0]),
            "k_max": float(k[-1]),
            "k_weight": 2,
            "window": "Hann",
            "phase_correction": False,
            "formula": "FT(R) = integral k^2 chi(k) Hann(k) exp(2 i k R) dk / sqrt(2 pi)",
            "normalization": "Per-absorber means; no independent peak/amplitude rescaling.",
        },
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
