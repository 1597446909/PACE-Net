"""Plot representative spectrum predictions at error percentiles."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


PERCENTILES = (25, 50, 75, 90)


def _r_transform(k, loss):
    r = np.linspace(
        loss["r_min"],
        loss["r_max"],
        round((loss["r_max"] - loss["r_min"]) / loss["r_step"]) + 1,
    )
    intervals = np.diff(k)
    weights = np.r_[
        intervals[0] / 2,
        (intervals[1:] + intervals[:-1]) / 2,
        intervals[-1] / 2,
    ]
    transform = (k**2 * np.hanning(len(k)) * weights / np.sqrt(2 * np.pi))[
        :, None
    ] * np.exp(2j * np.outer(k, r))
    return r, transform


def plot_percentiles(run, output, selection_file=None):
    run = Path(run)
    output = Path(output)
    report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    with np.load(run / "predictions.npz") as archive:
        predictions = dict(archive)
    if report["loss"]["kind"] != "weighted_r":
        raise ValueError("percentile ranking requires weighted_r metrics")

    output.mkdir(parents=True, exist_ok=True)
    k = predictions["k_grid"].astype(float)
    r, transform = _r_transform(k, report["loss"])
    fixed_selections = (
        json.loads(Path(selection_file).read_text(encoding="utf-8"))
        if selection_file is not None
        else None
    )
    selections = {}
    for split in ("train", "validation", "test"):
        if f"{split}_prediction" not in predictions:
            continue
        ids = predictions[f"{split}_sample_ids"].tolist()
        sample_metrics = {
            row["sample_id"]: row["model"]["r_loss"]
            for row in report["splits"][split]["samples"]
        }
        if fixed_selections is None:
            ranked = sorted(ids, key=sample_metrics.__getitem__)
            selected = [ranked[round((len(ranked) - 1) * q / 100)] for q in PERCENTILES]
        else:
            selected = [row["sample_id"] for row in fixed_selections[split]]
        selections[split] = [
            {"percentile": q, "sample_id": sample, "r_loss": sample_metrics[sample]}
            for q, sample in zip(PERCENTILES, selected)
        ]

        figure = Figure(figsize=(20, 10), layout="constrained")
        axes = figure.subplots(len(PERCENTILES), 4, squeeze=False)
        for row, (percentile, sample) in enumerate(zip(PERCENTILES, selected)):
            index = ids.index(sample)
            reference = predictions[f"{split}_reference"][index]
            prediction = predictions[f"{split}_prediction"][index]
            axes[row, 0].plot(k, reference, color="#202B38", label="reference")
            axes[row, 0].plot(k, prediction, color="#D97728", label="prediction")
            axes[row, 1].plot(k, reference * k**2, color="#202B38", label="reference")
            axes[row, 1].plot(k, prediction * k**2, color="#D97728", label="prediction")
            axes[row, 2].plot(
                r, np.abs(reference @ transform), color="#202B38", label="reference"
            )
            axes[row, 2].plot(
                r, np.abs(prediction @ transform), color="#D97728", label="prediction"
            )
            residual_r = (prediction - reference) @ transform
            reference_r = reference @ transform
            band_errors = []
            for low, high in ((0, 3), (3, 5), (5, 7), (7, 9)):
                mask = (r >= low) & (r < high)
                band_errors.append(
                    np.sqrt(
                        (np.abs(residual_r[mask]) ** 2).sum()
                        / (np.abs(reference_r[mask]) ** 2).sum()
                    )
                )
            title = f"P{percentile}: {sample} (R loss {sample_metrics[sample]:.4g})"
            axes[row, 0].set(title=title, xlabel="k (1/A)", ylabel="χ(k)")
            axes[row, 1].set(title=title, xlabel="k (1/A)", ylabel="k²χ(k)")
            axes[row, 2].set(title=title, xlabel="R (A)", ylabel="|FT[k²χ(k)]|")
            axes[row, 2].set_title(
                "R relative error 0–3/3–5/5–7/7–9 Å: "
                + "/".join(f"{value:.2f}" for value in band_errors),
                fontsize=9,
            )
            axes[row, 3].plot(r, residual_r.real, label="real error")
            axes[row, 3].plot(r, residual_r.imag, label="imag error")
            axes[row, 3].set(xlabel="R (A)", ylabel="Complex FT error")
            for axis in axes[row]:
                axis.grid(alpha=0.15)
        axes[0, 0].legend(fontsize=8)
        axes[0, 3].legend(fontsize=8)
        for extension in ("png", "pdf"):
            figure.savefig(output / f"{split}_p25_p50_p75_p90.{extension}", dpi=180)

    (output / "percentile_samples.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    return selections


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection-file")
    args = parser.parse_args(argv)
    plot_percentiles(args.run, args.output, args.selection_file)


if __name__ == "__main__":
    main()
