"""Run spectrum prediction and optional reference-spectrum evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pace_net.data.spectrum import read_chi, read_feff
from pace_net.modules.spectrum import load_spectrum_model


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict chi(k) spectra from FEFF structure inputs."
    )
    parser.add_argument("--model", required=True, type=Path, help="Spectrum checkpoint")
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help=(
            "A feff.inp file, a sample directory, or a directory of sample directories"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output file for one sample or output directory for a batch",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Read chi.dat labels and write metrics and comparison figures",
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device for model inference"
    )
    return parser.parse_args(argv)


def _find_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.name != "feff.inp":
            raise ValueError(f"Input file must be named feff.inp: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise ValueError(f"Input does not exist: {input_path}")

    direct_input = input_path / "feff.inp"
    if direct_input.is_file():
        return [direct_input]

    if (input_path / "train").is_dir():
        inputs = sorted(path for directory in ("train", "valid", "test")
                        for path in (input_path / directory).glob("*/feff.inp"))
    else:
        inputs = sorted(input_path.glob("*/feff.inp"))
    if not inputs:
        raise ValueError(f"No sample feff.inp files under: {input_path}")
    return inputs


def _model_k_grid(model: object) -> np.ndarray:
    k_grid = model.k_grid.detach().cpu().numpy().astype(float, copy=False)
    if k_grid.ndim != 1 or k_grid.size < 2:
        raise ValueError(
            "Model k_grid must be a one-dimensional grid with at least two points"
        )
    if not np.isfinite(k_grid).all() or not np.all(np.diff(k_grid) > 0.0):
        raise ValueError("Model k_grid must contain finite, strictly increasing values")
    return k_grid


def _loss_scales(metadata: dict[str, object]) -> tuple[float, float]:
    scales = metadata["loss_scales"]
    return float(scales["s0"]), float(scales["s2"])


def _write_prediction(path: Path, k_grid: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.column_stack((k_grid, prediction)),
        header="k chi",
        fmt="%.10g",
    )


def _metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    k_grid: np.ndarray,
    loss_scales: tuple[float, float],
) -> dict[str, float]:
    residual = prediction - reference
    weighted_residual = k_grid**2 * residual
    s0, s2 = loss_scales
    return {
        "rmse_chi": float(np.sqrt(np.mean(residual**2))),
        "rmse_k2_chi": float(np.sqrt(np.mean(weighted_residual**2))),
        "normalized_loss": float(
            0.5 * np.mean((residual / s0) ** 2)
            + 0.5 * np.mean((weighted_residual / s2) ** 2)
        ),
    }


def fourier_transform(
    k_grid: np.ndarray,
    chi: np.ndarray,
    *,
    r_grid: np.ndarray,
) -> np.ndarray:
    """Return the complex, Hann-windowed k²-weighted EXAFS transform.

    The convention is ``chi(R) = 1/sqrt(2*pi) integral dk k² chi(k)
    w(k) exp(2 i k R)``.  Direct trapezoidal integration keeps this
    definition valid for any strictly increasing model grid.
    """

    window = np.hanning(k_grid.size)
    integrand = (k_grid**2 * chi * window)[:, None]
    phases = np.exp(2j * np.outer(k_grid, r_grid))
    return np.trapz(integrand * phases, x=k_grid, axis=0) / np.sqrt(2.0 * np.pi)


def _fourier_config(k_grid: np.ndarray) -> dict[str, object]:
    return {
        "formula": "chi(R) = 1/sqrt(2*pi) integral dk k^2 chi(k) w(k) exp(2 i k R)",
        "k_min": float(k_grid[0]),
        "k_max": float(k_grid[-1]),
        "k_weight": 2,
        "window": "Hann",
        "r_min": 0.0,
        "r_max": 10.0,
        "n_r": 1001,
        "normalization": "1/sqrt(2*pi)",
    }


def _plot_chi(
    path: Path,
    k_grid: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    axes[0].plot(k_grid, reference, label="reference")
    axes[0].plot(k_grid, prediction, label="prediction")
    axes[0].set_ylabel("chi(k)")
    axes[0].legend()
    axes[1].plot(k_grid, k_grid**2 * reference, label="reference")
    axes[1].plot(k_grid, k_grid**2 * prediction, label="prediction")
    axes[1].set_xlabel("k (1/Angstrom)")
    axes[1].set_ylabel("k^2 chi(k)")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_fourier(
    path: Path,
    r_grid: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 9))
    series = (
        ("Re[chi(R)]", prediction.real, reference.real),
        ("Im[chi(R)]", prediction.imag, reference.imag),
        ("|chi(R)|", np.abs(prediction), np.abs(reference)),
    )
    for axis, (label, predicted_values, reference_values) in zip(axes, series):
        axis.plot(r_grid, reference_values, label="reference")
        axis.plot(r_grid, predicted_values, label="prediction")
        axis.set_ylabel(label)
        axis.legend()
    axes[-1].set_xlabel("R (Angstrom)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _validate_reference(
    sample_path: Path,
    k_grid: np.ndarray,
) -> np.ndarray:
    label_path = sample_path.with_name("chi.dat")
    if not label_path.is_file():
        raise ValueError(f"Missing reference chi.dat for evaluation: {label_path}")
    reference_k, reference_chi = read_chi(label_path)
    reference_k = np.asarray(reference_k, dtype=float)
    reference_chi = np.asarray(reference_chi, dtype=float)
    # Check the physical grid without rejecting float32 checkpoint roundoff
    # against FEFF's decimal text grid.  Evaluation never resamples spectra.
    if reference_k.shape != k_grid.shape or not np.allclose(
        reference_k, k_grid, rtol=1e-6, atol=1e-8
    ):
        raise ValueError(
            f"Reference k grid does not match checkpoint for: {label_path}"
        )
    if reference_chi.shape != k_grid.shape or not np.isfinite(reference_chi).all():
        raise ValueError(f"Invalid reference chi values in: {label_path}")
    return reference_chi


def _prediction_path(output: Path, sample_id: str, is_batch: bool) -> Path:
    if is_batch:
        if output.suffix:
            raise ValueError("Batch output must be a directory")
        return output / sample_id / "predicted_chi.dat"
    if output.suffix:
        return output
    return output / "predicted_chi.dat"


def _write_evaluation_summary(
    path: Path,
    sample_metrics: list[dict[str, object]],
    overall: dict[str, float],
    loss_scales: tuple[float, float],
    fourier_config: dict[str, object],
    loss_config: dict[str, object],
    r_scale: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "loss_scales": {"s0": loss_scales[0], "s2": loss_scales[1]},
        "fourier_transform": fourier_config,
        "samples": sample_metrics,
        "overall": overall,
        "loss": loss_config,
    }
    if r_scale is not None:
        report["loss_scales"]["s_r"] = r_scale
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    input_paths = _find_inputs(args.input)
    model, metadata = load_spectrum_model(args.model, device=args.device)
    model.eval()
    k_grid = _model_k_grid(model)
    is_batch = len(input_paths) > 1
    loss_scales = _loss_scales(metadata) if args.evaluate else None
    loss_config = metadata.get("loss", {"kind": "spectrum"})
    weighted_r = loss_config["kind"] == "weighted_r"
    evaluation_r_weight = loss_config.get("r_weight")
    r_scale = (
        float(metadata["loss_scales"]["s_r"]) if args.evaluate and weighted_r else None
    )
    fourier_config = _fourier_config(k_grid) if args.evaluate else None
    if args.evaluate and weighted_r:
        fourier_config.update(
            r_min=loss_config["r_min"],
            r_max=loss_config["r_max"],
            n_r=round(
                (loss_config["r_max"] - loss_config["r_min"]) / loss_config["r_step"]
            )
            + 1,
        )
    r_grid = (
        np.linspace(
            float(fourier_config["r_min"]),
            float(fourier_config["r_max"]),
            int(fourier_config["n_r"]),
        )
        if fourier_config is not None
        else None
    )

    sample_metrics: list[dict[str, object]] = []
    predictions: list[np.ndarray] = []
    references: list[np.ndarray] = []
    for input_path in input_paths:
        sample_id = (
            input_path.parent.relative_to(args.input).as_posix()
            if args.input.is_dir() and input_path.parent != args.input else input_path.parent.name
        )
        structure = read_feff(input_path)
        prediction = np.asarray(
            model.predict(structure.atoms, structure.absorber_index), dtype=float
        )
        if prediction.shape != k_grid.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction shape or values for: {input_path}")

        prediction_path = _prediction_path(args.output, sample_id, is_batch)
        _write_prediction(prediction_path, k_grid, prediction)
        if not args.evaluate:
            continue

        reference = _validate_reference(input_path, k_grid)
        metrics = _metrics(prediction, reference, k_grid, loss_scales)
        predicted_fourier = fourier_transform(k_grid, prediction, r_grid=r_grid)
        reference_fourier = fourier_transform(k_grid, reference, r_grid=r_grid)
        fourier_residual = predicted_fourier - reference_fourier
        metrics.update(
            {
                "fourier_complex_rmse": float(
                    np.sqrt(np.mean(np.abs(fourier_residual) ** 2))
                ),
                "fourier_real_rmse": float(np.sqrt(np.mean(fourier_residual.real**2))),
                "fourier_imag_rmse": float(np.sqrt(np.mean(fourier_residual.imag**2))),
            }
        )
        if weighted_r:
            r_weights = 2.0 ** (-r_grid / loss_config["r_half_weight"])
            r_loss = float(
                np.sum(r_weights * np.abs(fourier_residual) ** 2)
                / (r_weights.sum() * r_scale**2)
            )
            metrics["spectrum_loss"] = metrics["normalized_loss"]
            metrics["r_loss"] = r_loss
            metrics["weighted_r_nrmse"] = float(np.sqrt(r_loss))
            metrics["normalized_loss"] = (
                evaluation_r_weight * r_loss
                + (1 - evaluation_r_weight) * metrics["spectrum_loss"]
            )
        _plot_chi(
            prediction_path.with_name("chi_comparison.png"),
            k_grid,
            prediction,
            reference,
        )
        _plot_fourier(
            prediction_path.with_name("fourier_comparison.png"),
            r_grid,
            predicted_fourier,
            reference_fourier,
        )
        sample_metrics.append({"sample_id": sample_id, **metrics})
        predictions.append(prediction)
        references.append(reference)

    if args.evaluate:
        overall = _metrics(
            np.concatenate(predictions),
            np.concatenate(references),
            np.tile(k_grid, len(predictions)),
            loss_scales,
        )
        if weighted_r:
            overall["spectrum_loss"] = overall["normalized_loss"]
            overall["r_loss"] = float(
                np.mean([row["r_loss"] for row in sample_metrics])
            )
            overall["weighted_r_nrmse"] = float(np.sqrt(overall["r_loss"]))
            overall["normalized_loss"] = (
                evaluation_r_weight * overall["r_loss"]
                + (1 - evaluation_r_weight) * overall["spectrum_loss"]
            )
        summary_root = (
            args.output if is_batch else _prediction_path(args.output, "", False).parent
        )
        _write_evaluation_summary(
            summary_root / "evaluation_metrics.json",
            sample_metrics,
            overall,
            loss_scales,
            fourier_config,
            loss_config,
            r_scale,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
