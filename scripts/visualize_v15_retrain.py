"""Plot completed v15 training and held-out predictions without rerunning inference."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from pace_net.cli.plot_spectrum_percentiles import plot_percentiles
from pace_net.modules.spectrum import WeightedRSpectrumLoss


root = Path(sys.argv[1])
status = json.loads((root / "status.json").read_text())
if status["state"] != "complete":
    raise RuntimeError("Training and test evaluation must complete before plotting")
final = Path(status["checkpoint"]).parent
output = root / "visualizations"
output.mkdir(exist_ok=True)
report = json.loads((final / "metrics.json").read_text())
with np.load(final / "predictions.npz") as archive:
    predictions = dict(archive)
with np.load(root / "test_predictions.npz") as archive:
    np.testing.assert_array_equal(predictions["k_grid"], archive["k_grid"])
    predictions.update(test_sample_ids=archive["sample_ids"], test_reference=archive["reference"],
                       test_prediction=archive["prediction"])
torch.set_num_threads(4)
loss = WeightedRSpectrumLoss(torch.from_numpy(predictions["k_grid"]),
                            **{key: report["loss_scales"][key] for key in ("s0", "s2", "s_r")},
                            **{key: report["loss"][key] for key in ("r_min", "r_max", "r_step", "r_half_weight", "r_weight")})
test_losses = loss.per_spectrum_r_loss(torch.from_numpy(predictions["test_prediction"]),
                                      torch.from_numpy(predictions["test_reference"])).numpy()
test_metrics = json.loads((root / "test_metrics.json").read_text())
report["splits"]["test"] = {
    "model": test_metrics,
    "samples": [{"sample_id": str(sample), "model": {"r_loss": float(value)}}
                for sample, value in zip(predictions["test_sample_ids"], test_losses)],
}
report["test_deferred"] = False
report["visualization_checkpoint"] = status["checkpoint"]
(output / "metrics.json").write_text(json.dumps(report, indent=2))
np.savez_compressed(output / "predictions.npz", **predictions)
selection = plot_percentiles(output, output)

colors = {"train": "#2369A3", "validation": "#6D5BA6", "test": "#D97728"}
summary = {}
figure = Figure(figsize=(13, 8), layout="constrained")
axes = figure.subplots(2, 2)
bands = ("0-3", "3-5", "5-7", "7-9")
for i, split in enumerate(("train", "validation", "test")):
    metrics = report["splits"][split]["model"]
    values = metrics["r_band_relative_errors"]
    summary[split] = {"count": len(predictions[f"{split}_sample_ids"]),
                      "E_far": (values["5-7"] + values["7-9"]) / 2,
                      "rmse_k2_chi": metrics["rmse_k2_chi"], "r_band_relative_errors": values}
    axes[0, 0].bar(np.arange(4) + (i - 1) * .25, [values[b] for b in bands], .25,
                   color=colors[split], label=f"{split} (n={summary[split]['count']})")
    axes[0, 1].bar(split, summary[split]["E_far"], color=colors[split])
    axes[1, 0].bar(split, metrics["rmse_k2_chi"], color=colors[split])
    errors = np.sqrt(sorted(row["model"]["r_loss"] for row in report["splits"][split]["samples"]))
    axes[1, 1].plot(errors, np.arange(1, len(errors) + 1) / len(errors), color=colors[split], label=split)
axes[0, 0].set(xticks=np.arange(4), xticklabels=[b + " Å" for b in bands], ylabel="Relative complex-FT error", title="Error by R band")
axes[0, 0].legend(fontsize=8)
axes[0, 1].set(ylabel="Mean relative error, 5–9 Å", title="Long-range error (E_far)")
axes[1, 0].set(ylabel="RMSE", title="k²χ prediction error")
axes[1, 1].set(xlabel="Per-sample R NRMSE", ylabel="Cumulative fraction", title="Error distribution", ylim=(0, 1))
axes[1, 1].legend()
for axis in axes.flat:
    axis.grid(axis="y", alpha=.18)
figure.suptitle("Retrained v15 — validation-selected checkpoint", fontsize=16)
for extension in ("png", "pdf"):
    figure.savefig(output / ("summary." + extension), dpi=180)

figure = Figure(figsize=(8, 4), layout="constrained")
axis = figure.subplots()
history = json.loads((final / "history.json").read_text())
for split in ("train", "validation"):
    axis.plot([h["epoch"] for h in history], [h[f"{split}_long_range"] for h in history],
              color=colors[split], label=split)
axis.axvline(report["best_epoch"], color="#777777", linestyle="--", linewidth=1, label="selected epoch")
axis.set(title=final.name.replace("_", " "), xlabel="Epoch", ylabel="E_far")
axis.grid(alpha=.18)
axis.legend()
figure.suptitle("Complete v15 training history", fontsize=16)
for extension in ("png", "pdf"):
    figure.savefig(output / ("training_curves." + extension), dpi=180)
(output / "summary.json").write_text(json.dumps(summary, indent=2))
(output / "README.md").write_text(
    "# v15 retraining visualizations\n\n"
    "All plots use the completed run and the checkpoint selected by validation. "
    "The test set was evaluated after training.\n\n"
    "The train, validation and test spectrum sheets show P25, P50, P75 and P90 representatives "
    "ranked independently within each split by per-sample weighted R-domain error. "
    "Each row shows χ(k), k²χ(k), Fourier magnitude and complex Fourier residual. "
    "These are error percentiles, not confidence intervals. Exact sample IDs and errors "
    "are in percentile_samples.json.\n\n"
    "summary.png compares R-band errors, E_far, k²χ RMSE and error distributions. "
    "training_curves.png shows the final complete v15 training stage. PDF versions are included.\n",
    encoding="utf-8",
)
(root / "visualization_status.json").write_text(json.dumps({"state": "complete", "output": str(output), "selection": selection}, indent=2))
print(json.dumps({"output": str(output), "summary": summary}), flush=True)
