"""Retrain the selected v15 architecture from the MACE foundation model."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


def train_stage(name, config, mode, checkpoint=None):
    config_path = root / (name + ".yml")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [sys.executable, "-u", "-m", "pace_net.cli.run_train_spectrum",
               "--config", str(config_path), "--encoder-mode", mode, "--output", str(root / name)]
    if checkpoint is not None:
        command += ["--init-checkpoint", str(checkpoint)]
    print(datetime.now(timezone.utc).isoformat(), "START", name, flush=True)
    (root / "status.json").write_text(json.dumps({"stage": name, "state": "running"}))
    with (root / (name + ".log")).open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(datetime.now(timezone.utc).isoformat(), "COMPLETE", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run all stages on 16/4/4 samples for one epoch each")
    stages = ("frozen", "full", "geometry", "shared_kernel", "environment", "s1")
    parser.add_argument("--start-stage", choices=stages, default="frozen",
                        help="Continue from a stage using the preceding stage's best.pt")
    parser.add_argument("--init-checkpoint", help="Initial weights for the starting stage")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", MPLBACKEND="Agg",
                      PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    root = Path("tmp/v15_smoke" if args.smoke else "outputs/v15")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "status.json").exists():
        raise FileExistsError(f"A run already exists at {root}; inspect it before starting another")
    if args.smoke:
        from pace_net.cli.run_train_spectrum import read_splits
        splits = read_splits("pred_demo", {"kind": "directories"})
        selected = []
        for split, count in (("train", 16), ("validation", 4), ("test", 4)):
            selected.extend(splits[split][:count])
        (root / "data").mkdir()
        for sample_id in selected:
            sample = root / "data" / sample_id
            sample.mkdir(parents=True)
            for filename in ("feff.inp", "chi.dat"):
                shutil.copyfile(Path("pred_demo") / sample_id / filename, sample / filename)
    start = stages.index(args.start_stage)
    previous = root / stages[start - 1] / "best.pt" if start else None
    if args.init_checkpoint:
        previous = Path(args.init_checkpoint)
    if previous is not None and not previous.is_file():
        raise FileNotFoundError(previous)
    for stage in stages[start:]:
        config = yaml.safe_load(Path(f"configs/v15/{stage}.yml").read_text())
        if args.smoke:
            config.update(epochs=1, patience=1, graph_batch_size=1, accumulation_steps=1, feature_batch_size=8)
            config["data_root"] = str(root / "data")
        train_stage(stage, config, "full" if stage in ("full", "geometry") else "frozen", previous)
        previous = root / stage / "best.pt"
    print("START v15 cache preparation", flush=True)
    (root / "status.json").write_text(json.dumps({"stage": "v15_preparation", "state": "running"}))
    with (root / "preparation.log").open("w") as log:
        subprocess.run([sys.executable, "-u", "-m", "scripts.prepare_v15_retrain", str(root)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    config = yaml.safe_load((root / "v15_stage1.yml").read_text())
    if args.smoke:
        config.update(epochs=1, patience=1)
    train_stage("v15_stage1", config, "frozen", previous)
    config.update(head_lr=1e-5, shared_kernel_lr=1e-5, epochs=1 if args.smoke else 300)
    train_stage("v15_stage2", config, "frozen", root / "v15_stage1/best.pt")
    final_checkpoint = root / "v15_stage2/best.pt"

    print("START held-out test evaluation", flush=True)
    import numpy as np
    import torch
    from pace_net.cli.run_train_spectrum import relative_r_band_errors, spectrum_metrics
    from pace_net.data.spectrum import SpectrumDataset
    from pace_net.modules.spectrum import WeightedRSpectrumLoss, load_spectrum_model
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.dataloader import DataLoader

    torch.set_num_threads(4)
    model, metadata = load_spectrum_model(final_checkpoint, device="cuda")
    model.eval()
    if args.smoke:
        sample = metadata["splits"]["train"][0]
        check_data = SpectrumDataset(metadata["data_root"], AtomicNumberTable(model.backbone.atomic_numbers.cpu().tolist()),
                                     float(model.backbone.r_max), sample_ids=[sample],
                                     expected_protocol=model.protocol, expected_k_grid=model.k_grid.cpu().numpy())
        with torch.no_grad():
            direct = model(next(iter(DataLoader(check_data, batch_size=1))).to("cuda").to_dict()).cpu()
        with np.load(final_checkpoint.parent / "predictions.npz") as archive:
            cached = torch.from_numpy(archive["train_prediction"][:1])
        torch.testing.assert_close(direct, cached, rtol=2e-4, atol=3e-5)
        print("SMOKE cached/direct max difference", float((direct - cached).abs().max()), flush=True)
    test_ids = metadata["splits"]["test"]
    dataset = SpectrumDataset(metadata["data_root"], AtomicNumberTable(model.backbone.atomic_numbers.cpu().tolist()),
                              float(model.backbone.r_max), sample_ids=test_ids,
                              expected_protocol=model.protocol, expected_k_grid=model.k_grid.cpu().numpy())
    predictions, targets = [], []
    with torch.no_grad():
        for i, batch in enumerate(DataLoader(dataset, batch_size=1 if args.smoke else 16, shuffle=False)):
            predictions.append(model(batch.to("cuda").to_dict()).cpu())
            targets.append(batch.chi.cpu())
            if (i + 1) % 10 == 0:
                print("test_batches", i + 1, flush=True)
    prediction, target = torch.cat(predictions), torch.cat(targets)
    grid = model.k_grid.cpu()
    loss = WeightedRSpectrumLoss(grid, **{key: metadata["loss_scales"][key] for key in ("s0", "s2", "s_r")}, r_weight=0.9)
    report = spectrum_metrics(prediction, target, grid, loss)
    report["r_band_relative_errors"] = relative_r_band_errors(prediction, target, loss)
    report["E_far"] = (report["r_band_relative_errors"]["5-7"] + report["r_band_relative_errors"]["7-9"]) / 2
    (root / "test_metrics.json").write_text(json.dumps(report, indent=2))
    np.savez(root / "test_predictions.npz", k_grid=grid.numpy(), sample_ids=np.array(test_ids),
             prediction=prediction.numpy(), reference=target.numpy())
    (root / "status.json").write_text(json.dumps({"stage": "complete", "state": "complete", "checkpoint": str(final_checkpoint)}))
    print("COMPLETE", final_checkpoint, "test E_far", report["E_far"], flush=True)
