"""Validate full-graph equivalence or stream a large-system MACE benchmark."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from pace_net.modules.chunked_encoder import full_node_features, iter_chunked_features
from pace_net.modules.spectrum import load_spectrum_model


def main():
    overall_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/v15/v15_stage2/best.pt")
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("validate", "benchmark"), required=True)
    parser.add_argument("--core-size", type=float, default=16.0)
    parser.add_argument("--halo", type=float, default=12.0)
    parser.add_argument("--repeat", type=int, nargs=3, default=(1, 1, 1))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--check-repeat",
        action="store_true",
        help="Compare every repeated atom to the original periodic full graph",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    model, _ = load_spectrum_model(args.model, device=args.device)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    original = read(args.input, index=0)
    atoms = original.repeat(args.repeat)
    input_seconds = time.perf_counter() - start
    report = {
        "mode": args.mode,
        "input": str(args.input),
        "repeat": list(args.repeat),
        "model": str(args.model),
        "atoms": len(atoms),
        "pbc": atoms.pbc.tolist(),
        "cell": atoms.cell.tolist(),
        "core_size_A": args.core_size,
        "halo_A": args.halo,
        "dtype": str(next(model.parameters()).dtype),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "model_load_seconds": load_seconds,
        "input_seconds": input_seconds,
        "scalar_indices": model.scalar_indices.cpu().tolist(),
    }
    if args.mode == "validate":
        cases = [("original", atoms)]
        skewed = atoms.copy()
        skewed.set_cell(
            np.asarray(atoms.cell)
            @ np.array([[1, 0.13, 0.04], [0, 1, 0.09], [0, 0, 1]]),
            scale_atoms=True,
        )
        cases.append(("triclinic", skewed))
        finite = atoms.copy()
        finite.pbc = False
        cases.append(("finite", finite))
        comparisons = []
        for name, case in cases:
            reference = full_node_features(model, case)
            result = np.empty_like(reference)
            visits = np.zeros(len(case), dtype=np.int32)
            blocks = []
            for indices, features, stats in iter_chunked_features(
                model, case, args.core_size, args.halo
            ):
                result[indices] = features
                visits[indices] += 1
                blocks.append(stats)
            np.testing.assert_array_equal(visits, np.ones(len(case), dtype=np.int32))
            np.testing.assert_allclose(result, reference, rtol=1e-4, atol=5e-5)
            difference = result.astype(np.float64) - reference
            row = {
                "case": name,
                "atoms": len(case),
                "features": reference.shape[1],
                "blocks": len(blocks),
                "max_abs_error": float(np.abs(difference).max()),
                "relative_l2": float(
                    np.linalg.norm(difference) / np.linalg.norm(reference)
                ),
                "rtol": 1e-4,
                "atol": 5e-5,
                "each_atom_written_once": True,
            }
            comparisons.append(row)
            print(json.dumps(row), flush=True)
        report["comparisons"] = comparisons
    else:
        if args.check_repeat and not np.all(original.pbc):
            raise ValueError("--check-repeat requires a fully periodic input")
        reference_start = time.perf_counter()
        reference = full_node_features(model, original) if args.check_repeat else None
        report["reference_seconds"] = time.perf_counter() - reference_start
        warmup_start = time.perf_counter()
        warm = atoms[:256].copy()
        warm.pbc = False
        for _ in range(4):
            full_node_features(model, warm)
        report["warmup_seconds"] = time.perf_counter() - warmup_start
        if args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        blocks = []
        encoded = 0
        visits = np.zeros(len(atoms), dtype=np.uint8)
        max_error = 0.0
        error_squared = 0.0
        reference_squared = 0.0
        comparison_seconds = 0.0
        with (args.output / "blocks.jsonl").open("w") as stream:
            for indices, features, stats in iter_chunked_features(
                model, atoms, args.core_size, args.halo
            ):
                if stats["block"] == 0:
                    result = np.lib.format.open_memmap(
                        args.output / "features.npy",
                        mode="w+",
                        dtype=features.dtype,
                        shape=(len(atoms), features.shape[1]),
                    )
                result[indices] = features
                visits[indices] += 1
                if reference is not None:
                    comparison_start = time.perf_counter()
                    expected = reference[indices % len(original)]
                    np.testing.assert_allclose(features, expected, rtol=1e-4, atol=5e-5)
                    difference = features.astype(np.float64) - expected
                    max_error = max(max_error, float(np.abs(difference).max()))
                    error_squared += float(np.sum(difference**2))
                    reference_squared += float(np.sum(expected.astype(np.float64) ** 2))
                    comparison_seconds += time.perf_counter() - comparison_start
                encoded += len(indices)
                blocks.append(stats)
                stream.write(json.dumps(stats) + "\n")
                stream.flush()
                if stats["block"] % 25 == 0 or stats["block"] + 1 == stats["blocks"]:
                    print(
                        json.dumps(
                            {
                                **stats,
                                "encoded": encoded,
                                "elapsed_seconds": time.perf_counter() - started,
                            }
                        ),
                        flush=True,
                    )
        result.flush()
        elapsed = time.perf_counter() - started
        report.update(
            {
                "encoded_atoms": encoded,
                "features": result.shape[1],
                "blocks": len(blocks),
                "elapsed_seconds": elapsed,
                "atoms_per_second": encoded / elapsed,
                "setup_seconds": sum(x["setup_seconds"] for x in blocks),
                "graph_seconds": sum(x["graph_seconds"] for x in blocks),
                "encode_seconds": sum(x["encode_seconds"] for x in blocks),
                "max_graph_atoms": max(x["graph_atoms"] for x in blocks),
                "max_edges": max(x["edges"] for x in blocks),
                "peak_allocated_GiB": (
                    torch.cuda.max_memory_allocated() / 2**30
                    if args.device == "cuda"
                    else None
                ),
                "peak_reserved_GiB": (
                    torch.cuda.max_memory_reserved() / 2**30
                    if args.device == "cuda"
                    else None
                ),
                "features_bytes": (args.output / "features.npy").stat().st_size,
            }
        )
        if sys.platform != "win32":
            import resource

            report["process_peak_RSS_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        assert encoded == len(atoms)
        np.testing.assert_array_equal(visits, np.ones(len(atoms), dtype=np.uint8))
        report["each_atom_written_once"] = True
        report["comparison_seconds"] = comparison_seconds
        if reference is not None:
            report["repeat_reference_comparison"] = {
                "max_abs_error": max_error,
                "relative_l2": float(np.sqrt(error_squared / reference_squared)),
                "rtol": 1e-4,
                "atol": 5e-5,
            }
    report["total_seconds"] = time.perf_counter() - overall_start
    report["state"] = "complete"
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "scalar_indices"}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
