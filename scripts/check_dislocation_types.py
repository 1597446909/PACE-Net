"""Identify dislocation Burgers vectors and screw/edge character with OVITO DXA."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from ovito.io import import_file, export_file
from ovito.modifiers import DislocationAnalysisModifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    pipeline = import_file(str(args.input))
    pipeline.modifiers.append(
        DislocationAnalysisModifier(
            input_crystal_structure=DislocationAnalysisModifier.Lattice.BCC
        )
    )
    data = pipeline.compute()
    rows = []
    for segment in data.dislocations.lines:
        steps = np.diff(segment.points, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        b = segment.spatial_burgers_vector
        cos = np.abs(steps @ b) / (lengths * np.linalg.norm(b))
        angle = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        rows.append(
            {
                "id": segment.id,
                "length_A": segment.length,
                "burgers_crystal": segment.true_burgers_vector.tolist(),
                "burgers_cartesian_A": b.tolist(),
                "length_weighted_character_angle_degrees": float(
                    np.average(angle, weights=lengths)
                ),
                "infinite_line": segment.is_infinite_line,
            }
        )
    total = sum(row["length_A"] for row in rows)
    report = {
        "atoms": data.particles.count,
        "segments": rows,
        "density_m-2": total / data.cell.volume * 1e20,
        "bcc_atoms": int(data.attributes["DislocationAnalysis.counts.BCC"]),
        "seconds": time.perf_counter() - start,
    }
    export_file(data, str(args.output / "dislocations.ca"), "ca")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
