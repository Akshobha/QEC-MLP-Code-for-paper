
#!/usr/bin/env python3
"""
Classical MWPM evaluation of the Sycamore surface-code dataset.

Evaluation protocol:
- First 80% of shots in each run: excluded.
- Last 20% of shots in each run: held-out evaluation.
- Chronological ordering is preserved.
- No random sampling or shuffling.

Uses:
- Round-specific dems/simple.dem
- Existing detection_events.b8
- Existing actual-observable b8 files
- Exactly 10 workers
- Batch decoding
- Console-only output

Diagnostics:
- Prints up to 10 MWPM-predicted vs actual observable comparisons
  distributed across runs in each distance-round group.
"""

from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import re
import math
import multiprocessing as mp

from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import stim
import pymatching


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = Path(
    r"B:\AKS-Files\RISE-Global-fellowship\rise-project\Project-data"
    r"\google_sycamore_surface_code_d3_d5\sycamore_surface_code_d3_d5"
)

TRAIN_FRACTION = 0.80
TEST_FRACTION = 0.20

WORKERS = 10
DECODE_BATCH_SIZE = 4096

FIT_MIN_ROUNDS = 3

MAX_EXAMPLES_PER_GROUP = 10

DISTANCE_FOLDER_RE = re.compile(
    r"^d(?P<distance>\d+)_at_q\d+_\d+$",
    re.IGNORECASE,
)

ROUND_FOLDER_RE = re.compile(
    r"^r(?P<rounds>\d+)$",
    re.IGNORECASE,
)

DETECTION_FILENAME = "detection_events.b8"

OBSERVABLE_FILENAMES = (
    "obs_flips_actual.b8",
    "observable_flips_actual.b8",
    "actual_observables.b8",
    "observable_flips.b8",
    "observables_actual.b8",
)


# ============================================================
# FILE DISCOVERY
# ============================================================

def find_actual_observable_file(round_dir: Path) -> Path:

    for name in OBSERVABLE_FILENAMES:
        candidate = round_dir / name

        if candidate.is_file():
            return candidate

    candidates = set()

    for path in round_dir.glob("*.b8"):
        name = path.name.lower()

        if path.name == DETECTION_FILENAME:
            continue

        if "actual" in name and (
            "obs" in name or "observable" in name
        ):
            candidates.add(path)

    if len(candidates) == 1:
        return next(iter(candidates))

    if not candidates:
        raise FileNotFoundError(
            f"No actual-observable .b8 file found in {round_dir}"
        )

    raise RuntimeError(
        f"Ambiguous actual-observable files in {round_dir}: "
        f"{[p.name for p in sorted(candidates)]}"
    )


def discover_runs(root: Path):

    if not root.is_dir():
        raise NotADirectoryError(
            f"Dataset root does not exist: {root}"
        )

    runs = []

    for detection_file in root.rglob(DETECTION_FILENAME):

        round_dir = detection_file.parent

        round_match = ROUND_FOLDER_RE.match(round_dir.name)

        if not round_match:
            continue

        logical_dir = round_dir.parent

        if logical_dir.name.upper() not in ("X", "Y"):
            continue

        distance_dir = logical_dir.parent

        distance_match = DISTANCE_FOLDER_RE.match(
            distance_dir.name
        )

        if not distance_match:
            continue

        dem_file = round_dir / "dems" / "simple.dem"

        if not dem_file.is_file():
            raise FileNotFoundError(
                f"Missing supplied DEM: {dem_file}"
            )

        observable_file = find_actual_observable_file(
            round_dir
        )

        runs.append({
            "distance": int(distance_match.group("distance")),
            "rounds": int(round_match.group("rounds")),
            "logical_qubit": logical_dir.name.upper(),
            "round_dir": str(round_dir),
            "dem_file": str(dem_file),
            "detection_file": str(detection_file),
            "observable_file": str(observable_file),
        })

    runs.sort(
        key=lambda x: (
            x["distance"],
            x["rounds"],
            x["round_dir"],
        )
    )

    if not runs:
        raise RuntimeError("No valid runs found.")

    return runs


# ============================================================
# B8 METADATA
# ============================================================

def b8_row_count(path: str, number_of_bits: int) -> int:

    bytes_per_shot = (number_of_bits + 7) // 8

    if bytes_per_shot <= 0:
        raise ValueError(
            f"Invalid zero-width b8 data: {path}"
        )

    size = os.path.getsize(path)

    if size % bytes_per_shot != 0:
        raise ValueError(
            f"Invalid b8 file size: {path}"
        )

    return size // bytes_per_shot


def validate_run_metadata(run):

    dem = stim.DetectorErrorModel.from_file(
        run["dem_file"]
    )

    num_detectors = dem.num_detectors
    num_observables = dem.num_observables

    if num_detectors <= 0 or num_observables <= 0:
        raise ValueError(
            f"Invalid DEM dimensions: {run['dem_file']}"
        )

    detection_shots = b8_row_count(
        run["detection_file"],
        num_detectors,
    )

    observable_shots = b8_row_count(
        run["observable_file"],
        num_observables,
    )

    if detection_shots != observable_shots:
        raise ValueError(
            f"Shot-count mismatch in {run['round_dir']}: "
            f"detection={detection_shots}, "
            f"observables={observable_shots}"
        )

    if detection_shots <= 0:
        raise ValueError(
            f"No shots found in {run['round_dir']}"
        )

    run["num_detectors"] = num_detectors
    run["num_observables"] = num_observables
    run["num_shots"] = detection_shots

    return run


# ============================================================
# CHRONOLOGICAL 80/20 SPLIT
# ============================================================

def allocate_chronological_test_set(
    group_runs,
    distance,
    rounds,
):

    allocations = {}

    total_shots = 0
    training_shots = 0
    selected_total = 0

    for run in group_runs:

        num_shots = run["num_shots"]

        # First 80% remains outside the evaluation.
        split_index = math.floor(
            TRAIN_FRACTION * num_shots
        )

        # Last 20% is the chronological test partition.
        local_indices = np.arange(
            split_index,
            num_shots,
            dtype=np.int64,
        )

        allocations[run["round_dir"]] = local_indices

        total_shots += num_shots
        training_shots += split_index
        selected_total += len(local_indices)

    if selected_total <= 0:
        raise ValueError(
            f"No test shots available for d={distance}, r={rounds}"
        )

    if training_shots + selected_total != total_shots:
        raise RuntimeError(
            f"80/20 split accounting error for d={distance}, "
            f"r={rounds}"
        )

    return (
        allocations,
        total_shots,
        training_shots,
        selected_total,
    )


# ============================================================
# MWPM DECODING
# ============================================================

def decode_one_run(run, selected_indices):

    dem = stim.DetectorErrorModel.from_file(
        run["dem_file"]
    )

    matching = pymatching.Matching.from_detector_error_model(
        dem
    )

    num_detectors = run["num_detectors"]
    num_observables = run["num_observables"]

    detector_bytes = (num_detectors + 7) // 8
    observable_bytes = (num_observables + 7) // 8

    detection = np.memmap(
        run["detection_file"],
        dtype=np.uint8,
        mode="r",
        shape=(run["num_shots"], detector_bytes),
    )

    actual = np.memmap(
        run["observable_file"],
        dtype=np.uint8,
        mode="r",
        shape=(run["num_shots"], observable_bytes),
    )

    failures = 0
    decoded_shots = 0

    observable_examples = []

    try:

        for start in range(
            0,
            len(selected_indices),
            DECODE_BATCH_SIZE,
        ):

            batch_indices = selected_indices[
                start:start + DECODE_BATCH_SIZE
            ]

            detector_packed = np.asarray(
                detection[batch_indices]
            )

            actual_packed = np.asarray(
                actual[batch_indices]
            )

            detector_bits = np.unpackbits(
                detector_packed,
                axis=1,
                bitorder="little",
            )[:, :num_detectors]

            actual_bits = np.unpackbits(
                actual_packed,
                axis=1,
                bitorder="little",
            )[:, :num_observables]

            detector_bits = np.ascontiguousarray(
                detector_bits,
                dtype=np.uint8,
            )

            actual_bits = np.ascontiguousarray(
                actual_bits,
                dtype=np.uint8,
            )

            predicted = matching.decode_batch(
                detector_bits,
                bit_packed_shots=False,
            )

            predicted = np.asarray(
                predicted,
                dtype=np.uint8,
            )

            if predicted.ndim == 1:
                predicted = predicted.reshape(-1, 1)

            if predicted.shape != actual_bits.shape:
                raise ValueError(
                    f"Prediction/observable shape mismatch "
                    f"in {run['round_dir']}: "
                    f"predicted={predicted.shape}, "
                    f"actual={actual_bits.shape}"
                )

            # Keep up to 10 examples per run.
            remaining = (
                MAX_EXAMPLES_PER_GROUP
                - len(observable_examples)
            )

            if remaining > 0:

                for j in range(
                    min(remaining, len(predicted))
                ):

                    observable_examples.append({
                        "run": run["round_dir"],
                        "shot": int(batch_indices[j]),
                        "predicted": predicted[j].tolist(),
                        "actual": actual_bits[j].tolist(),
                        "match": bool(
                            np.array_equal(
                                predicted[j],
                                actual_bits[j],
                            )
                        ),
                    })

            batch_failures = np.any(
                predicted != actual_bits,
                axis=1,
            )

            failures += int(
                np.count_nonzero(batch_failures)
            )

            decoded_shots += len(batch_indices)

    finally:
        del detection
        del actual

    return (
        failures,
        decoded_shots,
        observable_examples,
    )


# ============================================================
# DISTANCE-WISE LER FIT
# ============================================================

def fit_distance_epsilon(
    round_results,
    distance,
):

    usable = []

    for rounds, result in sorted(
        round_results.items()
    ):

        ler = result["ler"]
        fidelity = 1.0 - 2.0 * ler

        if rounds < FIT_MIN_ROUNDS:
            continue

        if fidelity <= 0:
            continue

        usable.append((rounds, fidelity))

    if len(usable) < 2:
        print(
            f"d={distance}: insufficient positive-fidelity "
            f"points for a fit."
        )
        return None

    x = np.asarray(
        [item[0] for item in usable],
        dtype=np.float64,
    )

    y = np.log(
        np.asarray(
            [item[1] for item in usable],
            dtype=np.float64,
        )
    )

    slope, intercept = np.polyfit(x, y, 1)

    f0 = float(np.exp(intercept))

    epsilon = float(
        (1.0 - np.exp(slope)) / 2.0
    )

    return {
        "f0": f0,
        "slope": float(slope),
        "epsilon": epsilon,
        "fit_points": len(usable),
    }


# ============================================================
# DIAGNOSTIC EXAMPLE SELECTION
# ============================================================

def select_distributed_examples(examples, maximum):

    if not examples:
        return []

    examples.sort(
        key=lambda x: (
            x["run"],
            x["shot"],
        )
    )

    if len(examples) <= maximum:
        return examples

    # Select examples spread across the sorted run list,
    # instead of printing only examples from the first run.
    positions = np.linspace(
        0,
        len(examples) - 1,
        num=maximum,
        dtype=np.int64,
    )

    return [
        examples[int(position)]
        for position in positions
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("CLASSICAL MWPM: CHRONOLOGICAL 80/20 EVALUATION")
    print("=" * 76)

    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Workers: {WORKERS}")
    print("Training partition: first 80% of each run")
    print("Evaluation partition: last 20% of each run")
    print("Sampling: chronological, no random selection")
    print(
        f"Decode batch size per worker: {DECODE_BATCH_SIZE}"
    )
    print("DEM: each run's dems/simple.dem")
    print("Noise injection: NONE")
    print("Output files: NONE")
    print()

    runs = discover_runs(DATASET_ROOT)

    for run in runs:
        validate_run_metadata(run)

    groups = defaultdict(list)

    for run in runs:
        groups[
            (run["distance"], run["rounds"])
        ].append(run)

    print(f"Discovered runs: {len(runs)}")
    print()

    all_results = defaultdict(dict)

    context = mp.get_context("spawn")

    for (distance, rounds), group_runs in sorted(
        groups.items()
    ):

        print("-" * 76)
        print(
            f"DISTANCE d={distance}, ROUND r{rounds:02d}"
        )
        print("-" * 76)

        (
            allocations,
            total_shots,
            training_shots,
            selected_total,
        ) = allocate_chronological_test_set(
            group_runs,
            distance,
            rounds,
        )

        print(f"Runs: {len(group_runs)}")
        print(f"Total shots: {total_shots:,}")
        print(f"First 80% excluded: {training_shots:,}")
        print(f"Last 20% evaluated: {selected_total:,}")
        print(
            f"Actual evaluation fraction: "
            f"{selected_total / total_shots:.6%}"
        )

        total_failures = 0
        total_decoded = 0

        observable_examples = []

        tasks = [
            (run, allocations[run["round_dir"]])
            for run in group_runs
            if len(allocations[run["round_dir"]]) > 0
        ]

        with ProcessPoolExecutor(
            max_workers=WORKERS,
            mp_context=context,
        ) as executor:

            futures = {
                executor.submit(
                    decode_one_run,
                    run,
                    indices,
                ): run
                for run, indices in tasks
            }

            for future in as_completed(futures):

                failures, decoded, examples = (
                    future.result()
                )

                total_failures += failures
                total_decoded += decoded

                observable_examples.extend(examples)

        if total_decoded != selected_total:
            raise RuntimeError(
                f"Decoded-shot count mismatch for "
                f"d={distance}, r={rounds}: "
                f"expected={selected_total}, "
                f"decoded={total_decoded}"
            )

        # ----------------------------------------------------
        # OBSERVABLE DIAGNOSTICS
        # ----------------------------------------------------

        print()
        print(
            "MWPM PREDICTIONS VS ACTUAL OBSERVABLES"
        )
        print("-" * 76)

        selected_examples = select_distributed_examples(
            observable_examples,
            MAX_EXAMPLES_PER_GROUP,
        )

        for example in selected_examples:

            print(f"Run:       {example['run']}")
            print(f"Shot:      {example['shot']}")
            print(
                f"Predicted: {example['predicted']}"
            )
            print(f"Actual:    {example['actual']}")
            print(f"Match:     {example['match']}")
            print()

        # ----------------------------------------------------
        # LER
        # ----------------------------------------------------

        ler = total_failures / total_decoded

        all_results[distance][rounds] = {
            "failures": total_failures,
            "shots": total_decoded,
            "ler": ler,
        }

        print(f"Logical failures: {total_failures:,}")
        print(f"Decoded shots: {total_decoded:,}")
        print(f"LER: {ler:.12f}")
        print()

    # --------------------------------------------------------
    # ROUND-WISE SUMMARY
    # --------------------------------------------------------

    print("=" * 76)
    print("ROUND-WISE LER SUMMARY")
    print("=" * 76)

    for distance in sorted(all_results):

        print(f"\nDistance d={distance}")

        print(
            f"{'Round':>10} "
            f"{'Failures':>16} "
            f"{'Shots':>16} "
            f"{'LER':>18}"
        )

        for rounds, result in sorted(
            all_results[distance].items()
        ):

            print(
                f"{rounds:>10d} "
                f"{result['failures']:>16,d} "
                f"{result['shots']:>16,d} "
                f"{result['ler']:>18.12f}"
            )

    # --------------------------------------------------------
    # DISTANCE-WISE FIT
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("DISTANCE-WISE LOGICAL ERROR PER ROUND FIT")
    print("=" * 76)

    for distance in sorted(all_results):

        fit = fit_distance_epsilon(
            all_results[distance],
            distance,
        )

        if fit is None:
            continue

        print(f"\nd={distance}")
        print(f"F0:       {fit['f0']:.12f}")
        print(f"Slope:    {fit['slope']:.12f}")
        print(f"Epsilon:  {fit['epsilon']:.12f}")
        print(f"Fit points: {fit['fit_points']}")

    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("No output files were created.")
    print("=" * 76)


if __name__ == "__main__":
    main()
