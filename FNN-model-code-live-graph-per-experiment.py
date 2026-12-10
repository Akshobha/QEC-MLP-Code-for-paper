
#!/usr/bin/env python3
"""
RISE QEC — Logical Observable FFNN

Architecture:
    1024 input features
    128 hidden neurons
    32 hidden neurons
    1 sigmoid output

Input:
    detection_events.b8
    Actual detector count determined from circuit_ideal.stim.
    Syndrome bits are preserved and zero-padded to 1024.

Target:
    actual_observables from Parquet.

Training:
    Adam, learning rate 1e-3
    Binary cross-entropy
    Batch size 5
    10 epochs per Parquet file
    First 80% chronological rows: training
    Final 20% chronological rows: testing
    No shuffling
    One persistent model and optimizer across all experiments.

Evaluation:
    Pooled round-based logical failure probabilities.
    Slope-derived LER separately for d=3 and d=5.
    R-squared for each regression.

Inference timing:
    Individual test-shot inference, batch size 1.
    Input preparation and device transfer excluded.
    Only forward pass and binary threshold timed.
    Equal-weight arithmetic mean of experiment-level latencies.

Outputs:
    Console output.
    Loss graphs saved in a separate folder.
"""

from __future__ import annotations

import ast
import math
import re
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import stim
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_ROOT = Path(
    r"B:\AKS-Files\RISE-Global-fellowship\rise-project"
    r"\Project-data\google_sycamore_surface_code_d3_d5"
    r"\sycamore_surface_code_d3_d5"
)

# Separate folder outside the dataset directory.
PLOT_DIR = Path(
    r"B:\AKS-Files\RISE-Global-fellowship\rise-project"
    r"\FNN_training_plots"
)

SAMPLE_NUMBERS = range(26)

PARQUET_NAME = "uf_xyz_recovery_composed.parquet"
DETECTION_NAME = "detection_events.b8"
CIRCUIT_NAME = "circuit_ideal.stim"

MAX_FEATURES = 1024

INPUT_SIZE = 1024
HIDDEN_SIZE_1 = 720
HIDDEN_SIZE_2 = 256
HIDDEN_SIZE_3= 128
OUTPUT_SIZE = 1

LEARNING_RATE = 4e-4
BATCH_SIZE = 256
EPOCHS_PER_FILE = 15
TRAIN_FRACTION = 0.80

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. MODEL
# ============================================================

class LogicalObservableFFNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE_1),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2),
            nn.ReLU(),

            nn.Linear(HIDDEN_SIZE_2, HIDDEN_SIZE_3),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(HIDDEN_SIZE_3, OUTPUT_SIZE),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. SAMPLE AND PARQUET DISCOVERY
# ============================================================

def discover_samples():

    samples = []

    for number in SAMPLE_NUMBERS:

        sample_dir = DATASET_ROOT / f"sample_{number:02d}"

        if sample_dir.is_dir():
            samples.append(sample_dir)

    return samples


def discover_parquet_files(sample_dir):

    return sorted(
        (
            path for path in sample_dir.rglob(PARQUET_NAME)
            if path.is_file()
        ),
        key=lambda p: str(p.relative_to(sample_dir)).lower()
    )


# ============================================================
# 4. COMPANION FILE DISCOVERY
# ============================================================

def find_companion_file(
    instance_dir: Path,
    sample_dir: Path,
    filename: str
):

    current = instance_dir.resolve()
    sample_dir = sample_dir.resolve()

    while True:

        candidate = current / filename

        if candidate.is_file():
            return candidate

        if current == sample_dir:
            break

        if sample_dir not in current.parents:
            break

        current = current.parent

    raise FileNotFoundError(
        f"Cannot find {filename} for {instance_dir}"
    )


# ============================================================
# 5. EXPERIMENT METADATA
# ============================================================

def get_distance_and_round(parquet_file):

    distance = None
    rounds = None

    for part in parquet_file.parts:

        match_d = re.fullmatch(
            r"d([35])_at_.+",
            part,
            re.IGNORECASE
        )

        match_r = re.fullmatch(
            r"r(\d+)",
            part,
            re.IGNORECASE
        )

        if match_d:
            distance = int(match_d.group(1))

        if match_r:
            rounds = int(match_r.group(1))

    if distance not in (3, 5):
        raise ValueError(
            f"Cannot determine distance from {parquet_file}"
        )

    if rounds is None:
        raise ValueError(
            f"Cannot determine round count from {parquet_file}"
        )

    return distance, rounds


# ============================================================
# 6. INPUT-DIMENSION PREFLIGHT
# ============================================================

def validate_input_dimensions(files_by_sample):

    print("\nChecking syndrome dimensions before training...")

    detector_counts = {}
    checked = 0
    maximum_detected = 0

    for sample_dir, parquet_files in files_by_sample.items():

        for parquet_file in parquet_files:

            circuit_file = find_companion_file(
                parquet_file.parent,
                sample_dir,
                CIRCUIT_NAME
            )

            circuit = stim.Circuit.from_file(
                str(circuit_file)
            )

            detector_count = int(circuit.num_detectors)

            if detector_count <= 0:
                raise ValueError(
                    f"Invalid detector count: {parquet_file}"
                )

            if detector_count > MAX_FEATURES:
                raise ValueError(
                    "\nINPUT DIMENSION EXCEEDS PADDING LIMIT\n"
                    f"Experiment: {parquet_file}\n"
                    f"Detector count: {detector_count}\n"
                    f"Maximum supported: {MAX_FEATURES}"
                )

            detector_counts[str(parquet_file.resolve())] = (
                detector_count
            )

            maximum_detected = max(
                maximum_detected,
                detector_count
            )

            checked += 1

        print(
            f"Validated {sample_dir.name}: "
            f"{len(parquet_files)} experiments"
        )

    print(
        f"\nInput dimension validation passed: "
        f"{checked:,} experiments."
    )

    print(
        f"Largest detector count: {maximum_detected}"
    )

    print(
        f"Zero-padding target: {MAX_FEATURES}"
    )

    return detector_counts


# ============================================================
# 7. SYNDROME LOADING AND ZERO-PADDING
# ============================================================

def load_syndromes(
    detection_file: Path,
    shot_ids: np.ndarray,
    detector_count: int
):

    bytes_per_shot = (detector_count + 7) // 8

    file_size = detection_file.stat().st_size

    if file_size % bytes_per_shot != 0:
        raise ValueError(
            f"Invalid B8 file size: {detection_file}\n"
            f"File size: {file_size}\n"
            f"Bytes per shot: {bytes_per_shot}"
        )

    total_shots = file_size // bytes_per_shot

    if (
        np.any(shot_ids < 0)
        or np.any(shot_ids >= total_shots)
    ):
        raise IndexError(
            f"Shot index outside B8 file bounds: "
            f"{detection_file}"
        )

    packed = np.memmap(
        detection_file,
        dtype=np.uint8,
        mode="r",
        shape=(total_shots, bytes_per_shot)
    )

    try:

        selected = np.asarray(
            packed[shot_ids]
        )

    finally:

        mmap_handle = getattr(packed, "_mmap", None)

        if mmap_handle is not None:
            mmap_handle.close()

    syndrome = np.unpackbits(
        selected,
        axis=1,
        bitorder="little"
    )[:, :detector_count]

    syndrome = syndrome.astype(
        np.float32,
        copy=False
    )

    syndrome_tensor = torch.from_numpy(
        np.ascontiguousarray(syndrome)
    )

    if syndrome_tensor.shape[-1] > MAX_FEATURES:
        raise ValueError(
            f"Syndrome dimension exceeds {MAX_FEATURES}"
        )

    syndrome_padded = F.pad(
        syndrome_tensor,
        (0, MAX_FEATURES - syndrome_tensor.shape[-1]),
        mode="constant",
        value=0
    )

    return syndrome_padded.numpy()


# ============================================================
# 8. OBSERVABLE TARGET PARSING
# ============================================================

def parse_observable(value, shot_id):

    if value is None:
        raise ValueError(
            f"Missing actual_observables for shot {shot_id}"
        )

    if isinstance(value, (float, np.floating)) and np.isnan(value):
        raise ValueError(
            f"Missing actual_observables for shot {shot_id}"
        )

    # Handle string representations such as '[0]' and '[1]'.
    if isinstance(value, (str, np.str_)):
        try:
            value = ast.literal_eval(str(value))
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Shot {shot_id}: cannot parse actual_observables "
                f"value {value!r}"
            ) from exc

    array = np.asarray(value).reshape(-1)

    if array.size != 1:
        raise ValueError(
            f"Shot {shot_id}: expected one logical observable, "
            f"received {array.size}: {value!r}"
        )

    bit = int(array[0])

    if bit not in (0, 1):
        raise ValueError(
            f"Shot {shot_id}: observable must be binary, "
            f"received {bit}"
        )

    return bit


# ============================================================
# 9. CHRONOLOGICAL DATA PREPARATION
# ============================================================

def prepare_experiment(
    parquet_file,
    detection_file,
    detector_count
):

    frame = pd.read_parquet(parquet_file)

    required = {
        "shot",
        "syndrome_valid",
        "actual_observables"
    }

    missing = required.difference(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {parquet_file}: {missing}"
        )

    if frame.empty:
        raise ValueError(
            f"Empty Parquet file: {parquet_file}"
        )

    if frame["shot"].isna().any():
        raise ValueError(
            f"Null shot IDs: {parquet_file}"
        )

    frame["shot"] = frame["shot"].astype(np.int64)

    if frame["shot"].duplicated().any():
        raise ValueError(
            f"Duplicate shot IDs: {parquet_file}"
        )

    # Preserve chronological ordering.
    frame = frame.sort_values(
        "shot",
        kind="stable"
    ).reset_index(drop=True)

    total_rows = len(frame)

    # Final 20% is the held-out test partition.
    test_count = int(
        math.ceil(total_rows * (1.0 - TRAIN_FRACTION))
    )

    boundary = total_rows - test_count

    if boundary <= 0 or boundary >= total_rows:
        raise ValueError(
            f"Invalid train/test split: {parquet_file}"
        )

    train_frame = frame.iloc[:boundary].copy()
    test_frame = frame.iloc[boundary:].copy()

    # Filter invalid syndromes AFTER chronological splitting.
    train_frame = train_frame.loc[
        train_frame["syndrome_valid"].astype(np.int64) == 1
    ]

    test_frame = test_frame.loc[
        test_frame["syndrome_valid"].astype(np.int64) == 1
    ]

    if train_frame.empty or test_frame.empty:
        raise ValueError(
            f"Empty valid training or testing partition: "
            f"{parquet_file}"
        )

    train_ids = train_frame["shot"].to_numpy(
        dtype=np.int64
    )

    test_ids = test_frame["shot"].to_numpy(
        dtype=np.int64
    )

    train_x = load_syndromes(
        detection_file,
        train_ids,
        detector_count
    )

    test_x = load_syndromes(
        detection_file,
        test_ids,
        detector_count
    )

    train_y = np.asarray(
        [
            parse_observable(value, shot)
            for shot, value in zip(
                train_ids,
                train_frame["actual_observables"].tolist()
            )
        ],
        dtype=np.float32
    ).reshape(-1, 1)

    test_y = np.asarray(
        [
            parse_observable(value, shot)
            for shot, value in zip(
                test_ids,
                test_frame["actual_observables"].tolist()
            )
        ],
        dtype=np.float32
    ).reshape(-1, 1)

    return train_x, train_y, test_x, test_y


# ============================================================
# 10. TRAINING WITH LOSS GRAPH SAVING
# ============================================================

def train_experiment(
    model,
    optimizer,
    criterion,
    train_x,
    train_y,
    experiment_number,
    total_experiments,
    all_losses,
    experiment_label
):

    x = torch.from_numpy(train_x).to(DEVICE)
    y = torch.from_numpy(train_y).to(DEVICE)

    epoch_losses = []

    model.train()

    total_batches = (
        len(x) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    progress_interval = 500

    for epoch in range(EPOCHS_PER_FILE):

        weighted_loss = 0.0
        observations = 0

        print(
            f"\nExperiment {experiment_number}/{total_experiments} | "
            f"Epoch {epoch + 1}/{EPOCHS_PER_FILE} | "
            f"Starting training: {total_batches:,} batches",
            flush=True
        )

        # Chronological batches. No shuffling.
        for batch_number, start in enumerate(
            range(0, len(x), BATCH_SIZE),
            start=1
        ):

            end = min(
                start + BATCH_SIZE,
                len(x)
            )

            batch_x = x[start:end]
            batch_y = y[start:end]

            optimizer.zero_grad(set_to_none=True)

            prediction = model(batch_x)

            loss = criterion(
                prediction,
                batch_y
            )

            loss.backward()
            optimizer.step()

            count = len(batch_x)

            weighted_loss += loss.item() * count
            observations += count

            # Print progress without waiting for the full epoch.
            if (
                batch_number % progress_interval == 0
                or batch_number == total_batches
            ):

                print(
                    f"  Batch {batch_number:,}/{total_batches:,} "
                    f"({100.0 * batch_number / total_batches:.1f}%)",
                    flush=True
                )

        average_loss = weighted_loss / observations

        epoch_losses.append(average_loss)
        all_losses.append(average_loss)

        print(
            f"Experiment {experiment_number}/{total_experiments} | "
            f"Epoch {epoch + 1}/{EPOCHS_PER_FILE} | "
            f"Loss: {average_loss:.8f}",
            flush=True
        )

    # Create and save one loss graph for this experiment.
    loss_fig, loss_ax = plt.subplots(figsize=(10, 5))

    epochs = np.arange(1, len(epoch_losses) + 1)

    loss_ax.plot(
        epochs,
        epoch_losses,
        marker="o",
        linewidth=1.5,
        label="Training loss"
    )

    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Binary cross-entropy loss")
    loss_ax.set_title(
        f"FNN Training Loss | "
        f"Experiment {experiment_number}/{total_experiments} | "
        f"{experiment_label}"
    )
    loss_ax.set_xticks(epochs)
    loss_ax.grid(True, alpha=0.3)
    loss_ax.legend()

    loss_fig.tight_layout()

    # Save graph in the separate output folder.
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    safe_label = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        experiment_label
    )

    plot_filename = (
        f"experiment_{experiment_number:05d}_"
        f"{safe_label}.png"
    )

    plot_path = PLOT_DIR / plot_filename

    loss_fig.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Loss graph saved: {plot_path}")

    # Close the figure without displaying it.
    plt.close(loss_fig)

    return epoch_losses


# ============================================================
# 11. INFERENCE AND PER-SHOT MODEL-ONLY TIMING
# ============================================================

@torch.inference_mode()
def evaluate_experiment(
    model,
    test_x,
    test_y
):

    model.eval()

    # Input preparation and device transfer BEFORE timing.
    x = torch.from_numpy(test_x).to(DEVICE)

    predictions = []
    shot_latencies = []

    for index in range(len(x)):

        shot_input = x[index:index + 1]

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        output = model(shot_input)

        binary_output = (
            output >= 0.5
        ).to(torch.uint8)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        shot_latencies.append(
            end_time - start_time
        )

        # Python scalar extraction AFTER timing.
        prediction = int(
            binary_output.item()
        )

        predictions.append(prediction)

    predictions = np.asarray(
        predictions,
        dtype=np.uint8
    )

    actual = test_y.astype(
        np.uint8
    ).reshape(-1)

    if predictions.shape != actual.shape:
        raise RuntimeError(
            "Prediction and target dimensions do not match."
        )

    if len(shot_latencies) != len(actual):
        raise RuntimeError(
            "Inference timing count does not match test-shot count."
        )

    failures = int(
        np.count_nonzero(predictions != actual)
    )

    shots = len(actual)

    total_inference_time = float(
        np.sum(shot_latencies)
    )

    average_latency = float(
        np.mean(shot_latencies)
    )

    return {
        "failures": failures,
        "shots": shots,
        "total_inference_time": total_inference_time,
        "average_latency": average_latency,
        "predictions": predictions
    }


# ============================================================
# 12. ROUND-BASED LER
# ============================================================

def calculate_round_ler(results):

    print("\n" + "=" * 78)
    print("ROUND-BASED LOGICAL ERROR RATES")
    print("=" * 78)

    for distance in (3, 5):

        print(f"\nDISTANCE d={distance}")

        print(
            f"{'Rounds':>10} "
            f"{'Failures':>14} "
            f"{'Test shots':>14} "
            f"{'P_L(N)':>18}"
        )

        for rounds in sorted(results[distance]):

            failures = results[distance][rounds]["failures"]
            shots = results[distance][rounds]["shots"]

            if shots == 0:
                continue

            p_l = failures / shots

            print(
                f"{rounds:>10} "
                f"{failures:>14,} "
                f"{shots:>14,} "
                f"{p_l:>18.10f}"
            )


# ============================================================
# 13. FINAL SLOPE-DERIVED LER
# ============================================================

def fit_final_ler(distance, round_results):

    points = []

    for rounds in sorted(round_results):

        failures = round_results[rounds]["failures"]
        shots = round_results[rounds]["shots"]

        if shots == 0:
            continue

        p_l = failures / shots

        fidelity = 1.0 - 2.0 * p_l

        if fidelity <= 0:
            print(
                f"d={distance}, N={rounds}: "
                "non-positive fidelity; excluded from log fit."
            )
            continue

        points.append(
            (rounds, fidelity)
        )

    if len(points) < 2:
        print(
            f"Distance {distance}: "
            "insufficient points for regression."
        )
        return None

    rounds = np.asarray(
        [p[0] for p in points],
        dtype=np.float64
    )

    log_fidelity = np.log(
        np.asarray(
            [p[1] for p in points],
            dtype=np.float64
        )
    )

    slope, intercept = np.polyfit(
        rounds,
        log_fidelity,
        1
    )

    fitted = intercept + slope * rounds

    ss_res = np.sum(
        (log_fidelity - fitted) ** 2
    )

    ss_tot = np.sum(
        (log_fidelity - np.mean(log_fidelity)) ** 2
    )

    r_squared = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else float("nan")
    )

    epsilon_l = (
        1.0 - np.exp(slope)
    ) / 2.0

    return {
        "epsilon_l": float(epsilon_l),
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "points": len(points)
    }


# ============================================================
# 14. MAIN
# ============================================================

def main():

    global_start = time.perf_counter()

    print("=" * 78)
    print("RISE QEC — LOGICAL OBSERVABLE FFNN")
    print("=" * 78)

    print(f"Dataset: {DATASET_ROOT}")
    print(f"Device: {DEVICE}")
    print("Architecture: 1024 -> 128 -> 32 -> 1")
    print(f"Zero-padding dimension: {MAX_FEATURES}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs per experiment: {EPOCHS_PER_FILE}")
    print("Training split: chronological first 80%")
    print("Testing split: chronological final 20%")
    print("Shuffling: disabled")
    print("Inference timing: model computation only")
    print("Latency target: 1 microsecond per shot")
    print(f"Training plots: {PLOT_DIR}")
    print("Other output files: disabled")

    # --------------------------------------------------------
    # Discover files in sample-first order.
    # --------------------------------------------------------

    samples = discover_samples()

    if not samples:
        raise FileNotFoundError(
            f"No sample folders found in {DATASET_ROOT}"
        )

    files_by_sample = {}

    for sample_dir in samples:

        files = discover_parquet_files(sample_dir)

        if files:
            files_by_sample[sample_dir] = files

    total_experiments = sum(
        len(files)
        for files in files_by_sample.values()
    )

    if total_experiments == 0:
        raise FileNotFoundError(
            f"No {PARQUET_NAME} files found."
        )

    print(
        f"\nSamples found: {len(files_by_sample)}"
    )

    print(
        f"Experiments found: {total_experiments:,}"
    )

    # --------------------------------------------------------
    # Validate detector counts and cache dimensions.
    # --------------------------------------------------------

    detector_counts = validate_input_dimensions(
        files_by_sample
    )

    # --------------------------------------------------------
    # Initialise model and optimizer exactly once.
    # --------------------------------------------------------

    model = LogicalObservableFFNN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.BCELoss()

    print("\nModel and optimizer initialised once.")
    print(
        "Weights and Adam state persist across all experiments."
    )

    # --------------------------------------------------------
    # Aggregation structures.
    # --------------------------------------------------------

    ler_results = {
        3: defaultdict(
            lambda: {
                "failures": 0,
                "shots": 0
            }
        ),
        5: defaultdict(
            lambda: {
                "failures": 0,
                "shots": 0
            }
        )
    }

    experiment_latency = []
    experiment_test_shots = []
    experiment_total_inference_times = []

    all_losses = []

    experiment_number = 0

    # --------------------------------------------------------
    # Traverse sample -> subfolder -> Parquet.
    # --------------------------------------------------------

    for sample_dir, parquet_files in files_by_sample.items():

        print("\n" + "=" * 78)
        print(f"ENTERING {sample_dir.name}")
        print("=" * 78)

        for parquet_file in parquet_files:

            experiment_number += 1

            distance, rounds = get_distance_and_round(
                parquet_file
            )

            detector_count = detector_counts[
                str(parquet_file.resolve())
            ]

            detection_file = find_companion_file(
                parquet_file.parent,
                sample_dir,
                DETECTION_NAME
            )

            print("\n" + "-" * 78)

            print(
                f"EXPERIMENT "
                f"{experiment_number}/{total_experiments}"
            )

            print(
                f"Sample: {sample_dir.name} | "
                f"Distance: {distance} | "
                f"Rounds: {rounds}"
            )

            print(
                f"Detector count: {detector_count} | "
                f"Padded input: {MAX_FEATURES}"
            )

            print(f"Parquet: {parquet_file}")
            print("-" * 78)

            # Prepare this experiment's data.
            train_x, train_y, test_x, test_y = prepare_experiment(
                parquet_file,
                detection_file,
                detector_count
            )

            print(
                f"Training shots: {len(train_y):,} | "
                f"Test shots: {len(test_y):,}"
            )

            experiment_label = (
                f"{sample_dir.name} | "
                f"d={distance} | N={rounds}"
            )

            # Train the persistent model for exactly 10 epochs.
            train_experiment(
                model,
                optimizer,
                criterion,
                train_x,
                train_y,
                experiment_number,
                total_experiments,
                all_losses,
                experiment_label
            )

            # Evaluate held-out test shots.
            evaluation = evaluate_experiment(
                model,
                test_x,
                test_y
            )

            failures = evaluation["failures"]
            shots = evaluation["shots"]

            ler_results[distance][rounds]["failures"] += failures
            ler_results[distance][rounds]["shots"] += shots

            average_latency = evaluation["average_latency"]

            total_inference_time = (
                evaluation["total_inference_time"]
            )

            experiment_latency.append(
                average_latency
            )

            experiment_test_shots.append(
                shots
            )

            experiment_total_inference_times.append(
                total_inference_time
            )

            print(
                f"\nHeld-out logical failures: "
                f"{failures:,}/{shots:,}"
            )

            print(
                f"Total model inference time: "
                f"{total_inference_time:.8f} seconds"
            )

            print(
                f"Average model inference latency: "
                f"{average_latency * 1000:.6f} ms/shot"
            )

            print(
                f"Average model inference latency: "
                f"{average_latency * 1e6:.3f} "
                "microseconds/shot"
            )

            # Release experiment-specific arrays.
            del train_x, train_y, test_x, test_y

        print(
            f"\nCOMPLETED {sample_dir.name}"
        )

    # ========================================================
    # 15. ROUND-BASED LER
    # ========================================================

    calculate_round_ler(
        ler_results
    )

    # ========================================================
    # 16. FINAL LER FOR EACH DISTANCE
    # ========================================================

    print("\n" + "=" * 78)
    print("FINAL SLOPE-DERIVED LER")
    print("=" * 78)

    for distance in (3, 5):

        fit = fit_final_ler(
            distance,
            ler_results[distance]
        )

        if fit is None:
            continue

        print(f"\nDistance d={distance}")

        print(
            f"Final LER: {fit['epsilon_l']:.12g}"
        )

        print(
            f"Slope: {fit['slope']:.12g}"
        )

        print(
            f"Intercept: {fit['intercept']:.12g}"
        )

        print(
            f"R-squared: {fit['r_squared']:.8f}"
        )

        print(
            f"Points used: {fit['points']}"
        )

    # ========================================================
    # 17. INFERENCE LATENCY
    # ========================================================

    print("\n" + "=" * 78)
    print("INFERENCE LATENCY — EXPERIMENT-LEVEL AVERAGES")
    print("=" * 78)

    for index, (latency, shots, total_time) in enumerate(
        zip(
            experiment_latency,
            experiment_test_shots,
            experiment_total_inference_times
        ),
        start=1
    ):

        print(
            f"Experiment {index:>5}: "
            f"{latency * 1000:.6f} ms/shot | "
            f"{latency * 1e6:.3f} microseconds/shot | "
            f"{shots:,} test shots | "
            f"{total_time:.8f} seconds total"
        )

    if experiment_latency:

        # Equal weight for every Parquet experiment.
        overall_average = float(
            np.mean(experiment_latency)
        )

        total_timed_shots = int(
            np.sum(experiment_test_shots)
        )

        total_inference_time = float(
            np.sum(experiment_total_inference_times)
        )

        print("\n" + "-" * 60)

        print(
            f"Experiments measured: "
            f"{len(experiment_latency):,}"
        )

        print(
            f"Total test shots timed: "
            f"{total_timed_shots:,}"
        )

        print(
            f"Sum of individual model inference times: "
            f"{total_inference_time:.8f} seconds"
        )

        print(
            f"Overall average inference latency: "
            f"{overall_average * 1000:.6f} ms/shot"
        )

        print(
            f"Overall average inference latency: "
            f"{overall_average * 1e6:.3f} microseconds/shot"
        )

        print(
            f"1 microsecond target achieved: "
            f"{overall_average <= 1e-6}"
        )

    # ========================================================
    # 19. COMPLETION
    # ========================================================

    elapsed = time.perf_counter() - global_start

    print("\n" + "=" * 78)
    print("COMPLETE")
    print("=" * 78)

    print(
        f"Experiments processed: "
        f"{experiment_number:,}/{total_experiments:,}"
    )

    print(
        f"Total training epochs: {len(all_losses):,}"
    )

    print(
        f"Total elapsed time: {elapsed:.2f} seconds"
    )

    print(f"Training plots saved in: {PLOT_DIR}")


if __name__ == "__main__":
    main()
