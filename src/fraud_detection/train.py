"""Train and evaluate immutable champion and shadow bundles from synthetic replay."""

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix
from xgboost import train as train_booster

from fraud_detection.contracts import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, Features, Transaction
from fraud_detection.evaluation import (
    ReviewPolicy,
    offline_gates,
    paired_average_precision_interval,
)
from fraud_detection.model import (
    ARTIFACT_SCHEMA_VERSION,
    Calibration,
    HistogramReference,
    LinearWeights,
    ModelBundle,
    ModelManifest,
)
from fraud_detection.synthetic import REGIONS, SHIFT_FRACTION, synthetic_transactions

DATASET_VERSION = "simulated-payment-stream-v1"


@dataclass(frozen=True)
class TrainingConfig:
    events: int = 12_000
    seed: int = 42
    review_budget: float = 0.15

    def __post_init__(self) -> None:
        if self.events < 1000:
            raise ValueError("at least 1000 events are needed for chronological evaluation")
        if not 0 <= self.seed < 2**31:
            raise ValueError("seed must be between zero and 2^31 - 1")


@dataclass(frozen=True)
class Observation:
    event: Transaction
    features: Features
    label: int
    available_at_ms: int


@dataclass(frozen=True)
class Split:
    train: list[Observation]
    calibrate: list[Observation]
    threshold: list[Observation]
    test: list[Observation]
    cutoffs_ms: dict[str, int]
    excluded_delayed: dict[str, int]


def _label_probability(features: Features, shifted: bool) -> float:
    amount, foreign, velocity, count, _, new = features.vector()
    large = amount > 8.9
    burst = velocity >= 2
    logit = (
        -4.4
        + 0.35 * (amount - 8.0)
        + 0.55 * foreign
        + 0.45 * burst
        + 0.25 * (count >= 6)
        + 0.35 * new
        + 1.8 * foreign * large
        + 1.9 * burst * large
        + 0.55 * shifted * new * foreign
    )
    return 1.0 / (1.0 + math.exp(-logit))


def replay(config: TrainingConfig) -> tuple[list[Observation], str]:
    """Score each event against past state, then generate a separate delayed outcome."""
    from fraud_detection.features import MemoryFeatureStore

    rng = np.random.default_rng(config.seed + 1)
    store = MemoryFeatureStore()
    observations = []
    digest = hashlib.sha256(DATASET_VERSION.encode())
    shift_at = int(config.events * SHIFT_FRACTION)
    for index, transaction in enumerate(synthetic_transactions(config.events, config.seed)):
        features = store.observe(transaction).features
        label = int(rng.random() < _label_probability(features, index >= shift_at))
        delay_minutes = 5 + min(float(rng.exponential(65 if label else 30)), 355)
        available_at_ms = transaction.occurred_at_ms + int(delay_minutes * 60_000)
        observations.append(Observation(transaction, features, label, available_at_ms))
        digest.update(f"{transaction.model_dump_json()}\t{label}\t{available_at_ms}\n".encode())
    return observations, digest.hexdigest()


def temporal_split(rows: list[Observation]) -> Split:
    """Fit, calibrate, and choose thresholds using labels known at the next cutoff."""
    size = len(rows)
    boundary = [int(size * fraction) for fraction in (0.60, 0.70, SHIFT_FRACTION)]
    cutoffs = [rows[i].event.occurred_at_ms for i in boundary]
    raw_windows = [
        rows[: boundary[0]],
        rows[boundary[0] : boundary[1]],
        rows[boundary[1] : boundary[2]],
    ]
    windows = [
        [row for row in group if row.available_at_ms < cutoff]
        for group, cutoff in zip(raw_windows, cutoffs, strict=True)
    ]
    excluded = [len(raw) - len(mature) for raw, mature in zip(raw_windows, windows, strict=True)]
    return Split(
        train=windows[0],
        calibrate=windows[1],
        threshold=windows[2],
        test=rows[boundary[2] :],
        cutoffs_ms=dict(zip(("calibrate", "threshold", "test"), cutoffs, strict=True)),
        excluded_delayed=dict(zip(("train", "calibrate", "threshold"), excluded, strict=True)),
    )


def _matrix(rows: list[Observation]) -> NDArray:
    return np.asarray([row.features.vector() for row in rows], dtype=np.float64)


def _labels(rows: list[Observation]) -> NDArray:
    return np.asarray([row.label for row in rows], dtype=np.int8)


def _calibrate(raw_calibration: NDArray, labels: NDArray) -> Calibration:
    reg = LogisticRegression(max_iter=500).fit(raw_calibration.reshape(-1, 1), labels)
    slope = float(reg.coef_[0, 0])
    if slope < 0:
        # A monotone calibrator has its constrained optimum at zero slope here.
        base_rate = float(labels.mean())
        return Calibration(slope=0, intercept=math.log(base_rate / (1.0 - base_rate)))
    return Calibration(slope=slope, intercept=float(reg.intercept_[0]))


def _probabilities(calibration: Calibration, raw: NDArray) -> NDArray:
    return np.fromiter((calibration.probability(float(value)) for value in raw), dtype=np.float64)


def reference_histograms(train_matrix: NDArray) -> dict[str, HistogramReference]:
    fixed_edges = {
        "cross_border": (0.5,),
        "count_5m": (0.5, 1.5, 2.5, 4.5, 8.5),
        "count_1h": (0.5, 1.5, 3.5, 6.5, 10.5),
        "account_new": (0.5,),
    }
    reference = {}
    for index, name in enumerate(FEATURE_NAMES):
        values = train_matrix[:, index]
        edges = fixed_edges.get(name)
        if edges is None:
            quantiles = np.quantile(values, np.linspace(0.1, 0.9, 9))
            edges = tuple(float(value) for value in np.unique(quantiles))
        bins = np.searchsorted(edges, values, side="right")
        proportions = np.bincount(bins, minlength=len(edges) + 1) / values.size
        reference[name] = HistogramReference(edges=edges, proportions=tuple(proportions.tolist()))
    return reference


def _metrics(
    observations: list[Observation],
    scores: NDArray,
    threshold: float,
    policy: ReviewPolicy,
) -> dict:
    labels = _labels(observations)
    regions = np.asarray([row.event.region for row in observations])
    return {
        "overall": policy.measure(labels, scores, threshold),
        "regions": {
            region: policy.measure(labels[regions == region], scores[regions == region], threshold)
            for region in REGIONS
        },
    }


def _linear_fit(
    train_matrix: NDArray,
    train_labels: NDArray,
    seed: int,
    indices: tuple[int, ...],
) -> LinearWeights:
    reduced = train_matrix[:, indices]
    scaler = StandardScaler().fit(reduced)
    logistic = LogisticRegression(max_iter=500, random_state=seed)
    logistic.fit(scaler.transform(reduced), train_labels)
    dimension = len(FEATURE_NAMES)
    means, scales, coefficients = np.zeros(dimension), np.ones(dimension), np.zeros(dimension)
    means[list(indices)] = scaler.mean_
    scales[list(indices)] = scaler.scale_
    coefficients[list(indices)] = logistic.coef_[0]
    return LinearWeights(
        mean=tuple(means),
        scale=tuple(scales),
        coefficients=tuple(coefficients),
        intercept=float(logistic.intercept_[0]),
    )


def _linear_margins(weights: LinearWeights, features: list[Features]) -> NDArray:
    # Match the scalar serving formula exactly, including decisions on threshold ties.
    return np.asarray(
        [
            weights.intercept
            + math.fsum(
                coefficient * (value - mean) / scale
                for value, mean, scale, coefficient in zip(
                    row.vector(),
                    weights.mean,
                    weights.scale,
                    weights.coefficients,
                    strict=True,
                )
            )
            for row in features
        ]
    )


def _manifest(
    kind: str,
    threshold: float,
    calibration: Calibration,
    reference: dict[str, HistogramReference],
    config: TrainingConfig,
    dataset_digest: str,
    *,
    weights: LinearWeights | None = None,
    booster_digest: str | None = None,
) -> ModelManifest:
    settings = {
        "artifact_schema": ARTIFACT_SCHEMA_VERSION,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "kind": kind,
        "threshold": threshold,
        "calibration": calibration.model_dump(),
        "linear_weights": weights.model_dump() if weights else None,
        "booster_sha256": booster_digest,
        "dataset_sha256": dataset_digest,
        "training_seed": config.seed,
        "training_events": config.events,
        "drift_reference": {key: value.model_dump() for key, value in reference.items()},
    }
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    model_version = f"{kind}-{hashlib.sha256(payload).hexdigest()[:12]}"
    return ModelManifest.model_validate(settings | {"version": model_version})


def _save_run(output_dir: Path, artifacts: dict[str, bytes]) -> None:
    """Publish a complete run atomically. Existing outputs are immutable."""
    output_dir = output_dir.absolute()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and any(output_dir.iterdir()):
        if all(
            (output_dir / key).is_file() and (output_dir / key).read_bytes() == data
            for key, data in artifacts.items()
        ):
            return
        raise FileExistsError(f"choose an empty output directory: {output_dir}")
    with TemporaryDirectory(prefix=".fraud-training-", dir=output_dir.parent) as staging_root:
        staged = Path(staging_root) / "run"
        for relative, payload in artifacts.items():
            file = staged / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(payload)
        # No artifacts become visible if either serving bundle fails to load.
        for role in ("champion", "candidate"):
            ModelBundle.load(staged / role)
        staged.replace(output_dir)


def run(output_dir: Path, config: TrainingConfig) -> dict:
    policy = ReviewPolicy(budget=config.review_budget)
    observations, dataset_digest = replay(config)
    split = temporal_split(observations)
    train_matrix, train_labels = _matrix(split.train), _labels(split.train)
    calibration_labels, threshold_labels = _labels(split.calibrate), _labels(split.threshold)
    for split_name, labels in {
        "train": train_labels,
        "calibrate": calibration_labels,
        "threshold": threshold_labels,
        "test": _labels(split.test),
    }.items():
        if np.unique(labels).size < 2:
            raise ValueError(f"the {split_name} period needs both label classes, use more events")
    reference = reference_histograms(train_matrix)
    windows = (split.calibrate, split.threshold, split.test)
    feature_windows = [[row.features for row in period] for period in windows]
    weights = _linear_fit(train_matrix, train_labels, config.seed, tuple(range(len(FEATURE_NAMES))))
    ablation = _linear_fit(train_matrix, train_labels, config.seed, (0, 1))
    xgb_parameters = {
        "objective": "binary:logistic",
        "max_depth": 3,
        "eta": 0.08,
        "nthread": 1,
        "tree_method": "hist",
        "min_child_weight": 4,
        "seed": config.seed,
    }
    booster = train_booster(
        xgb_parameters, DMatrix(train_matrix, label=train_labels, nthread=1), num_boost_round=90
    )
    booster_content = bytes(booster.save_raw(raw_format="json"))
    raw_predictions = {
        "champion": [_linear_margins(weights, rows) for rows in feature_windows],
        "candidate": [
            booster.inplace_predict(_matrix(rows).astype(np.float32), predict_type="margin")
            for rows in windows
        ],
        "no_velocity_ablation": [_linear_margins(ablation, rows) for rows in feature_windows],
    }
    results, test_scores, manifests = {}, {}, {}
    for name, (calibration_margin, threshold_margin, test_margin) in raw_predictions.items():
        calibration = _calibrate(calibration_margin, calibration_labels)
        validation_scores = _probabilities(calibration, threshold_margin)
        threshold = policy.select_threshold(threshold_labels, validation_scores)
        test_scores[name] = _probabilities(calibration, test_margin)
        results[name] = {
            "threshold": threshold,
            "validation": policy.measure(threshold_labels, validation_scores, threshold),
            "test": _metrics(split.test, test_scores[name], threshold, policy),
        }
        if name == "champion":
            manifests[name] = _manifest(
                "logistic",
                threshold,
                calibration,
                reference,
                config,
                dataset_digest,
                weights=weights,
            )
        elif name == "candidate":
            manifests[name] = _manifest(
                "xgboost",
                threshold,
                calibration,
                reference,
                config,
                dataset_digest,
                booster_digest=hashlib.sha256(booster_content).hexdigest(),
            )
    gates = offline_gates(
        results["champion"]["test"]["overall"], results["candidate"]["test"]["overall"], policy
    )
    report = {
        "dataset": {"version": DATASET_VERSION, "sha256": dataset_digest, "synthetic": True},
        "python": platform.python_version(),
        "packages": {
            package: version(package) for package in ("numpy", "scikit-learn", "xgboost-cpu")
        },
        "config": asdict(config),
        "policy": asdict(policy),
        "sample_counts": {
            name: len(getattr(split, name)) for name in ("train", "calibrate", "threshold", "test")
        },
        "cutoffs_ms": split.cutoffs_ms,
        "unavailable_labels_excluded": split.excluded_delayed,
        "versions": {name: manifest.version for name, manifest in manifests.items()},
        "models": results,
        "candidate_minus_champion_average_precision": paired_average_precision_interval(
            _labels(split.test),
            test_scores["champion"],
            test_scores["candidate"],
            seed=config.seed,
        ),
        "candidate_offline_gates": gates,
        "candidate_passed_all_offline_gates": all(gates.values()),
        "shadow_only": True,
    }
    _save_run(
        output_dir,
        {
            "champion/manifest.json": manifests["champion"].model_dump_json(indent=2).encode()
            + b"\n",
            "candidate/manifest.json": manifests["candidate"].model_dump_json(indent=2).encode()
            + b"\n",
            "candidate/booster.json": booster_content,
            "evaluation.json": json.dumps(
                report, indent=2, sort_keys=True, allow_nan=False
            ).encode()
            + b"\n",
        },
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--events", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-budget", type=float, default=0.15)
    parser.add_argument("--require-offline-gates", action="store_true")
    options = parser.parse_args(argv)
    report = run(
        options.output_dir, TrainingConfig(options.events, options.seed, options.review_budget)
    )
    print(f"Evaluation saved to {options.output_dir / 'evaluation.json'}")
    for role, result in report["models"].items():
        metrics = result["test"]["overall"]
        print(f"{role}: AP={metrics['average_precision']:.4f}, review={metrics['review_rate']:.2%}")
    print(
        f"Candidate passed synthetic offline gates: {report['candidate_passed_all_offline_gates']}"
    )
    return (
        int(options.require_offline_gates and not report["candidate_passed_all_offline_gates"]) * 2
    )


if __name__ == "__main__":
    sys.exit(main())
