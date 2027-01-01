from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from fraud_detection.contracts import FEATURE_NAMES, Features
from fraud_detection.evaluation import ReviewPolicy
from fraud_detection.model import Calibration, HistogramReference, ModelBundle, ModelManifest
from fraud_detection.synthetic import synthetic_transactions
from fraud_detection.train import (
    Observation,
    TrainingConfig,
    reference_histograms,
    run,
    temporal_split,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    output = tmp_path_factory.mktemp("training") / "run"
    report = run(output, TrainingConfig(events=3000))
    return output, report


def _example_features() -> Features:
    return Features(
        amount_log=9.0,
        cross_border=1,
        count_5m=3,
        count_1h=5,
        amount_sum_1h_log=10.0,
        account_new=0,
    )


@pytest.mark.parametrize("role", ["champion", "candidate"])
def test_published_artifact_scores_deterministically_and_agrees_with_report(trained, role):
    output, report = trained
    model = ModelBundle.load(output / role)
    features = _example_features()
    probability = model.predict_proba(features)
    assert 0 < probability < 1
    assert report["versions"][role] == model.version
    assert report["models"][role]["threshold"] == model.threshold
    assert set(model.drift_reference) == set(FEATURE_NAMES)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(model.predict_proba, [features] * 12)) == {probability}


def test_corrupt_booster_and_an_incompatible_manifest_fail_closed(trained, tmp_path):
    output, _ = trained
    native = (output / "candidate" / "booster.json").read_bytes()
    (tmp_path / "booster.json").write_bytes(native + b" ")
    (tmp_path / "manifest.json").write_bytes((output / "candidate" / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="booster digest"):
        ModelBundle.load(tmp_path)

    original = ModelManifest.model_validate_json(
        (output / "champion" / "manifest.json").read_bytes()
    )
    (tmp_path / "manifest.json").write_text(
        original.model_copy(update={"feature_names": FEATURE_NAMES[::-1]}).model_dump_json()
    )
    with pytest.raises(ValidationError, match="feature names"):
        ModelBundle.load(tmp_path)


def test_retraining_identical_configuration_keeps_immutable_output(trained):
    output, report = trained
    snapshot = {
        str(path.relative_to(output)): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert run(output, TrainingConfig(events=3000)) == report
    assert {
        str(path.relative_to(output)): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    } == snapshot


def test_labels_at_cutoff_are_excluded_and_test_stays_future():
    events = list(synthetic_transactions(10))
    rows = [
        Observation(event, _example_features(), i % 2, event.occurred_at_ms)
        for i, event in enumerate(events)
    ]
    rows[5] = replace(rows[5], available_at_ms=events[6].occurred_at_ms)
    rows[6] = replace(rows[6], available_at_ms=events[7].occurred_at_ms)
    rows[7] = replace(rows[7], available_at_ms=events[8].occurred_at_ms)
    split = temporal_split(rows)
    assert split.train == rows[:5]
    assert not split.calibrate and not split.threshold
    assert split.test == rows[8:]
    assert split.excluded_delayed == {"train": 1, "calibrate": 1, "threshold": 1}


def test_threshold_preserves_whole_ties_and_review_budget():
    labels = np.array([1, 0, 1, 0, 0])
    scores = np.array([0.8, 0.8, 0.6, 0.2, 0.1])
    assert ReviewPolicy(budget=0.2).select_threshold(labels, scores) == 1.0
    threshold = ReviewPolicy(budget=0.4).select_threshold(labels, scores)
    assert threshold == 0.8
    assert ReviewPolicy(budget=0.4).measure(labels, scores, threshold)["review_rate"] == 0.4
    assert Calibration(slope=1.0, intercept=0).probability(1000) < 1.0


def test_training_histogram_uses_the_same_edge_semantics_as_serving():
    rows = np.asarray([[8, 0, 0, 3, 8, 1], [9, 1, 1, 9, 10, 0], [10, 1, 2, 1, 2, 0]])
    references = reference_histograms(rows)
    for index, name in enumerate(FEATURE_NAMES):
        histogram = references[name]
        active_bins = [bisect_right(histogram.edges, value) for value in rows[:, index]]
        measured = tuple(
            active_bins.count(i) / len(rows) for i in range(len(histogram.proportions))
        )
        assert histogram.proportions == pytest.approx(measured)
    assert references["cross_border"].edges == (0.5,)
    with pytest.raises(ValidationError):
        HistogramReference(edges=(1, 1), proportions=(0, 1, 0))
