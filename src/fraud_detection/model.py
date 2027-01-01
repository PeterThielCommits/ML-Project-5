"""Validated, non-pickle model artifacts and CPU-only online inference."""

import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from xgboost import Booster

from fraud_detection.contracts import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, Features

PROBABILITY_EPSILON = 1e-12
ARTIFACT_SCHEMA_VERSION = 1
Dimension = Annotated[
    tuple[float, ...], Field(min_length=len(FEATURE_NAMES), max_length=len(FEATURE_NAMES))
]


class ArtifactSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class HistogramReference(ArtifactSchema):
    edges: tuple[float, ...] = Field(max_length=20)
    proportions: tuple[float, ...] = Field(min_length=1, max_length=21)

    @model_validator(mode="after")
    def check_histogram(self) -> "HistogramReference":
        if any(left >= right for left, right in pairwise(self.edges)):
            raise ValueError("histogram edges must be strictly increasing")
        if (
            len(self.proportions) != len(self.edges) + 1
            or any(value < 0 for value in self.proportions)
            or not math.isclose(math.fsum(self.proportions), 1.0, abs_tol=1e-9)
        ):
            raise ValueError("histogram bins must define a probability distribution")
        return self


class LinearWeights(ArtifactSchema):
    mean: Dimension
    scale: Dimension
    coefficients: Dimension
    intercept: float

    @model_validator(mode="after")
    def check_scale(self) -> "LinearWeights":
        if any(value <= 0 for value in self.scale):
            raise ValueError("feature scale must be positive")
        return self


class Calibration(ArtifactSchema):
    slope: float = Field(ge=0)
    intercept: float

    def probability(self, margin: float) -> float:
        logit = self.slope * margin + self.intercept
        if not math.isfinite(logit):
            raise ValueError("model produced a non-finite margin")
        tail = math.exp(-abs(logit))
        probability = 1.0 / (1.0 + tail) if logit >= 0 else tail / (1.0 + tail)
        return min(max(probability, PROBABILITY_EPSILON), 1.0 - PROBABILITY_EPSILON)


class ModelManifest(ArtifactSchema):
    artifact_schema: Literal[ARTIFACT_SCHEMA_VERSION]
    feature_schema: Literal[FEATURE_SCHEMA_VERSION]
    feature_names: tuple[str, ...]
    version: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,47}$")
    kind: Literal["logistic", "xgboost"]
    threshold: float = Field(ge=0, le=1)
    calibration: Calibration
    linear_weights: LinearWeights | None = None
    booster_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    training_seed: int = Field(ge=0)
    training_events: int = Field(gt=0)
    drift_reference: dict[str, HistogramReference]

    @model_validator(mode="after")
    def check_contract(self) -> "ModelManifest":
        if self.feature_names != FEATURE_NAMES or set(self.drift_reference) != set(FEATURE_NAMES):
            raise ValueError("artifact feature names do not match the serving schema")
        if self.kind == "logistic" and (self.linear_weights is None or self.booster_sha256):
            raise ValueError("logistic artifacts must contain linear weights only")
        if self.kind == "xgboost" and (self.booster_sha256 is None or self.linear_weights):
            raise ValueError("XGBoost artifacts must contain a booster digest only")
        return self


class ModelBundle:
    """Load an immutable bundle from a trusted deployment location."""

    def __init__(self, manifest: ModelManifest, booster: Booster | None = None) -> None:
        self.version = manifest.version
        self.threshold = manifest.threshold
        self.drift_reference = dict(manifest.drift_reference)
        self._calibration = manifest.calibration
        self._booster = booster
        self._intercept = 0.0
        self._linear: tuple[tuple[float, float, float], ...] = ()
        if weights := manifest.linear_weights:
            self._intercept = weights.intercept
            self._linear = tuple(
                zip(weights.mean, weights.scale, weights.coefficients, strict=True)
            )
        if (manifest.kind == "xgboost") != (booster is not None):
            raise ValueError("a loaded booster is required for an XGBoost artifact")

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        manifest_data = _bounded_read(path / "manifest.json", 65_536)
        manifest = ModelManifest.model_validate_json(manifest_data)
        booster = None
        if manifest.kind == "xgboost":
            content = _bounded_read(path / "booster.json", 32 * 1024 * 1024)
            if not content.startswith(b"{") or _sha256(content) != manifest.booster_sha256:
                raise ValueError("invalid booster digest or format")
            booster = Booster(params={"nthread": 1})
            booster.load_model(bytearray(content))
            booster.set_param({"nthread": 1, "device": "cpu"})
            native = json.loads(booster.save_config())["learner"]
            if (
                booster.num_features() != len(FEATURE_NAMES)
                or native["objective"]["name"] != "binary:logistic"
                or native["gradient_booster"]["name"] != "gbtree"
            ):
                raise ValueError("unsupported booster shape, objective or tree type")
        return cls(manifest, booster)

    def predict_proba(self, features: Features) -> float:
        vector = features.vector()
        if self._booster is None:
            contributions = (
                coefficient * (value - mean) / scale
                for value, (mean, scale, coefficient) in zip(vector, self._linear, strict=True)
            )
            margin = self._intercept + math.fsum(contributions)
        else:
            row = np.asarray([vector], dtype=np.float32)
            margin = float(self._booster.inplace_predict(row, predict_type="margin")[0])
        return self._calibration.probability(margin)


def _bounded_read(path: Path, maximum_bytes: int) -> bytes:
    with path.open("rb") as file:
        content = file.read(maximum_bytes + 1)
    if len(content) > maximum_bytes:
        raise ValueError(f"artifact file is too large: {path.name}")
    return content


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
