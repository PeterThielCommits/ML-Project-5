"""Version one of the transaction and feature contracts."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

FEATURE_SCHEMA_VERSION = 1
FEATURE_NAMES = (
    "amount_log",
    "cross_border",
    "count_5m",
    "count_1h",
    "amount_sum_1h_log",
    "account_new",
)

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")]
Region = Literal["kz", "eu", "apac", "na"]
Action = Literal["allow", "review"]
Reason = Literal["model", "late_event", "stale_event", "state_capacity"]


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    transaction_id: Identifier
    account_id: Identifier
    occurred_at_ms: int = Field(ge=0, le=253402300799999)
    region: Region
    amount_usd_minor: int = Field(ge=1, le=10_000_000_000)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    merchant_category: str = Field(pattern=r"^[0-9]{4}$")
    cross_border: bool


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    amount_log: float = Field(ge=0, le=24)
    cross_border: Literal[0, 1]
    count_5m: int = Field(ge=0, le=100_000)
    count_1h: int = Field(ge=0, le=100_000)
    amount_sum_1h_log: float = Field(ge=0, le=35)
    account_new: Literal[0, 1]

    def vector(self) -> tuple[float, ...]:
        return (
            self.amount_log,
            float(self.cross_border),
            float(self.count_5m),
            float(self.count_1h),
            self.amount_sum_1h_log,
            float(self.account_new),
        )


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    transaction_id: Identifier
    region: Region
    score: float | None = Field(ge=0, le=1)
    action: Action
    reason: Reason
    model_version: Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,80}$")] | None
    duplicate: bool = False

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if self.reason == "model":
            if self.score is None or self.model_version is None:
                raise ValueError("Model decisions require a score and model version")
        elif self.action != "review" or self.score is not None or self.model_version is not None:
            raise ValueError("Fallback decisions must request review without a model score")
        return self
