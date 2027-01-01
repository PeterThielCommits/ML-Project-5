"""Seeded transaction streams using fictional accounts and currency scenarios."""

from collections.abc import Iterator

import numpy as np

from fraud_detection.contracts import Region, Transaction

DEFAULT_START_MS = 1_735_689_600_000  # 2025-01-01 00:00:00 UTC
SHIFT_FRACTION = 0.80
REGIONS: tuple[Region, ...] = ("kz", "eu", "apac", "na")
HOME_CURRENCIES = ("KZT", "EUR", "SGD", "USD")
MERCHANT_CATEGORIES = ("5411", "5812", "5732", "5311")


def synthetic_transactions(
    events: int,
    seed: int = 42,
    *,
    start_ms: int = DEFAULT_START_MS,
    id_prefix: str = "synthetic",
) -> Iterator[Transaction]:
    """Yield chronologically ordered transactions without labels or model dependencies."""
    if events < 1 or seed < 0:
        raise ValueError("events must be positive and seed must be nonnegative")
    rng = np.random.default_rng(seed)
    time_ms = start_ms
    last_region, last_account = 0, 0
    shift_at = int(events * SHIFT_FRACTION)
    for index in range(events):
        time_ms += int(rng.integers(5_000, 45_001))
        shifted = index >= shift_at
        if index and rng.random() < 0.30:
            region_index, account_index = last_region, last_account
        else:
            region_weights = (0.33, 0.20, 0.26, 0.21) if shifted else (0.28, 0.27, 0.21, 0.24)
            region_index = int(rng.choice(len(REGIONS), p=region_weights))
            account_index = int(rng.integers(60))
        last_region, last_account = region_index, account_index
        cross_border = bool(rng.random() < (0.26 if shifted else 0.10))
        log_amount = rng.normal(8.1 + 0.40 * cross_border + 0.35 * shifted, 1.05)
        amount = min(max(round(float(np.exp(log_amount))), 1), 10_000_000_000)
        currency = "GBP" if cross_border and region_index != 1 else HOME_CURRENCIES[region_index]
        region = REGIONS[region_index]
        yield Transaction(
            transaction_id=f"{id_prefix}-{index}",
            account_id=f"{id_prefix}-{region}-{account_index}",
            occurred_at_ms=time_ms,
            region=region,
            amount_usd_minor=amount,
            currency=currency,
            merchant_category=MERCHANT_CATEGORIES[int(rng.integers(len(MERCHANT_CATEGORIES)))],
            cross_border=cross_border,
        )
