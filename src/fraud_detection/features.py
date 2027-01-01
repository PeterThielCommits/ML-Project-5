"""Atomic point-in-time features for a region and account.

State and retry snapshots have a processing-time retention horizon. Deploy clients with
stable home-region routing and replay within the configured deduplication horizon.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from hashlib import sha256
from math import log1p
from threading import Lock
from time import monotonic
from typing import Protocol

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from .contracts import FEATURE_SCHEMA_VERSION, Decision, Features, Transaction

FIVE_MINUTES_MS = 300_000
ONE_HOUR_MS = 3_600_000
DEFAULT_MAX_EVENTS = 10_000
DEFAULT_RETENTION_SECONDS = 86_400
MAX_SUPPORTED_EVENTS = 100_000


class LateEvent(Exception):
    """A new event precedes the latest accepted event for its account."""


class EventConflict(Exception):
    """The same transaction identifier was reused with different event data."""


class StateCapacityExceeded(Exception):
    """The account's active history is full."""


@dataclass(frozen=True, slots=True)
class FeatureObservation:
    features: Features
    duplicate: bool


class FeatureStore(Protocol):
    def observe(self, event: Transaction) -> FeatureObservation: ...
    def begin_scoring(
        self, event: Transaction, *, ingest: bool
    ) -> FeatureObservation | Decision | None: ...
    def commit_decision(self, event: Transaction, decision: Decision) -> Decision: ...
    def ping(self) -> bool: ...


def _validate_limits(max_events: int, retention_seconds: int) -> None:
    if not 1 <= max_events <= MAX_SUPPORTED_EVENTS:
        raise ValueError(f"max_events must be between 1 and {MAX_SUPPORTED_EVENTS}")
    if retention_seconds < 1:
        raise ValueError("retention_seconds must be positive")


def _derive(event: Transaction, count_5m: int, count_1h: int, prior_amount: int) -> Features:
    return Features(
        amount_log=log1p(event.amount_usd_minor),
        cross_border=1 if event.cross_border else 0,
        count_5m=count_5m,
        count_1h=count_1h,
        amount_sum_1h_log=log1p(prior_amount),
        account_new=0 if count_1h else 1,
    )


@dataclass(slots=True)
class _MemoryAccount:
    expires_at: float = 0.0
    watermark_ms: int = -1
    history: deque[tuple[int, int]] = field(default_factory=deque)
    snapshots: OrderedDict[str, tuple[float, Transaction, Features]] = field(
        default_factory=OrderedDict
    )


class MemoryFeatureStore:
    """Thread-safe reference store for a single process, including offline replay."""

    def __init__(
        self,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
        retention_seconds: int = DEFAULT_RETENTION_SECONDS,
    ) -> None:
        _validate_limits(max_events, retention_seconds)
        self._max_events = max_events
        self._retention = retention_seconds
        self._accounts: OrderedDict[tuple[str, str], _MemoryAccount] = OrderedDict()
        self._lock = Lock()
        self._decisions: OrderedDict[tuple[str, str, str], tuple[float, Transaction, Decision]] = (
            OrderedDict()
        )

    def ping(self) -> bool:
        return True

    def _get_decision(self, event: Transaction, now: float) -> Decision | None:
        while self._decisions and next(iter(self._decisions.values()))[0] <= now:
            self._decisions.popitem(last=False)
        previous = self._decisions.get((event.region, event.account_id, event.transaction_id))
        if previous is None:
            return None
        _, saved_event, decision = previous
        if saved_event != event:
            raise EventConflict
        return decision.model_copy(update={"duplicate": True})

    def begin_scoring(
        self, event: Transaction, *, ingest: bool
    ) -> FeatureObservation | Decision | None:
        with self._lock:
            decision = self._get_decision(event, monotonic())
        if decision is not None or not ingest:
            return decision
        return self.observe(event)

    def commit_decision(self, event: Transaction, decision: Decision) -> Decision:
        with self._lock:
            now = monotonic()
            saved = self._get_decision(event, now)
            if saved is not None:
                return saved
            account = self._accounts.get((event.region, event.account_id))
            snapshot = account.snapshots.get(event.transaction_id) if account else None
            if snapshot is not None and snapshot[0] > now and snapshot[1] != event:
                raise EventConflict
            key = event.region, event.account_id, event.transaction_id
            self._decisions[key] = now + self._retention, event, decision
            return decision

    def observe(self, event: Transaction) -> FeatureObservation:
        account_key = (event.region, event.account_id)
        with self._lock:
            now = monotonic()
            while self._accounts and next(iter(self._accounts.values())).expires_at <= now:
                self._accounts.popitem(last=False)
            state = self._accounts.get(account_key)
            if state is None:
                state = _MemoryAccount()

            while state.snapshots and next(iter(state.snapshots.values()))[0] <= now:
                state.snapshots.popitem(last=False)
            snapshot = state.snapshots.get(event.transaction_id)
            if snapshot is not None:
                _, previous_event, features = snapshot
                if previous_event != event:
                    raise EventConflict
                return FeatureObservation(features, duplicate=True)
            if event.occurred_at_ms < state.watermark_ms:
                raise LateEvent

            # The open lower bound excludes observations exactly one hour old.
            start_1h = event.occurred_at_ms - ONE_HOUR_MS
            while state.history and state.history[0][0] <= start_1h:
                state.history.popleft()
            if len(state.history) >= self._max_events:
                raise StateCapacityExceeded

            start_5m = event.occurred_at_ms - FIVE_MINUTES_MS
            features = _derive(
                event,
                count_5m=sum(timestamp > start_5m for timestamp, _ in state.history),
                count_1h=len(state.history),
                prior_amount=sum(amount for _, amount in state.history),
            )
            state.expires_at = now + self._retention
            state.watermark_ms = event.occurred_at_ms
            state.history.append((event.occurred_at_ms, event.amount_usd_minor))
            state.snapshots[event.transaction_id] = (state.expires_at, event, features)
            self._accounts[account_key] = state
            self._accounts.move_to_end(account_key)
            return FeatureObservation(features, duplicate=False)


# The ledger's running integer amount avoids reading history on the usual path.
# Expiry work is amortized over accepted events and bounded by the per-account cap.
# Account keys share a Redis hash tag so the script's operations share a slot.
_OBSERVE = """
local history_key, account_key, retry_key, decision_key = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local timestamp = tonumber(ARGV[1])
local amount = tonumber(ARGV[2])
local fingerprint = ARGV[3]
local capacity = tonumber(ARGV[4])
local retention = tonumber(ARGV[5])

if ARGV[6] ~= 'features' then
    local decided = redis.call('GET', decision_key)
    if decided then
        if string.sub(decided, 1, 64) ~= fingerprint then return {'conflict'} end
        return {'decided', string.sub(decided, 66)}
    end
    if ARGV[6] == 'lookup' then return {'absent'} end
end

local previous = redis.call('GET', retry_key)
if previous then
    local saved, count5, count1, prior = string.match(previous, '^(%x+):(%d+):(%d+):(%d+)$')
    if not saved then return redis.error_reply('ERR invalid feature snapshot') end
    if saved ~= fingerprint then return {'conflict'} end
    return {'duplicate', tonumber(count5), tonumber(count1), tonumber(prior)}
end

local state = redis.call('HMGET', account_key, 'watermark', 'amount', 'sequence')
local size = redis.call('ZCARD', history_key)
local watermark = tonumber(state[1])
local running_amount = tonumber(state[2])
local sequence = tonumber(state[3])
if (watermark == nil and size > 0) or
   (watermark ~= nil and (size == 0 or running_amount == nil or sequence == nil)) then
    return redis.error_reply('ERR incomplete feature history')
end
if watermark and timestamp < watermark then return {'late'} end

local lower1 = string.format('%.0f', timestamp - 3600000)
local expired_count = redis.call('ZCOUNT', history_key, '-inf', lower1)
local count1 = size - expired_count
if count1 >= capacity then return {'capacity'} end
local lower5 = '(' .. string.format('%.0f', timestamp - 300000)
local count5 = redis.call('ZCOUNT', history_key, lower5, '+inf')
local prior = running_amount or 0
if expired_count > 0 then
    for _, entry in ipairs(redis.call('ZRANGEBYSCORE', history_key, '-inf', lower1)) do
        prior = prior - tonumber(string.match(entry, '^(%d+):'))
    end
    redis.call('ZREMRANGEBYSCORE', history_key, '-inf', lower1)
end

local next_sequence = string.format('%.0f', (sequence or 0) + 1)
local entry = ARGV[2] .. ':' .. next_sequence
redis.call('ZADD', history_key, ARGV[1], entry)
redis.call('HSET', account_key,
    'watermark', ARGV[1], 'amount', string.format('%.0f', prior + amount),
    'sequence', next_sequence)
redis.call('EXPIRE', account_key, retention)
redis.call('EXPIRE', history_key, retention)
local snapshot = string.format('%s:%d:%d:%.0f', fingerprint, count5, count1, prior)
redis.call('SET', retry_key, snapshot, 'EX', retention)
return {'new', count5, count1, prior}
"""


_COMMIT_DECISION = """
local decision_key, retry_key = KEYS[1], KEYS[2]
local fingerprint, decision, retention = ARGV[1], ARGV[2], ARGV[3]
local existing = redis.call('GET', decision_key)
if existing then
    if string.sub(existing, 1, 64) ~= fingerprint then return {'conflict'} end
    return {'decided', string.sub(existing, 66)}
end
local snapshot = redis.call('GET', retry_key)
if snapshot and string.sub(snapshot, 1, 64) ~= fingerprint then return {'conflict'} end
redis.call('SET', decision_key, fingerprint .. ':' .. decision, 'EX', retention)
return {'new'}
"""


class RedisFeatureStore:
    """Shared primary-backed ledger with atomic snapshots and account-scoped retries."""

    def __init__(
        self,
        url: str,
        *,
        timeout_seconds: float = 0.1,
        max_events: int = DEFAULT_MAX_EVENTS,
        retention_seconds: int = DEFAULT_RETENTION_SECONDS,
    ) -> None:
        _validate_limits(max_events, retention_seconds)
        if not 0 < timeout_seconds <= 5:
            raise ValueError("timeout_seconds must be positive and at most five seconds")
        self._max_events = max_events
        self._retention = retention_seconds
        self._client = Redis.from_url(
            url,
            socket_connect_timeout=timeout_seconds,
            socket_timeout=timeout_seconds,
            retry=Retry(NoBackoff(), 0),
            decode_responses=False,
        )
        self._script = self._client.register_script(_OBSERVE)
        self._commit = self._client.register_script(_COMMIT_DECISION)

    def close(self) -> None:
        self._client.close()

    def ping(self) -> bool:
        return bool(self._client.ping())

    @staticmethod
    def _event_keys(event: Transaction) -> tuple[str, str, str, str]:
        slot = f"{{{event.region}:{event.account_id}}}"
        prefix = f"fraud:features:v{FEATURE_SCHEMA_VERSION}:{slot}"
        return (
            f"{prefix}:history",
            f"{prefix}:state",
            f"{prefix}:retry:{event.transaction_id}",
            f"{prefix}:decision:{event.transaction_id}",
        )

    @staticmethod
    def _fingerprint(event: Transaction) -> str:
        return sha256(event.model_dump_json().encode()).hexdigest()

    def observe(self, event: Transaction) -> FeatureObservation:
        result = self._observe(event, "features")
        assert isinstance(result, FeatureObservation)
        return result

    def begin_scoring(
        self, event: Transaction, *, ingest: bool
    ) -> FeatureObservation | Decision | None:
        return self._observe(event, "ingest" if ingest else "lookup")

    def _observe(self, event: Transaction, mode: str) -> FeatureObservation | Decision | None:
        result = self._script(
            keys=self._event_keys(event),
            args=(
                event.occurred_at_ms,
                event.amount_usd_minor,
                self._fingerprint(event),
                self._max_events,
                self._retention,
                mode,
            ),
        )
        status = result[0]
        if status == b"late":
            raise LateEvent
        if status == b"conflict":
            raise EventConflict
        if status == b"capacity":
            raise StateCapacityExceeded
        if status == b"decided":
            return Decision.model_validate_json(result[1]).model_copy(update={"duplicate": True})
        if status == b"absent":
            return None
        _, count_5m, count_1h, prior_amount = result
        return FeatureObservation(
            _derive(event, count_5m, count_1h, prior_amount),
            duplicate=status == b"duplicate",
        )

    def commit_decision(self, event: Transaction, decision: Decision) -> Decision:
        _, _, retry_key, decision_key = self._event_keys(event)
        result = self._commit(
            keys=(decision_key, retry_key),
            args=(self._fingerprint(event), decision.model_dump_json(), self._retention),
        )
        if result[0] == b"conflict":
            raise EventConflict
        if result[0] == b"decided":
            return Decision.model_validate_json(result[1]).model_copy(update={"duplicate": True})
        return decision
