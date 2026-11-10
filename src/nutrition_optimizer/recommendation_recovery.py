"""Durable, bounded recovery of generation conflicts, separate from delivery."""
from dataclasses import dataclass
from datetime import date, datetime, timezone


def recovery_instant_microseconds(value: datetime | str) -> int:
    """Compare recovery authority as exact UTC microseconds, never floats.

    Accept the existing ISO timestamp records without rewriting them. Normalize
    offsets before subtraction, including Detroit's repeated DST hour.
    """
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('recovery instant must be timezone-aware')
    delta = value.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


RECOVERY_SCHEMA = '''CREATE TABLE IF NOT EXISTS scheduled_recommendation_recoveries (
    service_date TEXT NOT NULL,
    meal_slot TEXT NOT NULL CHECK(meal_slot IN ('breakfast','lunch','brunch','dinner')),
    meal_id INTEGER NOT NULL CHECK(meal_id IN (1,2,3)),
    first_failed_at TEXT NOT NULL,
    retry_until TEXT NOT NULL,
    last_failed_at TEXT NOT NULL,
    conflict_count INTEGER NOT NULL CHECK(conflict_count > 0),
    status TEXT NOT NULL CHECK(status IN ('pending','prepared','exhausted','superseded')),
    reason TEXT NOT NULL,
    PRIMARY KEY(service_date, meal_slot)
)'''


@dataclass(frozen=True)
class ScheduledRecommendationRecovery:
    service_date: date
    meal_slot: str
    meal_id: int
    first_failed_at: datetime
    retry_until: datetime
    last_failed_at: datetime
    conflict_count: int
    status: str
    reason: str
