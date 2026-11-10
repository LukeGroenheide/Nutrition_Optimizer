"""Explicit publication coverage, separate from historical nutrition authority.

A published scope is a validated provider menu, not an assertion about everything
physically served. Empty data is unpublished, never evidence of closure.
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import sqlite3


@dataclass(frozen=True, slots=True)
class MealCatalogGeneration:
    """Selection token whose occurrence IDs pin exact nutrition snapshots.

    Its durable representation is the existing meal_plan_availability refresh
    ID and membership. No new serialized plan/binding format is needed.
    """

    service_date: date
    meal_period_id: int
    provider: str
    refresh_id: int
    occurrence_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.service_date, date) or isinstance(self.service_date, datetime):
            raise ValueError('generation requires a service date')
        if type(self.meal_period_id) is not int or self.meal_period_id not in (1, 2, 3):
            raise ValueError('generation requires a known meal')
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError('generation requires a provider')
        if type(self.refresh_id) is not int or self.refresh_id <= 0:
            raise ValueError('generation requires a refresh identity')
        if (not isinstance(self.occurrence_ids, tuple) or not self.occurrence_ids
            or any(type(value) is not int or value <= 0 for value in self.occurrence_ids)
            or tuple(sorted(set(self.occurrence_ids))) != self.occurrence_ids):
            raise ValueError('generation requires sorted distinct occurrence identities')


@dataclass(frozen=True, slots=True)
class MealScope:
    service_date: date
    meal_period_id: int
    state: str
    detail_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.service_date, date) or isinstance(self.service_date, datetime):
            raise ValueError('coverage requires a service date')
        if type(self.meal_period_id) is not int or self.meal_period_id not in (1, 2, 3):
            raise ValueError('coverage requires a known meal')
        if self.state not in ('published', 'unpublished', 'failed'):
            raise ValueError('invalid coverage state')
        if self.state == 'published' and self.detail_code is not None:
            raise ValueError('published coverage cannot carry an error')
        if self.state != 'published' and (not isinstance(self.detail_code, str) or not self.detail_code):
            raise ValueError('non-published coverage requires a reason')


@dataclass(frozen=True, slots=True)
class MealCoverage:
    state: str
    refresh_id: int | None
    observed_at: str | None
    detail_code: str | None
    cached_refresh_id: int | None

    @property
    def stale(self) -> bool:
        return self.state != 'published' and self.cached_refresh_id is not None


def migrate_meal_coverage(connection: sqlite3.Connection) -> None:
    connection.execute('''CREATE TABLE IF NOT EXISTS fd_meal_coverage (
        refresh_id INTEGER NOT NULL REFERENCES fd_refresh_runs(refresh_id),
        service_date TEXT NOT NULL CHECK(length(service_date)=10),
        meal_period_id INTEGER NOT NULL CHECK(meal_period_id IN (1,2,3)),
        state TEXT NOT NULL CHECK(state IN ('published','unpublished','failed')),
        detail_code TEXT,
        PRIMARY KEY(refresh_id,service_date,meal_period_id),
        CHECK((state='published' AND detail_code IS NULL) OR
              (state!='published' AND detail_code IS NOT NULL AND length(detail_code)>0)))''')
    connection.execute('''CREATE INDEX IF NOT EXISTS fd_meal_coverage_scope_idx
        ON fd_meal_coverage(service_date,meal_period_id,refresh_id DESC)''')
    # Legacy complete runs claimed the whole date range. Preserve their IDs and
    # all existing records; materialize their exact membership scope additively.
    backfill_legacy_coverage(connection)
    for operation in ('UPDATE', 'DELETE'):
        connection.execute(f'''CREATE TRIGGER IF NOT EXISTS retain_meal_coverage_{operation.lower()}
            BEFORE {operation} ON fd_meal_coverage BEGIN
            SELECT RAISE(ABORT,'meal coverage observations are immutable'); END''')
    connection.execute('''CREATE TRIGGER IF NOT EXISTS validate_meal_coverage
        BEFORE INSERT ON fd_meal_coverage BEGIN
        SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM fd_refresh_runs r
            WHERE r.refresh_id=NEW.refresh_id AND r.status='complete'
            AND NEW.service_date BETWEEN r.requested_start_date AND r.requested_end_date)
            THEN RAISE(ABORT,'coverage requires a completed scoped refresh') END;
        SELECT CASE WHEN (NEW.state='published') != EXISTS(
            SELECT 1 FROM fd_refresh_occurrences m JOIN fd_menu_occurrences o
            ON o.occurrence_id=m.occurrence_id JOIN fd_refresh_runs r ON r.refresh_id=m.refresh_id
            WHERE m.refresh_id=NEW.refresh_id AND o.service_date=NEW.service_date
            AND o.meal_period_id=CAST(NEW.meal_period_id AS TEXT) AND o.provider=r.provider)
            THEN RAISE(ABORT,'publication coverage does not match membership') END;
        END''')


def backfill_legacy_coverage(connection: sqlite3.Connection) -> None:
    """Only for migration/import of reference data from pre-v23 complete runs."""
    runs = connection.execute('''
        SELECT refresh_id, requested_start_date, requested_end_date
        FROM fd_refresh_runs WHERE status='complete' ORDER BY refresh_id
    ''').fetchall()
    for refresh_id, start, end in runs:
        if connection.execute(
            'SELECT 1 FROM fd_meal_coverage WHERE refresh_id=? LIMIT 1', (refresh_id,)
        ).fetchone():
            continue
        day = date.fromisoformat(start)
        while day <= date.fromisoformat(end):
            for meal in (1, 2, 3):
                found = connection.execute('''SELECT 1 FROM fd_refresh_occurrences m
                    JOIN fd_menu_occurrences o ON o.occurrence_id=m.occurrence_id
                    WHERE m.refresh_id=? AND o.service_date=? AND o.meal_period_id=? LIMIT 1''',
                    (refresh_id, day.isoformat(), str(meal))).fetchone()
                connection.execute(
                    'INSERT INTO fd_meal_coverage VALUES (?,?,?,?,?)',
                    (refresh_id, day.isoformat(), meal,
                     'published' if found else 'unpublished',
                     None if found else 'legacy_no_publication'),
                )
            day += timedelta(days=1)


def coverage(
    connection: sqlite3.Connection,
    service_date: date | str,
    meal_period_id: int,
    provider: str = 'FDMealPlanner',
    *,
    as_of: str | None = None,
) -> MealCoverage:
    params = [provider, service_date.isoformat() if isinstance(service_date, date) else service_date,
              meal_period_id]
    cutoff = '' if as_of is None else ' AND r.observed_at<=?'
    if as_of is not None:
        params.append(datetime.fromisoformat(as_of).astimezone(timezone.utc).isoformat(timespec='microseconds'))
    base = ''' FROM fd_meal_coverage c JOIN fd_refresh_runs r ON r.refresh_id=c.refresh_id
        WHERE r.provider=? AND c.service_date=? AND c.meal_period_id=? AND r.status='complete' ''' + cutoff
    order = ' ORDER BY r.observed_at DESC,r.refresh_id DESC LIMIT 1'
    latest = connection.execute(
        'SELECT c.state,c.refresh_id,r.observed_at,c.detail_code' + base + order, params
    ).fetchone()
    cached = connection.execute(
        'SELECT c.refresh_id' + base + " AND c.state='published'" + order, params
    ).fetchone()
    if latest is None:
        return MealCoverage('unpublished', None, None, 'never_observed', None)
    return MealCoverage(latest[0], latest[1], latest[2], latest[3], cached[0] if cached else None)


# A missing/failed latest observation must suppress stale membership, rather than
# searching backwards until any old published menu happens to be found.
CURRENT_SCOPE_SQL = '''JOIN fd_meal_coverage AS coverage
    ON coverage.refresh_id=membership.refresh_id AND coverage.service_date=o.service_date
    AND coverage.meal_period_id=CAST(o.meal_period_id AS INTEGER)
    WHERE coverage.state='published' AND coverage.refresh_id=(
        SELECT latest.refresh_id FROM fd_meal_coverage latest
        JOIN fd_refresh_runs lr ON lr.refresh_id=latest.refresh_id
        WHERE lr.provider=o.provider AND latest.service_date=o.service_date
          AND latest.meal_period_id=CAST(o.meal_period_id AS INTEGER) AND lr.status='complete'
        ORDER BY lr.observed_at DESC,lr.refresh_id DESC LIMIT 1)'''
