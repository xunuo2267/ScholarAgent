"""Transactional project-wide showcase allocations; reservations are never refunds."""
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
import sqlite3
from uuid import uuid4


PROJECT_CAP_CNY = Decimal('200')


def _amount(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError('invalid_project_budget')
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError('invalid_project_budget') from None
    if not amount.is_finite() or amount < 0 or amount > PROJECT_CAP_CNY or (positive and not amount):
        raise ValueError('invalid_project_budget')
    return amount


def reserve_project_budget(path, cost, prior_spend):
    """Atomically reserve a run cap before APIs; keep it after failures/interruption.

    prior_spend covers project spending outside this ledger and is a high-water
    mark, not a subtraction from prior run caps. No reset or refund API exists.
    A newly reported larger historical spend is retained even if this allocation
    must be rejected, preventing a subsequent smaller report from reopening funds.
    """
    cap, reported_prior = _amount(cost, positive=True), _amount(prior_spend)
    path = Path(path)
    # Do not silently abandon allocations written by the earlier JSONL prototype.
    legacy = path.with_suffix('.jsonl')
    if legacy != path and legacy.exists() and legacy.stat().st_size:
        raise ValueError('legacy_budget_ledger_requires_review')
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        connection.execute('PRAGMA busy_timeout=10000')
        connection.execute('BEGIN IMMEDIATE')
        connection.execute('''CREATE TABLE IF NOT EXISTS showcase_budget_metadata (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), prior_spend_cny TEXT NOT NULL)''')
        connection.execute('''CREATE TABLE IF NOT EXISTS showcase_allocations (
            run_id TEXT PRIMARY KEY, allocated_cap_cny TEXT NOT NULL,
            prior_spend_cny TEXT NOT NULL, utc TEXT NOT NULL)''')
        stored = connection.execute('SELECT prior_spend_cny FROM showcase_budget_metadata WHERE singleton=1').fetchone()
        rows = connection.execute('SELECT allocated_cap_cny, prior_spend_cny FROM showcase_allocations').fetchall()
        try:
            prior = max([reported_prior, Decimal(stored[0]) if stored else Decimal(0),
                         *[Decimal(row[1]) for row in rows]])
            committed = [Decimal(row[0]) for row in rows]
            if not prior.is_finite() or not 0 <= prior <= PROJECT_CAP_CNY:
                raise ValueError('invalid_budget_ledger')
            if any(not value.is_finite() or not 0 < value <= PROJECT_CAP_CNY for value in committed):
                raise ValueError('invalid_budget_ledger')
        except (InvalidOperation, TypeError):
            raise ValueError('invalid_budget_ledger') from None
        connection.execute('''INSERT INTO showcase_budget_metadata VALUES (1, ?)
            ON CONFLICT(singleton) DO UPDATE SET prior_spend_cny=excluded.prior_spend_cny''', (str(prior),))
        # Keep tiny positive caps rather than rounding them away near the ceiling.
        with localcontext() as arithmetic:
            arithmetic.prec = max(28, 10 - min(value.as_tuple().exponent for value in [prior, cap, *committed]))
            remaining = PROJECT_CAP_CNY - prior - sum(committed, Decimal(0))
            exceeds = cap > remaining
            remaining_after = remaining - cap
        if exceeds:
            # Preserve the high-water mark but do not create an allocation for this attempt.
            connection.commit()
            raise ValueError('project_200_cny_budget')
        row = {'run_id': uuid4().hex, 'allocated_cap_cny': float(cap), 'prior_spend_cny': float(prior),
               'remaining_cny': float(remaining_after),
               'utc': datetime.now(timezone.utc).isoformat(), 'allocation_is_not_provider_bill': True}
        connection.execute('INSERT INTO showcase_allocations VALUES (?, ?, ?, ?)',
                           (row['run_id'], str(cap), str(prior), row['utc']))
        connection.commit()
        return row
    finally:
        if connection.in_transaction:
            connection.rollback()
        connection.close()
