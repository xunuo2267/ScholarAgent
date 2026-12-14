"""Local transactional project-cap tests, with no model/API requests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scholaragent.showcase_budget import reserve_project_budget


class ShowcaseBudgetTests(unittest.TestCase):
    def setUp(self):
        blocker = patch('socket.socket.connect', side_effect=AssertionError('offline budget test'))
        blocker.start()
        self.addCleanup(blocker.stop)
        root = Path(__file__).resolve().parents[1] / 'logs'
        root.mkdir(exist_ok=True)
        folder = TemporaryDirectory(prefix='synthetic_budget_', dir=root)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'budget.sqlite'

    def test_reservations_survive_caller_failure_and_prior_never_decreases(self):
        first = reserve_project_budget(self.path, 20, 150)
        self.assertEqual(first['remaining_cny'], 30)
        self.assertTrue(first['allocation_is_not_provider_bill'])
        self.assertEqual(len(first['run_id']), 32)
        self.assertTrue(first['utc'].endswith('+00:00'))
        # No completion/refund call follows: the first process could have died here.
        second = reserve_project_budget(self.path, 30, 0)
        self.assertEqual(second['prior_spend_cny'], 150)
        self.assertEqual(second['remaining_cny'], 0)
        self.assertNotEqual(second['run_id'], first['run_id'])
        with self.assertRaisesRegex(ValueError, 'project_200_cny_budget'):
            reserve_project_budget(self.path, 0.01, 0)

    def test_parallel_allocations_cannot_overspend_project_cap(self):
        def allocate(_):
            try:
                return reserve_project_budget(self.path, 25, 100)
            except ValueError as exc:
                self.assertEqual(str(exc), 'project_200_cny_budget')
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(allocate, range(8)))
        accepted = [row for row in results if row]
        self.assertEqual(len(accepted), 4)
        self.assertEqual(len({row['run_id'] for row in accepted}), 4)
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute('SELECT allocated_cap_cny, prior_spend_cny FROM showcase_allocations').fetchall()
        self.assertEqual(sum(Decimal(row[0]) for row in rows) + max(Decimal(row[1]) for row in rows), Decimal(200))

    def test_new_higher_prior_is_retained_even_when_reservation_is_denied(self):
        reserve_project_budget(self.path, 40, 0)
        with self.assertRaisesRegex(ValueError, 'project_200_cny_budget'):
            reserve_project_budget(self.path, 1, 160)
        with self.assertRaisesRegex(ValueError, 'project_200_cny_budget'):
            reserve_project_budget(self.path, 1, 0)
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM showcase_allocations').fetchone()[0], 1)

    def test_decimal_boundary_has_no_floating_point_overallocation(self):
        reserve_project_budget(self.path, 0.1, 199.7)
        last = reserve_project_budget(self.path, 0.2, 0)
        self.assertEqual(last['remaining_cny'], 0)
        with self.assertRaisesRegex(ValueError, 'project_200_cny_budget'):
            reserve_project_budget(self.path, Decimal('0.00000000000000000001'), 0)
        tiny_path = self.path.with_name('tiny.sqlite')
        reserve_project_budget(tiny_path, 199.9, 0)
        reserve_project_budget(tiny_path, 1e-100, 0)
        with self.assertRaisesRegex(ValueError, 'project_200_cny_budget'):
            reserve_project_budget(tiny_path, 0.1, 0)

    def test_nan_infinity_negative_and_non_numeric_input_rejected_before_file_creation(self):
        for cost, prior in [(float('nan'), 0), (1, float('nan')), (float('inf'), 0),
                            (1, float('-inf')), (0, 0), (-1, 0), (1, -1), (201, 0),
                            (1, 201), (True, 0), ('1', 0)]:
            with self.subTest(cost=cost, prior=prior), self.assertRaisesRegex(ValueError, 'invalid_project_budget'):
                reserve_project_budget(self.path, cost, prior)
        self.assertFalse(self.path.exists())

    def test_existing_legacy_ledger_cannot_be_silently_reset(self):
        self.path.with_suffix('.jsonl').write_text('{"allocated_cap_cny": 10}\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'legacy_budget_ledger_requires_review'):
            reserve_project_budget(self.path, 1, 0)
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()
