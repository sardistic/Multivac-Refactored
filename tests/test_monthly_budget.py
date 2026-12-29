import asyncio
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from services import usage_costs as costs


class MonthlyBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = patch.multiple(costs, DB_PATH=str(Path(tmp.name) / "usage.db"),
                                  METRICS_PATH="", REPORT_TZ=timezone.utc)
        settings.start()
        self.addCleanup(settings.stop)
        clock = patch.object(costs, "datetime", wraps=datetime)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.date(15)

    def date(self, day, month=12):
        self.clock.now.return_value = datetime(2026, month, day, tzinfo=timezone.utc)

    def test_existing_spend_and_protected_reserves(self):
        costs.record("gpt", {}, 9, label="chat")
        costs.record("image", {}, 20, label="image_edit")
        costs.record("veo", {}, 10, label="video_generation")
        self.assertEqual(costs.monthly_budget()["available"], dict(core=10, image=5, video=4))
        self.date(29)
        self.assertEqual(costs.monthly_budget()["available"]["video"], 5)
        with self.assertRaises(costs.BudgetExceeded):
            with costs.reserve_spend("video", 5.01):
                self.fail("provider would have been invoked")

    def test_settlement_is_not_double_counted(self):
        with costs.reserve_spend("image", .5):
            self.assertEqual(costs.monthly_budget()["held"], .5)
            costs.record("image", {}, .25, label="image_generation")
            self.assertEqual(costs.monthly_budget()["held"], 0)
        self.assertEqual(costs.monthly_budget()["remaining"], 49.75)

    def test_timeout_and_unpriced_calls_hold_until_rollover(self):
        self.date(30, 11)
        with self.assertRaises(TimeoutError):
            with costs.reserve_spend():
                raise TimeoutError
        with costs.reserve_spend():
            costs.record("unknown", {}, 0)
        self.assertEqual(costs.monthly_budget()["held"], 2)
        self.date(1)
        self.assertEqual(costs.monthly_budget()["remaining"], 50)

    def test_parallel_admission_and_global_stop(self):
        costs.record("image", {}, 21, label="image_generation")
        costs.record("chat", {}, 28, label="chat")

        def attempt(_):
            try:
                with costs.reserve_spend("video", .5):
                    return True
            except costs.BudgetExceeded:
                return False

        with ThreadPoolExecutor(max_workers=6) as workers:
            self.assertEqual(sum(workers.map(attempt, range(10))), 2)
        for category in ("core", "image", "video"):
            with self.assertRaises(costs.BudgetExceeded):
                with costs.reserve_spend(category, .001):
                    self.fail("over budget")

    def test_rejected_request_releases_hold(self):
        error = RuntimeError()
        error.status_code = 400
        with self.assertRaises(RuntimeError):
            with costs.reserve_spend():
                raise error
        self.assertEqual(costs.monthly_budget()["held"], 0)

    def test_no_openai_dispatch_when_exhausted_or_ledger_unavailable(self):
        from providers import openai_messages

        costs.record("gpt", {}, 50, label="chat")
        with patch.object(openai_messages, "get_openai_client") as client:
            with self.assertRaises(costs.BudgetExceeded):
                asyncio.run(openai_messages._responses_create(model="gpt-5"))
            with patch.object(costs, "_conn_rw", side_effect=sqlite3.OperationalError):
                with self.assertRaises(sqlite3.OperationalError):
                    asyncio.run(openai_messages._responses_create(model="gpt-5"))
            client.assert_not_called()
