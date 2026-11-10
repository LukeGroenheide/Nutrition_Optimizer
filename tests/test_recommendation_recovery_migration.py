"""Recovery metadata migrates atomically; authority and binding formats stay put."""
import sqlite3
import unittest
from unittest.mock import patch
from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog, NutritionCatalogError
from tests.test_catalog_generation import GenerationFixture


class RecoveryMigrationTests(GenerationFixture, unittest.TestCase):
    def old_v23(self):
        self.catalog.close()
        with sqlite3.connect(self.path) as connection:
            connection.execute('DROP TABLE scheduled_recommendation_recoveries')
            connection.execute('PRAGMA user_version = 23')
        with sqlite3.connect(self.path) as connection:
            return tuple(connection.iterdump())

    def test_v23_adds_only_empty_recovery_state(self):
        before = self.old_v23()
        with OfficialNutritionCatalog(self.path) as catalog:
            self.assertEqual(catalog._connection.execute('PRAGMA user_version').fetchone()[0], 24)
            self.assertEqual(catalog._connection.execute('SELECT count(*) FROM scheduled_recommendation_recoveries').fetchone()[0], 0)
        with sqlite3.connect(self.path) as connection:
            connection.execute('DROP TABLE scheduled_recommendation_recoveries')
            connection.execute('PRAGMA user_version = 23')
            self.assertEqual(tuple(connection.iterdump()), before)

    def test_late_failure_restores_entire_v23_state(self):
        before = self.old_v23()
        connect = sqlite3.connect
        class Fault(sqlite3.Connection):
            def execute(self, sql, parameters=(), /):
                if sql.strip() == 'PRAGMA user_version = 24':
                    raise sqlite3.OperationalError('injected late migration failure')
                return super().execute(sql, parameters)
        with patch('sqlite3.connect', side_effect=lambda *a, **kw: connect(*a, **dict(kw, factory=Fault))):
            with self.assertRaises(NutritionCatalogError):
                OfficialNutritionCatalog(self.path)
        with sqlite3.connect(self.path) as connection:
            self.assertEqual(tuple(connection.iterdump()), before)
            self.assertEqual(connection.execute('PRAGMA user_version').fetchone()[0], 23)
            self.assertEqual(connection.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertFalse(connection.execute('PRAGMA foreign_key_check').fetchall())
