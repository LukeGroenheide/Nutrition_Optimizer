"""Release rehearsal: real Git, real v24 SQLite, disposable state; no real services/network."""
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ops import release as r
from ops.release_probe import inspect_database
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog


class RehearsalHost(r.Host):
    def __init__(self, site):
        super().__init__(site)
        self.active = dict.fromkeys(r.UNITS, 'inactive')
        self.active.update(dict.fromkeys(r.TIMERS + (r.WEBHOOK,), 'active'))
        self.events = []
        self.fail = None
        self.queued = False
        self.test_runs = 0

    def git(self, *args):
        return r.run(['git', '-c', 'core.hooksPath=/dev/null', *args], cwd=self.root)

    def export(self, kind, destination, ref):
        if kind == 'archive':
            self.git('archive', '--format=tar', '--output=' + str(destination), ref)
        else:
            self.git('bundle', 'create', str(destination), ref)

    def guard(self):
        r.require(r.digest(self.site['environment']) == self.site['environment_sha256'], 'environment drift')
        r.environment(self.site['environment'])

    def independent_storage(self, path, database):
        # Rehearsal verifies both copies, without claiming separate-device durability.
        pass

    def prepare_scratch(self, directory):
        pass

    def unit(self, name):
        return dict(ActiveState=self.active[name])

    def control(self, action, *names):
        for name in names:
            self.events.append((action, name))
            self.active[name] = 'active' if action == 'start' else 'inactive'
            if self.fail == ('start', name) and action == 'start':
                raise r.Stop('injected startup failure after service may have started')

    def wait_webhook(self):
        pass

    def wait_jobs(self):
        pass

    def quiescent(self):
        r.require(all(value == 'inactive' for value in self.active.values()), 'not stopped')

    def queue(self):
        r.require(not self.queued, 'queued inbound messages')

    def sandbox(self, source, action, database=None, writable=None):
        self.events.append((action, str(database)))
        if action == 'test':
            self.test_runs += 1
            return ''
        if action == 'migrate':
            live = database == Path(self.site['database'])
            if self.fail == 'migration':
                # Simulate a candidate with a newer schema/reader. Rehearse the
                # same committed result that the live migration leaves behind.
                result = json.dumps(inspect_database(database))
                with sqlite3.connect(database) as db:
                    db.execute('CREATE TABLE release_added (id INTEGER PRIMARY KEY)')
                    db.execute('PRAGMA user_version=25')
                if live:
                    raise KeyboardInterrupt()
                return result
            if self.fail == 'rehearsal':
                raise r.Stop('injected scratch migration failure')
            with OfficialNutritionCatalog(database):
                pass
        return json.dumps(inspect_database(database))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='nutrition-release-test-')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        checkout = root / 'checkout'
        checkout.mkdir()
        self.state = root / 'release'
        self.state.mkdir()
        copies = root / 'independent-copy'
        copies.mkdir()
        self.db = root / 'database.sqlite3'
        with OfficialNutritionCatalog(self.db):
            pass
        self.before = r.database_state(self.db)
        self.cursor = root / 'cursor.json'
        self.cursor.write_text('{"rowid":334}')
        env = root / 'protected.env'
        lines = ['NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD=TEST_ONLY',
                 'NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID=offline']
        for name in ('SEMANTIC_REPORT_PILOT', 'REPORT_CONFIRMATION', 'SEMANTIC_CONTINUATION'):
            lines += [f'NUTRITION_OPTIMIZER_{name}_ENABLED=true', f'NUTRITION_OPTIMIZER_{name}_CHAT_GUID=offline']
        env.write_text('\n'.join(lines))
        self.site = dict(checkout=str(checkout), state=str(self.state), database=str(self.db),
                         environment=str(env), environment_sha256=r.digest(env),
                         cursor=str(self.cursor), backup_root=str(copies), user='unused')
        self.host = RehearsalHost(self.site)
        self.host.git('init', '-b', 'main')
        self.host.git('config', 'user.email', 'offline@example.invalid')
        self.host.git('config', 'user.name', 'Offline rehearsal')
        (checkout / 'app.txt').write_text('original')
        self.host.git('add', '.')
        self.host.git('commit', '-m', 'original')
        self.base = self.host.git('rev-parse', 'HEAD')
        (checkout / 'app.txt').write_text('candidate')
        self.host.git('add', '.')
        self.host.git('commit', '-m', 'candidate')
        self.sha = self.host.git('rev-parse', 'HEAD')
        self.host.git('reset', '--hard', self.base)
        self.release = r.Release(self.site, self.host)

    def contained_original(self):
        with patch.object(self.host,'wait_jobs',side_effect=[r.Stop('injected drain failure'),None]):
            with self.assertRaisesRegex(r.Stop,'drain failure'):
                self.deploy()
        self.assertEqual(self.receipt()['phase'],'quiescing')
        self.assertFalse(self.receipt()['exposed'])
        self.assertEqual(self.receipt()['containment'],'stopped')
        self.release.recover()
        self.assertEqual(self.receipt()['phase'],'restored')
        self.stopped()

    def test_deploy_from_verified_stopped_recovery_never_starts_old_source(self):
        self.contained_original()
        original=self.host.control
        def control(action,*names):
            if action=='start':self.assertEqual(self.host.git('rev-parse','HEAD'),self.sha)
            return original(action,*names)
        with patch.object(self.host,'control',side_effect=control):self.deploy()
        self.assertEqual(self.receipt()['phase'],'complete')
        self.assertTrue(self.receipt()['started_from_stopped_recovery'])
        self.assertEqual(r.database_state(self.db),self.before)

    def test_stopped_deployment_requires_recorded_recovery(self):
        self.host.active.update(dict.fromkeys(r.UNITS,'inactive'))
        with self.assertRaisesRegex(r.Stop,'ordinary deployment'):self.deploy()
        self.assertEqual(self.host.git('rev-parse','HEAD'),self.base)

    def test_stopped_recovery_rejects_partially_started_runtime(self):
        self.contained_original();self.host.active[r.WEBHOOK]='active'
        with self.assertRaisesRegex(r.Stop,'not stopped'):self.deploy()
        self.assertEqual(self.host.git('rev-parse','HEAD'),self.base)

    def test_stopped_recovery_declined_approval_leaves_source_and_services_stopped(self):
        self.contained_original()
        with self.assertRaisesRegex(r.Stop,'authorization declined'):
            self.release.deploy(self.sha,lambda:False)
        self.stopped();self.assertEqual(self.host.git('rev-parse','HEAD'),self.base)
        self.assertEqual(self.receipt()['phase'],'restored')

    def deploy(self):
        return self.release.deploy(self.sha, lambda: True)

    def receipt(self):
        return json.loads(self.release.current.read_text())

    def stopped(self):
        self.assertTrue(all(value == 'inactive' for value in self.host.active.values()))

    def test_success_and_idempotent_repeat_preserve_state_and_order(self):
        self.deploy()
        self.assertEqual(self.receipt()['phase'], 'complete')
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.sha)
        self.assertEqual(r.database_state(self.db), self.before)
        self.assertEqual(r.cursor_value(self.cursor), 334)
        starts = [x for x in self.host.events if x[0] == 'start']
        self.assertEqual(starts, [('start', r.TIMERS[0]), ('start', r.WEBHOOK), ('start', r.TIMERS[1])])
        count = len(self.host.events)
        self.deploy()
        self.assertFalse(any(x[0] == 'start' for x in self.host.events[count:]))
        self.assertEqual(self.host.test_runs, 1)
        directory, _ = self.release.verify_backup(self.receipt())
        self.assertEqual((Path(self.site['backup_root']) / self.receipt()['id'] / 'database.sqlite3').read_bytes(),
                         (directory / 'database.sqlite3').read_bytes())

    def test_preflight_never_stops_or_writes_database_and_reuses_tests(self):
        self.release.preflight(self.sha)
        self.release.preflight(self.sha)
        self.assertEqual(self.host.test_runs, 1)
        self.assertFalse(self.release.current.exists())
        self.assertFalse(any(x[0] == 'stop' for x in self.host.events))
        self.assertEqual(r.database_state(self.db), self.before)

    def test_invalid_candidate(self):
        with self.assertRaises(r.Stop):
            self.release.preflight('main')
        self.assertFalse(self.host.events)

    def test_dirty_checkout(self):
        (self.host.root / 'app.txt').write_text('uncommitted')
        with self.assertRaisesRegex(r.Stop, 'dirty'):
            self.deploy()
        self.assertFalse(self.host.events)

    def test_configuration_drift(self):
        Path(self.site['environment']).write_text('SECRET=never print this')
        with self.assertRaisesRegex(r.Stop, '^environment drift$'):
            self.deploy()
        self.assertFalse(self.host.events)

    def test_disabled_confirmation_and_mismatched_chat(self):
        path = Path(self.site['environment'])
        original = path.read_text()
        for text in (original.replace('CONFIRMATION_ENABLED=true', 'CONFIRMATION_ENABLED=false'),
                     original.replace('CONFIRMATION_CHAT_GUID=offline', 'CONFIRMATION_CHAT_GUID=wrong')):
            path.write_text(text)
            with self.assertRaises(r.Stop):
                r.environment(path)

    def test_dependency_change_requires_escalation(self):
        (self.host.root / 'pyproject.toml').write_text('dependency change')
        self.host.git('add', '.')
        self.host.git('commit', '-m', 'dependency change')
        self.sha = self.host.git('rev-parse', 'HEAD')
        self.host.git('reset', '--hard', self.base)
        with self.assertRaisesRegex(r.Stop, 'separate reviewed release'):
            self.deploy()

    def test_queue_blocks_before_stop(self):
        self.host.queued = True
        with self.assertRaisesRegex(r.Stop, 'queued inbound'):
            self.deploy()
        self.assertFalse(any(x[0] == 'stop' for x in self.host.events))

    def test_queue_arriving_after_quiescence_is_not_replayed(self):
        control = self.host.control
        def queue_on_stop(action, *names):
            control(action, *names)
            if action == 'stop' and r.WEBHOOK in names:
                self.host.queued = True
        self.host.control = queue_on_stop
        with self.assertRaisesRegex(r.Stop, 'queued inbound'):
            self.deploy()
        self.stopped()
        self.assertEqual(r.cursor_value(self.cursor), 334)
        self.assertFalse(self.receipt()['exposed'])

    def test_backup_failure_preserves_original_and_leaves_stopped(self):
        with patch.object(r, 'backup', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.deploy()
        self.stopped()
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.base)
        self.assertEqual(r.database_state(self.db), self.before)
        self.release.recover()
        self.assertEqual(self.receipt()['phase'], 'restored')

    def test_scratch_migration_failure_never_installs_source(self):
        self.host.fail = 'rehearsal'
        with self.assertRaises(r.Stop):
            self.deploy()
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.base)
        self.stopped()
        self.release.recover()
        self.assertEqual(r.database_state(self.db), self.before)

    def test_interrupted_live_migration_restore_and_new_attempt(self):
        self.host.fail = 'migration'
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        self.stopped()
        self.assertEqual(self.receipt()['phase'], 'installing')
        self.assertEqual(r.database_state(self.db)['schema'], 25)
        with self.assertRaisesRegex(r.Stop, 'unfinished'):
            self.deploy()
        self.release.recover()
        self.release.recover()  # An already-restored attempt is harmless.
        self.assertEqual(r.database_state(self.db), self.before)
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.base)
        self.assertTrue(list((self.state / self.receipt()['id']).glob('abandoned-*')))
        self.host.fail = None
        # Explicit original-service resumption after recovery, not an automatic side effect.
        self.host.active.update(dict.fromkeys(r.TIMERS + (r.WEBHOOK,), 'active'))
        self.deploy()
        self.assertEqual(self.receipt()['phase'], 'complete')

    def test_startup_failure_stops_all_and_forbids_restore(self):
        for name in (r.TIMERS[0], r.WEBHOOK, r.TIMERS[1]):
            with self.subTest(name=name):
                self.setUp()
                self.host.fail = ('start', name)
                with self.assertRaises(r.Stop):
                    self.deploy()
                self.stopped()
                self.assertTrue(self.receipt()['exposed'])
                with self.assertRaisesRegex(r.Stop, 'external exposure'):
                    self.release.recover()

    def test_recovery_rejects_unexpected_rows_in_migration_added_table(self):
        self.host.fail = 'migration'
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        with sqlite3.connect(self.db) as db:
            db.execute('INSERT INTO release_added VALUES (42)')
        changed = r.database_state(self.db)
        with self.assertRaisesRegex(r.Stop, 'unrecognized database state'):
            self.release.recover()
        self.assertEqual(r.database_state(self.db), changed)
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.sha)
        self.assertEqual(self.receipt()['phase'], 'installing')
        self.stopped()

    def test_recovery_rolls_back_rehearsed_seed_data_and_can_retry_restore(self):
        sandbox = self.host.sandbox
        def seeded(source, action, database=None, writable=None):
            result = sandbox(source, action, database, writable)
            if action == 'migrate':
                # Seed rows are a legitimate migration effect, not an automatic
                # reason to refuse rollback of every nonempty new table.
                with sqlite3.connect(database) as db:
                    db.execute('CREATE TABLE release_seed (id INTEGER PRIMARY KEY)')
                    db.execute('INSERT INTO release_seed VALUES (7)')
                if database == self.db:
                    raise KeyboardInterrupt()
            return result
        self.host.sandbox = seeded
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        self.assertEqual(self.receipt()['migration_expected'], r.database_state(self.db))
        for sql in ('UPDATE release_seed SET id=8', 'DELETE FROM release_seed'):
            with self.subTest(sql=sql):
                with sqlite3.connect(self.db) as db:
                    db.execute(sql)
                changed = r.database_state(self.db)
                with self.assertRaisesRegex(r.Stop, 'unrecognized database state'):
                    self.release.recover()
                self.assertEqual(r.database_state(self.db), changed)
                with sqlite3.connect(self.db) as db:
                    db.execute('DELETE FROM release_seed')
                    db.execute('INSERT INTO release_seed VALUES (7)')
        # Simulate interruption after SQLite restoration, before Git reset.
        git = self.host.git
        def fail_reset(*args):
            if args[:2] == ('reset', '--hard'):
                raise KeyboardInterrupt()
            return git(*args)
        self.host.git = fail_reset
        with self.assertRaises(KeyboardInterrupt):
            self.release.recover()
        self.assertEqual(self.receipt()['phase'], 'restoring')
        self.assertEqual(r.database_state(self.db), self.before)
        self.host.git = git
        self.release.recover()
        self.assertEqual(self.receipt()['phase'], 'restored')
        self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.base)
        self.stopped()

    def test_recovery_preserves_unexpected_sqlite_prefix_rows_in_wal(self):
        sandbox = self.host.sandbox
        def migration(source, action, database=None, writable=None):
            result = sandbox(source, action, database, writable)
            if action == 'migrate':
                with sqlite3.connect(database) as db:
                    db.execute('CREATE TABLE sqliteXevents (id INTEGER PRIMARY KEY)')
                if database == self.db:
                    raise KeyboardInterrupt()
            return result
        self.host.sandbox = migration
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        with closing(sqlite3.connect(self.db)) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA wal_autocheckpoint=0')
            db.execute('INSERT INTO sqliteXevents VALUES (42)')
            db.commit()
            self.assertGreater(Path(str(self.db) + '-wal').stat().st_size, 0)
            with self.assertRaisesRegex(r.Stop, 'unrecognized database state'):
                self.release.recover()
            self.assertEqual(db.execute('SELECT * FROM sqliteXevents').fetchall(), [(42,)])
            self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.sha)
            self.assertEqual(self.receipt()['phase'], 'installing')
            self.stopped()
            # Remove only our probe write, returning to the rehearsed state.
            db.execute('DELETE FROM sqliteXevents')
            db.commit()
            self.release.recover()
            self.release.recover()
            self.assertEqual(r.database_state(self.db), self.before)
            self.assertEqual(self.host.git('rev-parse', 'HEAD'), self.base)
            self.stopped()

    def test_fingerprint_includes_sqlite_like_names_and_sequence(self):
        names = ('sqlite', 'sqliteXevents', 'SQLiteYevents', 'sqlite%events')
        with sqlite3.connect(self.db) as db:
            for name in names:
                db.execute(f'CREATE TABLE "{name}" (id INTEGER)')
            db.execute('CREATE TABLE sequence_probe (id INTEGER PRIMARY KEY AUTOINCREMENT)')
            db.execute('INSERT INTO sequence_probe DEFAULT VALUES')
            db.execute('ANALYZE')
        before = r.database_state(self.db)
        self.assertIn('sqlite_sequence', before['rows'])
        self.assertNotIn('sqlite_stat1', before['rows'])
        for name in names:
            with self.subTest(name=name):
                with sqlite3.connect(self.db) as db:
                    db.execute(f'INSERT INTO "{name}" VALUES (42)')
                after = r.database_state(self.db)
                self.assertIn(name, before['rows'])
                self.assertNotEqual(before['rows'][name], after['rows'][name])

    def test_recovery_refuses_ambiguous_partial_migration_and_schema_drift(self):
        self.host.fail = 'migration'
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        # Even empty unknown schema and version-only drift must not silently
        # authorize a restore. Original tables are unchanged in both cases.
        for sql, undo in (
            ('CREATE TABLE unexpected (id INTEGER)', 'DROP TABLE unexpected'),
            ('PRAGMA user_version=26', 'PRAGMA user_version=25'),
            ('DROP TABLE release_added', 'CREATE TABLE release_added (id INTEGER PRIMARY KEY)'),
        ):
            with self.subTest(sql=sql):
                with sqlite3.connect(self.db) as db:
                    db.execute(sql)
                changed = r.database_state(self.db)
                with self.assertRaisesRegex(r.Stop, 'unrecognized database state'):
                    self.release.recover()
                self.assertEqual(r.database_state(self.db), changed)
                with sqlite3.connect(self.db) as db:
                    db.execute(undo)
        self.release.recover()
        self.assertEqual(r.database_state(self.db), self.before)

    def test_legacy_receipt_without_expected_state_only_restores_backup_state(self):
        self.host.fail = 'migration'
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        state = self.receipt()
        del state['migration_expected']
        self.release.save(state, state['phase'])
        with self.assertRaisesRegex(r.Stop, 'unrecognized database state'):
            self.release.recover()
        with sqlite3.connect(self.db) as db:
            db.execute('DROP TABLE release_added')
            db.execute('PRAGMA user_version=24')
        self.release.recover()
        self.assertEqual(self.receipt()['phase'], 'restored')

    def test_rehearsal_result_is_durable_before_source_installation(self):
        git = self.host.git
        def interrupt_merge(*args):
            if args[:2] == ('merge', '--ff-only'):
                self.assertEqual(self.receipt()['migration_expected'], self.before)
                raise KeyboardInterrupt()
            return git(*args)
        self.host.git = interrupt_merge
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        self.release.recover()
        self.assertEqual(self.receipt()['phase'], 'restored')

    def test_restore_refuses_cursor_drift_and_corrupt_backup(self):
        self.host.fail = 'migration'
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        self.cursor.write_text('{"rowid":335}')
        with self.assertRaisesRegex(r.Stop, 'cursor changed'):
            self.release.recover()
        self.cursor.write_text('{"rowid":334}')
        directory, _ = self.release.verify_backup(self.receipt())
        (directory / 'database.sqlite3').write_bytes(b'corrupt')
        with self.assertRaisesRegex(r.Stop, 'backup object changed'):
            self.release.recover()

    def test_staged_source_tampering_invalidates_evidence(self):
        source = self.release.preflight(self.sha)
        (source / 'app.txt').write_text('tampered')
        with self.assertRaisesRegex(r.Stop, 'staged source drift'):
            self.deploy()

    def test_refresh_partial_success_requires_new_complete_publication(self):
        before = dict(refresh=dict(id=46, status='complete', scopes={}))
        after = dict(refresh=dict(id=47, status='complete', scopes={'published':17, 'unpublished':4}))
        self.assertEqual(r.refresh_outcome(before, after, True), 'committed_with_missing_upstream_meals')
        for bad in (before, {'refresh':None},
                    {'refresh':dict(id=48, status='in_progress', scopes={})},
                    {'refresh':dict(id=48, status='complete', scopes={'failed':1})},
                    {'refresh':dict(id=48, status='complete', scopes={'published':21})}):
            with self.assertRaises(r.Stop):
                r.refresh_outcome(before, bad, True)

    def test_successful_additive_migration(self):
        sandbox = self.host.sandbox
        def additive(source, action, database=None, writable=None):
            result = sandbox(source, action, database, writable)
            if action == 'migrate':
                with sqlite3.connect(database) as db:
                    db.execute('CREATE TABLE release_additive (id INTEGER PRIMARY KEY)')
            return result
        self.host.sandbox = additive
        self.deploy()
        self.assertIn('release_additive', r.database_state(self.db)['rows'])
        r.preserve(self.before, r.database_state(self.db))

    def test_provider_query_is_read_only_and_never_advances_cursor(self):
        from io import BytesIO
        class Response(BytesIO):
            def __enter__(self): return self
            def __exit__(self, *_): self.close()
        env = r.environment(self.site['environment'])
        with patch.object(r.urllib.request, 'build_opener') as opener:
            opener.return_value.open.return_value = Response(b'{"data":[]}')
            r.queue_empty(env, 334)
            request = opener.return_value.open.call_args.args[0]
            self.assertIn('/api/v1/message/query?', request.full_url)
            self.assertNotIn('/message/text', request.full_url)
            self.assertEqual(json.loads(request.data)['where'][0]['args']['after_rowid'], 334)
            opener.return_value.open.return_value = Response(b'{"data":[{"originalROWID":335}]}')
            with self.assertRaisesRegex(r.Stop, 'queued inbound'):
                r.queue_empty(env, 334)
        self.assertEqual(r.cursor_value(self.cursor), 334)

    def test_declined_authorization_has_no_service_effect(self):
        with self.assertRaisesRegex(r.Stop, 'declined'):
            self.release.deploy(self.sha, lambda: False)
        self.assertFalse(any(x[0] in ('start', 'stop') for x in self.host.events))
        self.assertFalse(self.release.current.exists())

    def test_interruption_at_exposure_checkpoint_never_allows_restore(self):
        save = self.release.save
        def interrupt(state, phase):
            save(state, phase)
            if phase == 'activating':
                raise KeyboardInterrupt()
        self.release.save = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.deploy()
        self.assertTrue(self.receipt()['exposed'])
        self.stopped()
        with self.assertRaisesRegex(r.Stop, 'external exposure'):
            self.release.recover()

    def test_systemd_check_boundary_is_credential_free_and_service_user(self):
        site = dict(self.site, runtime='/isolated/runtime')
        host = r.Host(site)
        with patch.object(r, 'run', return_value='{}') as run:
            host.sandbox(Path('/isolated/source'), 'migrate', Path('/isolated/state/db'), writable=True)
        command = run.call_args.args[0]
        for setting in ('PrivateNetwork=yes', 'ProtectHome=tmpfs', 'ProtectSystem=strict',
                        'NoNewPrivileges=yes', 'User=unused', 'BindPaths=/isolated/state',
                        'InaccessiblePaths=-/etc/nutrition-optimizer -/root'):
            self.assertIn(setting, command)
        self.assertFalse(any('TEST_ONLY' in argument for argument in command))
        self.assertIn('/isolated/state/db', command)
        self.assertIn('log', run.call_args.kwargs)

    def test_git_export_resolves_privilege_dropper_with_restricted_path(self):
        host=r.Host(self.site)
        from types import SimpleNamespace
        def launch(command,**kwargs):
            # Export deliberately lacks /usr/sbin in PATH; root's privilege
            # dropper must still resolve, for both archives and recovery bundles.
            self.assertEqual(kwargs['env']['PATH'],'/usr/bin:/bin')
            self.assertIsNotNone(shutil.which(command[0],path=kwargs['env']['PATH']))
            self.assertEqual(command[1:5],['-u',self.site['user'],'--','git'])
            self.assertNotIn('NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD',kwargs['env'])
            kwargs['stdout'].write(b'fixture export')
            return SimpleNamespace(returncode=0)
        for kind in ('archive','bundle'):
            destination=self.state/('restricted-'+kind)
            with patch.object(r.subprocess,'run',side_effect=launch):
                host.export(kind,destination,'HEAD')
            self.assertEqual(destination.read_bytes(),b'fixture export')

    def test_unit_retains_empty_applicable_systemd_properties(self):
        host=r.Host(self.site)
        def output(command,**kwargs):
            text='LoadState=loaded\nDropInPaths=\nNeedDaemonReload=no\n'
            # Empty arrays can be omitted even with --all on real systemd.
            return text
        with patch.object(r,'run',side_effect=output):
            actual=host.unit('nutrition-menu-refresh.service')
        self.assertEqual(actual['EnvironmentFiles'],'')
        self.assertEqual(actual['DropInPaths'],'')
        self.assertEqual(actual['NeedDaemonReload'],'no')
        with patch.object(r,'run',return_value='LoadState=loaded\nEnvironmentFiles=/expected/file (ignore_errors=no)'):
            actual=host.unit('nutrition-webhook.service')
        self.assertEqual(actual['EnvironmentFiles'],'/expected/file (ignore_errors=no)')
        with patch.object(r,'run',side_effect=output):
            self.assertNotIn('EnvironmentFiles',host.unit('nutrition-menu-refresh.timer'))

    def test_systemd_command_identity_ignores_invocation_timestamps(self):
        host = r.Host(self.site)
        output = ('LoadState=loaded\nExecStart={ path=/bin/python ; argv[]=/bin/python -m app ; '
                  'ignore_errors=no ; start_time=[today] ; pid=123 }')
        with patch.object(r, 'run', return_value=output):
            command = host.unit(r.WEBHOOK)['ExecStart']
        self.assertNotIn('today', command)
        self.assertIn('argv[]=/bin/python -m app', command)

    def test_online_backup_includes_uncheckpointed_wal(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA wal_autocheckpoint=0')
            db.execute('CREATE TABLE wal_evidence (value TEXT)')
            db.execute("INSERT INTO wal_evidence VALUES ('committed in WAL')")
            db.commit()
            self.assertTrue(Path(str(self.db) + '-wal').stat().st_size > 0)
            target = self.state / 'wal-backup.sqlite3'
            r.backup(self.db, target)
            with sqlite3.connect(target) as copy:
                self.assertEqual(copy.execute('SELECT value FROM wal_evidence').fetchone()[0], 'committed in WAL')

    def test_pending_and_uncertain_deliveries_fail_closed(self):
        # Minimal SQL fixtures exercise each guard without constructing unrelated food plans.
        path = self.state / 'unsafe.sqlite3'
        with sqlite3.connect(path) as db:
            for table in ('scheduled_recommendation_dispatches', 'immediate_meal_request_dispatches', 'meal_recommendation_replacements'):
                db.execute(f'CREATE TABLE {table} (status TEXT)')
            db.execute('CREATE TABLE meal_report_continuation_admissions (id TEXT)')
            db.execute('CREATE TABLE meal_report_proposals (status TEXT, delivery_state TEXT)')
            db.execute('CREATE TABLE shake_intake (reminder_claimed_at TEXT, reminder_delivered_at TEXT)')
            db.commit()
            r.safe_state(path)
            for owner in ('daily_summary_dispatches','dinner_shake_followups','meal_resolution_prompts'):
                db.execute(f'CREATE TABLE {owner} (status TEXT)')
                db.execute(f"INSERT INTO {owner} VALUES ('sending')")
                db.commit()
                with self.assertRaisesRegex(r.Stop,'uncertain'):
                    r.safe_state(path)
                db.execute(f"UPDATE {owner} SET status='delivered'")
                db.commit()
                r.safe_state(path)
            for table in ('scheduled_recommendation_dispatches', 'immediate_meal_request_dispatches', 'meal_recommendation_replacements'):
                for state in ('pending_delivery', 'sending'):
                    db.execute(f'INSERT INTO {table} VALUES (?)', (state,))
                    db.commit()
                    with self.assertRaisesRegex(r.Stop, 'outbound'):
                        r.safe_state(path)
                    db.execute(f'DELETE FROM {table}')
                    db.commit()
            for state in ('pending', 'uncertain'):
                db.execute("INSERT INTO meal_report_proposals VALUES ('awaiting_confirmation', ?)", (state,))
                db.commit()
                with self.assertRaisesRegex(r.Stop, 'proposal'):
                    r.safe_state(path)
                db.execute('DELETE FROM meal_report_proposals')
                db.commit()


if __name__ == '__main__':
    unittest.main()
