#!/usr/bin/python3 -I
"""Bounded application releases. See docs/releases.md before installing this tool."""
from contextlib import closing
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import uuid

TIMERS = ('nutrition-menu-refresh.timer', 'nutrition-recommendation-scheduler.timer')
WEBHOOK = 'nutrition-webhook.service'
JOBS = ('nutrition-menu-refresh.service', 'nutrition-recommendation-scheduler.service')
UNITS = TIMERS + (WEBHOOK,) + JOBS
PROPERTIES = ('LoadState', 'ActiveState', 'SubState', 'MainPID', 'ControlPID',
              'ControlGroup', 'FragmentPath', 'DropInPaths', 'NeedDaemonReload',
              'User', 'WorkingDirectory', 'Environment', 'EnvironmentFiles', 'ExecStart', 'NRestarts', 'InvocationID')


class Stop(RuntimeError):
    """A safe, public diagnostic; never put private command output here."""


def require(condition, message):
    if not condition:
        raise Stop(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.release-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(command, *, cwd=None, env=None, log=None):
    result = subprocess.run([str(x) for x in command], cwd=cwd, env=env or {
        'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LANG': 'C.UTF-8',
        'GIT_OPTIONAL_LOCKS': '0', 'PYTHONDONTWRITEBYTECODE': '1'},
        capture_output=True, text=True, timeout=900)
    if log:
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(result.stdout + result.stderr)
    require(result.returncode == 0, f'{Path(command[0]).name} failed; ' +
            (f'inspect private log {log}' if log else 'no private output logged'))
    return result.stdout.strip()



def connect_database(path, *, readonly=True):
    """Open/prime WAL coordination files as the database owner, even under sudo."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'database must be an existing regular file')
    for suffix in ('-wal', '-shm', '-journal'):
        require(not Path(str(path) + suffix).is_symlink(), 'database sidecar is symlinked')
    original_uid = os.geteuid()
    connection = None
    try:
        if original_uid == 0:
            os.seteuid(path.stat().st_uid)
        connection = sqlite3.connect(path.resolve().as_uri() + ('?mode=ro' if readonly else '?mode=rw'), uri=True)
        connection.execute('PRAGMA schema_version').fetchone()
        return connection
    except BaseException:
        if connection is not None:
            connection.close()
        raise
    finally:
        if original_uid == 0:
            os.seteuid(original_uid)


def database_state(path):
    # mode=ro, NOT immutable: includes committed WAL pages.
    with closing(connect_database(path)) as db:
        db.execute('BEGIN')
        require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'database integrity failed')
        require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'foreign keys failed')
        rows = {}
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND (name NOT GLOB 'sqlite_*' OR name='sqlite_sequence')"):
            quoted = '"' + table.replace('"', '""') + '"'
            values = sorted(db.execute('SELECT * FROM ' + quoted).fetchall(), key=repr)
            rows[table] = hashlib.sha256(repr(values).encode()).hexdigest()
        ddl = list(db.execute('SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name'))
        return dict(schema=db.execute('PRAGMA user_version').fetchone()[0], rows=rows,
                    ddl=[list(x) for x in ddl])


def preserve(before, after):
    require(all(after['rows'].get(k) == v for k, v in before['rows'].items()),
            'migration changed existing rows; dedicated migration review required')
    require(all(x in after['ddl'] for x in before['ddl']),
            'migration changed existing schema; dedicated migration review required')


def backup(source, destination):
    source, destination = Path(source), Path(destination)
    require(not destination.exists(), 'backup destination already exists')
    with closing(connect_database(source)) as src:
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)
    os.chmod(destination, 0o600)
    with destination.open('rb') as stream:
        os.fsync(stream.fileno())
    sync_dir(destination.parent)
    require(database_state(source) == database_state(destination), 'backup comparison failed')


def safe_state(path):
    with closing(connect_database(path)) as db:
        for table in ('scheduled_recommendation_dispatches', 'immediate_meal_request_dispatches',
                      'meal_recommendation_replacements'):
            require(db.execute(f"SELECT count(*) FROM {table} WHERE status IN ('pending_delivery','sending')").fetchone()[0] == 0,
                    'pending or uncertain outbound delivery; reconcile before release')
        tables={row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ('daily_summary_dispatches','dinner_shake_followups','meal_resolution_prompts'):
            if table in tables:
                require(db.execute(f"SELECT count(*) FROM {table} WHERE status='sending'").fetchone()[0] == 0,
                        'uncertain '+table+' delivery; reconcile before release')
        require(db.execute("SELECT count(*) FROM shake_intake WHERE reminder_claimed_at IS NOT NULL AND reminder_delivered_at IS NULL").fetchone()[0] == 0,
                'uncertain shake reminder; reconcile before release')
        require(db.execute('SELECT count(*) FROM meal_report_continuation_admissions').fetchone()[0] == 0,
                'semantic work remains admitted; wait or reconcile')
        require(db.execute("SELECT count(*) FROM meal_report_proposals WHERE status='awaiting_confirmation' AND delivery_state != 'sent'").fetchone()[0] == 0,
                'pending or uncertain proposal presentation; reconcile before release')


def environment(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        require('=' in line, 'unsupported environment syntax')
        key, value = line.split('=', 1)
        require(re.fullmatch('[A-Z][A-Z0-9_]*', key) and key not in result,
                'invalid or duplicate environment key')
        parts = shlex.split(value, comments=False)
        require(len(parts) <= 1 and '\\' not in value, 'unsupported environment quoting')
        result[key] = parts[0] if parts else ''
    for name in ('SEMANTIC_REPORT_PILOT', 'REPORT_CONFIRMATION', 'SEMANTIC_CONTINUATION'):
        require(result.get('NUTRITION_OPTIMIZER_' + name + '_ENABLED', '').lower() == 'true',
                'required confirmation/semantic gate is disabled')
    chats = [result.get('NUTRITION_OPTIMIZER_' + key + '_CHAT_GUID') for key in
             ('BLUEBUBBLES', 'SEMANTIC_REPORT_PILOT', 'REPORT_CONFIRMATION', 'SEMANTIC_CONTINUATION')]
    require(all(chats) and len(set(chats)) == 1 and not any(x in chats[0] for x in '*?,\r\n'),
            'chat gates must name the same exact chat')
    require(result.get('NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD'), 'missing transport credential')
    require(not result.get('NUTRITION_OPTIMIZER_BLUEBUBBLES_CURSOR_PATH') and not result.get('XDG_STATE_HOME'),
            'alternate cursor path requires site review')
    return result


def cursor_value(path):
    value = json.loads(Path(path).read_text()).get('rowid')
    require(type(value) is int and value >= 0, 'missing or invalid cursor; never initialize during release')
    return value


def queue_empty(env, cursor):
    # This is the ONLY network call in this controller: read-only provider history.
    url = env.get('NUTRITION_OPTIMIZER_BLUEBUBBLES_URL', 'http://127.0.0.1:1234')
    parsed = urllib.parse.urlsplit(url)
    require(parsed.scheme in ('http', 'https') and not parsed.query and not parsed.fragment,
            'invalid provider URL')
    body = dict(limit=1, offset=0, sort='ASC', with_=['chat'])
    body['with'] = body.pop('with_')
    body['where'] = [dict(statement='message.ROWID > :after_rowid AND message.is_from_me = :is_from_me',
                          args=dict(after_rowid=cursor, is_from_me=0))]
    url = url.rstrip('/') + '/api/v1/message/query?' + urllib.parse.urlencode(
        {'password': env['NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD']})
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        # Refuse redirects so credentials cannot be redirected to another host.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        with urllib.request.build_opener(NoRedirect).open(request, timeout=15) as response:
            payload = json.load(response)
    except Exception:
        raise Stop('provider history unavailable; no cursor changes made') from None
    require(isinstance(payload, dict) and isinstance(payload.get('data'), list), 'invalid provider history')
    require(payload['data'] == [], 'queued inbound messages; drain normally before maintenance')


def tree_digest(root):
    h = hashlib.sha256()
    for path in sorted(Path(root).rglob('*')):
        if '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        if path.is_file():
            h.update(str(path.relative_to(root)).encode() + b'\0')
            h.update(digest(path).encode())
    return h.hexdigest()


def refresh_outcome(before, after, failed):
    """A service exit 2 alone cannot distinguish missing upstream meals from failure."""
    latest = after.get('refresh')
    if failed:
        prior = (before or {}).get('refresh')
        require(latest and latest['status'] == 'complete'
                and (not prior or latest['id'] > prior['id']),
                'menu refresh failed without a new complete publication')
        require(not latest['scopes'].get('failed', 0), 'menu refresh has failed meal scopes')
        require(latest['scopes'].get('unpublished', 0) > 0,
                'menu refresh failed for an unexplained reason')
        return 'committed_with_missing_upstream_meals'
    return 'no_refresh_failure'


class Host:
    """All host effects are here; rehearsal substitutes only service/provider boundaries."""
    def __init__(self, site):
        self.site = site
        self.root = Path(site['checkout'])
        self.user = site['user']

    def git(self, *args):
        return run(['runuser', '-u', self.user, '--', 'git', '-c', 'core.hooksPath=/dev/null', *args], cwd=self.root)

    def export(self, kind, destination, ref):
        command = (['archive', '--format=tar', ref] if kind == 'archive'
                   else ['bundle', 'create', '-', ref])
        with destination.open('xb') as stream:
            result = subprocess.run(['/usr/sbin/runuser', '-u', self.user, '--', 'git', '-c',
                                     'core.hooksPath=/dev/null', *command], cwd=self.root,
                                    stdout=stream, stderr=subprocess.DEVNULL, timeout=120,
                                    env={'PATH': '/usr/bin:/bin', 'GIT_OPTIONAL_LOCKS': '0'})
            require(result.returncode == 0, 'Git export failed')
            stream.flush()
            os.fsync(stream.fileno())

    def verify_bundle(self, path):
        run(['git', '-c', 'safe.directory=' + str(self.root), 'bundle', 'verify', path], cwd=self.root)

    def prepare_scratch(self, directory):
        owner = pwd.getpwnam(self.user)
        os.chown(directory, owner.pw_uid, owner.pw_gid)
        for path in directory.iterdir():
            os.chown(path, owner.pw_uid, owner.pw_gid)

    def independent_storage(self, path, database):
        require(not path.is_symlink() and path.stat().st_uid == 0 and path.stat().st_mode & 0o077 == 0,
                'independent backup directory must be root owned and private')
        require(path.stat().st_dev != database.stat().st_dev,
                'backup root must be on independent mounted storage')

    def unit(self, name):
        output = run(['systemctl', 'show', name, '--all', '--no-pager', *['--property=' + p for p in PROPERTIES]])
        result = dict(line.split('=', 1) for line in output.splitlines())
        require(result.get('LoadState') == 'loaded', 'missing unit: ' + name)
        # Empty EnvironmentFiles arrays emit no line, including with --all.
        # Only services have this property; preserve nonempty values verbatim.
        if name.endswith('.service'):
            result.setdefault('EnvironmentFiles', '')
        if 'ExecStart' in result:
            result['ExecStart'] = re.split(r';\s*start_time=', result['ExecStart'])[0].strip()
        return result

    def control(self, action, *names):
        run(['systemctl', action, *names])

    def idle(self, name):
        state = self.unit(name)
        if state['ActiveState'] not in ('inactive', 'failed') or any(state.get(x, '0') != '0' for x in ('MainPID', 'ControlPID')):
            return False
        group = state.get('ControlGroup')
        return not group or not any(p.read_text().strip() for p in (Path('/sys/fs/cgroup') / group.lstrip('/')).rglob('cgroup.procs'))

    def wait_jobs(self):
        deadline = time.monotonic() + 180
        while not all(self.idle(n) for n in JOBS):
            require(time.monotonic() < deadline, 'oneshot still active; timers stopped, do not kill or replay it')
            time.sleep(1)

    def wait_webhook(self):
        first = self.unit(WEBHOOK)
        for _ in range(3):
            time.sleep(1)
            current = self.unit(WEBHOOK)
            require(current['ActiveState'] == 'active' and current['MainPID'] == first['MainPID']
                    and current['NRestarts'] == first['NRestarts'], 'webhook startup unstable')

    def quiescent(self):
        require(all(self.idle(n) for n in UNITS), 'application units not fully stopped')
        # Administrative application processes are outside systemd ownership.
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            require(b'nutrition_optimizer.' not in data, 'unmanaged application process remains')

    def guard(self):
        require(digest(self.site['environment']) == self.site['environment_sha256'], 'environment drift; review site baseline')
        for name in ('environment', 'cursor', 'database'):
            path = Path(self.site[name])
            require(path.is_file() and not path.is_symlink(), 'site file missing or symlinked: ' + name)
        env = environment(self.site['environment'])
        require(tree_digest(self.site['runtime']) == self.site['runtime_sha256'], 'runtime drift; separate dependency release required')
        for name, expected in self.site['units'].items():
            actual = self.unit(name)
            require(actual['NeedDaemonReload'] == 'no' and actual['DropInPaths'] == '', 'unit reload/drop-in drift')
            require(digest(actual['FragmentPath']) == expected['sha256'], 'unit file drift')
            require({k: actual[k] for k in expected['effective']} == expected['effective'], 'effective unit drift')
        return env

    def queue(self):
        queue_empty(environment(self.site['environment']), cursor_value(self.site['cursor']))

    def sandbox(self, source, action, database=None, writable=None):
        # Standard systemd containment, one maintained invocation; no copied root or probe framework.
        command = ['systemd-run', '--quiet', '--wait', '--pipe', '--collect',
                   '--unit=nutrition-release-check-' + uuid.uuid4().hex,
                   '-p', 'User=' + self.user, '-p', 'ProtectSystem=strict',
                   '-p', 'ProtectHome=tmpfs', '-p', 'PrivateTmp=yes', '-p', 'PrivateNetwork=yes',
                   '-p', 'NoNewPrivileges=yes', '-p', 'PrivateDevices=yes', '-p', 'RuntimeMaxSec=600',
                   '-p', 'ProtectKernelTunables=yes', '-p', 'ProtectControlGroups=yes',
                   '-p', 'RestrictSUIDSGID=yes', '-p', 'CapabilityBoundingSet=',
                   '-p', 'WorkingDirectory=' + str(source),
                   '-p', 'BindReadOnlyPaths=' + str(source) + ' ' + self.site['runtime'],
                   '-p', 'InaccessiblePaths=-/etc/nutrition-optimizer -/root']
        if database:
            command += ['-p', ('BindPaths=' if writable else 'BindReadOnlyPaths=') + str(database.parent)]
        command += ['/usr/bin/env', '-i', 'HOME=/tmp', 'PATH=/usr/bin:/bin',
                    'PYTHONDONTWRITEBYTECODE=1', 'PYTHONPATH=' + str(source / 'src') + ':' + str(source),
                    str(Path(self.site['runtime']) / 'bin/python'), '-B', str(source / 'ops/release_probe.py'), action]
        if database:
            command.append(str(database))
        log = Path(self.site['state']) / ('check-' + action + '-' + uuid.uuid4().hex + '.log')
        return run(command, log=log)

    def health(self, source):
        for name in TIMERS + (WEBHOOK,):
            require(self.unit(name)['ActiveState'] == 'active', 'service startup failed: ' + name)
        self.wait_jobs()
        safe_state(self.site['database'])
        # Exit 2 from refresh is ambiguous: use persisted per-meal publication evidence.
        require(self.unit(JOBS[1])['ActiveState'] != 'failed', 'scheduler failed after activation')
        return json.loads(self.sandbox(source, 'inspect', Path(self.site['database'])))


class Release:
    def __init__(self, site, host):
        self.site, self.host = site, host
        self.root = Path(site['state'])
        self.db = Path(site['database'])
        self.current = self.root / 'current.json'

    def save(self, state, phase):
        state['phase'] = phase
        state['updated_at'] = time.time()
        write_json(self.current, state)
        write_json(self.root / state['id'] / 'receipt.json', state)

    def clean(self):
        require(self.host.git('status', '--porcelain', '--untracked-files=all') == '', 'checkout is dirty')

    def preflight(self, sha):
        require(re.fullmatch('[0-9a-f]{40}', sha), 'use a full immutable commit SHA')
        self.clean()
        self.host.guard()
        self.host.independent_storage(Path(self.site['backup_root']), self.db)
        required = self.db.stat().st_size * 4 + 16 * 1024 * 1024
        for path in (self.root, Path(self.site['backup_root'])):
            require(shutil.disk_usage(path).free > required, 'insufficient backup/rehearsal space')
        require(self.host.git('rev-parse', sha + '^{commit}') == sha, 'candidate missing')
        self.host.git('merge-base', '--is-ancestor', 'HEAD', sha)
        require(self.host.git('diff', 'HEAD', sha, '--', 'pyproject.toml', 'systemd') == '',
                'dependency or unit change requires a separate reviewed release')
        stage = self.root / ('candidate-' + sha)
        if not stage.exists():
            with tempfile.TemporaryDirectory(prefix='.stage-', dir=self.root) as temporary:
                temporary = Path(temporary)
                archive = temporary / 'source.tar'
                extracted = temporary / 'source'
                extracted.mkdir(mode=0o755)
                self.host.export('archive', archive, sha)
                with tarfile.open(archive) as tar:
                    require(all(x.isfile() or x.isdir() for x in tar.getmembers()), 'candidate links/devices are unsupported')
                    tar.extractall(extracted, filter='data')
                os.rename(extracted, stage)
                sync_dir(self.root)
        # Check even cached stage against a fresh Git archive, not just its name.
        expected = self.host.git('ls-tree', '-r', sha).splitlines()
        actual = {str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()}
        require(actual == {line.split('\t')[1] for line in expected}, 'staged file inventory drift')
        for line in expected:
            metadata, name = line.split('\t')
            require(self.host.git('hash-object', str(stage / name)) == metadata.split()[2], 'staged source drift')
        key = hashlib.sha256(json.dumps(self.site, sort_keys=True).encode()).hexdigest()
        tested = self.root / ('tested-' + sha + '-' + key + '.json')
        if not tested.exists():
            self.host.sandbox(stage, 'test')
            write_json(tested, dict(candidate=sha, baseline=key, tested_at=time.time()))
        database_state(self.db)
        safe_state(self.db)
        self.host.queue()
        return stage

    def verify_backup(self, state):
        directory = self.root / state['id'] / 'backup'
        manifest = json.loads((directory / 'manifest.json').read_text())
        require(digest(directory / 'manifest.json') == state['backup_manifest'], 'backup manifest changed')
        for name, value in manifest['files'].items():
            require(digest(directory / name) == value, 'backup object changed')
        require(database_state(directory / 'database.sqlite3') == manifest['database'], 'backup database changed')
        return directory, manifest

    def make_backup(self, state):
        directory = self.root / state['id'] / 'backup'
        directory.mkdir(mode=0o700)
        backup(self.db, directory / 'database.sqlite3')
        for name in ('cursor', 'environment'):
            shutil.copyfile(self.site[name], directory / name)
            os.chmod(directory / name, 0o600)
        self.host.export('bundle', directory / 'source.bundle', '--all')
        self.host.verify_bundle(directory / 'source.bundle')
        write_json(directory / 'site.json', self.site)
        manifest = dict(database=database_state(self.db), files={p.name: digest(p) for p in directory.iterdir()},
                        uid=self.db.stat().st_uid, gid=self.db.stat().st_gid, mode=stat.S_IMODE(self.db.stat().st_mode))
        write_json(directory / 'manifest.json', manifest)
        for path in directory.iterdir():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        sync_dir(directory)
        external = Path(self.site['backup_root']) / state['id']
        self.host.independent_storage(external.parent, self.db)
        shutil.copytree(directory, external)
        for path in directory.iterdir():
            require(digest(path) == digest(external / path.name), 'independent backup verification failed')
            with (external / path.name).open('rb') as stream:
                os.fsync(stream.fileno())
        sync_dir(external)
        sync_dir(external.parent)
        state['backup_manifest'] = digest(directory / 'manifest.json')
        state['cursor_sha256'] = digest(self.site['cursor'])
        self.save(state, 'backed_up')

    def stable(self, state):
        self.host.guard()
        self.host.quiescent()
        self.clean()
        require(digest(self.site['cursor']) == state['cursor_sha256'], 'cursor changed; no rewind allowed')
        safe_state(self.db)
        self.host.queue()

    def deploy(self, sha, approve):
        prior = None
        if self.current.exists():
            prior = json.loads(self.current.read_text())
            if prior['phase'] == 'complete' and prior['candidate'] == sha:
                require(self.host.git('rev-parse', 'HEAD') == sha, 'completed source drift')
                self.clean()
                self.host.guard()
                report = self.host.health(self.root / ('candidate-' + sha))
                report['last_release_refresh_outcome'] = prior['health']['refresh_outcome']
                report['menu_unit_state'] = self.host.unit(JOBS[0])['ActiveState']
                return report
            require(prior['phase'] in ('complete', 'restored'),
                    'unfinished release: use status, then recover (before exposure); never rerun migrations blindly')
        source = self.preflight(sha)
        running = all(self.host.unit(n)['ActiveState']=='active' for n in TIMERS+(WEBHOOK,))
        stopped_recovery = bool(not running and prior and prior['phase']=='restored' and prior.get('containment')=='stopped'
                                and prior.get('exposed') is False)
        if stopped_recovery:
            require(self.host.git('rev-parse','HEAD')==prior['base'], 'restored source drift')
            self.host.quiescent()
        else:
            require(running, 'ordinary deployment requires running webhook and timers')
        require(approve(), 'maintenance authorization declined')
        state = dict(id=time.strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8],
                     candidate=sha, base=self.host.git('rev-parse', 'HEAD'), exposed=False,
                     started_from_stopped_recovery=stopped_recovery)
        (self.root / state['id']).mkdir(mode=0o711)
        self.save(state, 'quiescing')  # Write intent BEFORE any service mutation.
        try:
            self.host.control('stop', *TIMERS)
            self.host.wait_jobs()
            safe_state(self.db)
            self.host.queue()
            self.host.control('stop', WEBHOOK)
            self.host.quiescent()
            safe_state(self.db)
            self.host.queue()
            self.make_backup(state)
            directory, manifest = self.verify_backup(state)
            # Prove restoration and migration on a separate copy before source installation.
            scratch = self.root / state['id'] / 'rehearsal'
            scratch.mkdir(mode=0o700)
            rehearsal = scratch / 'database.sqlite3'
            backup(directory / 'database.sqlite3', rehearsal)
            self.host.prepare_scratch(scratch)
            self.host.sandbox(source, 'migrate', rehearsal, writable=True)
            expected = database_state(rehearsal)
            preserve(manifest['database'], expected)
            self.stable(state)
            require(database_state(self.db) == manifest['database'], 'database changed after backup')
            # Persist the complete allowed rollback result BEFORE live mutation.
            # Additive preservation alone cannot distinguish migration-created
            # data from unexpected writes to newly introduced tables.
            state['migration_expected'] = expected
            self.save(state, 'installing')
            self.host.git('merge', '--ff-only', sha)
            self.host.sandbox(source, 'migrate', self.db, writable=True)
            require(database_state(self.db) == expected, 'live migration differs from rehearsed result')
            self.stable(state)
            require(self.host.git('rev-parse', 'HEAD') == sha, 'source installation mismatch')
            state['health_before_activation'] = json.loads(self.host.sandbox(source, 'inspect', self.db))
            state['menu_invocation'] = self.host.unit(JOBS[0]).get('InvocationID')
            self.save(state, 'installed')
            # Last queue/state check immediately before any component can mutate state.
            self.stable(state)
            state['exposed'] = True
            self.save(state, 'activating')
            self.host.control('start', TIMERS[0])
            self.host.wait_jobs()
            self.host.queue()
            self.host.control('start', WEBHOOK)
            self.host.wait_webhook()
            self.host.control('start', TIMERS[1])
            state['health'] = self.host.health(source)
            menu = self.host.unit(JOBS[0])
            if menu['ActiveState'] == 'failed' and menu.get('InvocationID') == state['menu_invocation']:
                state['health']['refresh_outcome'] = 'preexisting_failed_refresh; inspect coverage and journal'
            else:
                state['health']['refresh_outcome'] = refresh_outcome(
                    state['health_before_activation'], state['health'], menu['ActiveState'] == 'failed')
            self.save(state, 'complete')
            return state['health']
        except BaseException:
            # No automatic database rewind. Even a failed start may have sent a message.
            try:
                self.halt()
                state['containment'] = 'stopped'
            except BaseException:
                state['containment'] = 'incomplete: inspect units; preserve in-flight work'
            self.save(state, state['phase'])
            raise

    def halt(self):
        self.host.control('stop', *TIMERS)
        self.host.control('stop', WEBHOOK)
        self.host.wait_jobs()
        self.host.quiescent()

    def recover(self):
        state = json.loads(self.current.read_text())
        require(not state['exposed'], 'external exposure occurred: preserve state and reconcile; automatic restore forbidden')
        require(state['phase'] != 'complete', 'completed release cannot be restored')
        if state['phase'] == 'restored':
            return
        self.halt()
        self.host.guard()
        self.clean()
        if 'backup_manifest' not in state:
            require(self.host.git('rev-parse', 'HEAD') == state['base'], 'source changed without verified backup')
            safe_state(self.db)
            self.host.queue()
            self.save(state, 'restored')
            return
        directory, manifest = self.verify_backup(state)
        require(digest(self.site['cursor']) == state['cursor_sha256'], 'cursor changed; restore forbidden')
        require(self.host.git('rev-parse', 'HEAD') in (state['base'], state['candidate']), 'source drift; restore forbidden')
        current = database_state(self.db)
        require(current == manifest['database'] or current == state.get('migration_expected'),
                'unrecognized database state; automatic restore forbidden; preserve and inspect current data')
        # Keep the abandoned database AND sidecars, even if corrupt. SQLite restore API
        # overwrites the logical database transactionally and handles WAL correctly.
        abandoned = self.root / state['id'] / ('abandoned-' + uuid.uuid4().hex)
        abandoned.mkdir(mode=0o700)
        for suffix in ('', '-wal', '-shm', '-journal'):
            path = Path(str(self.db) + suffix)
            if path.exists():
                shutil.copyfile(path, abandoned / ('database.sqlite3' + suffix))
        self.save(state, 'restoring')
        with closing(sqlite3.connect(directory / 'database.sqlite3')) as src:
            with closing(connect_database(self.db, readonly=False)) as dst:
                src.backup(dst)
        require(database_state(self.db) == manifest['database'], 'restore verification failed; remain stopped')
        self.host.git('reset', '--hard', state['base'])
        self.save(state, 'restored')


def private(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_uid == 0
            and path.stat().st_mode & 0o077 == 0, 'site configuration must be root owned, mode 0600')
    return json.loads(path.read_text())



def enroll(destination, backup_root):
    """One-time site baseline, never a per-release receipt. No application mutation."""
    require(not destination.exists(), 'site baseline already exists; review changes explicitly')
    require(backup_root and backup_root.is_absolute() and backup_root.is_dir(),
            'provide an existing independent backup directory')
    checkout = Path('/home/luke/Nutrition_Optimizer')
    site = dict(checkout=str(checkout), user='luke', runtime=str(checkout / '.venv'),
                database=str(checkout / 'data/state/nutrition.sqlite3'),
                environment='/etc/nutrition-optimizer/bluebubbles.env',
                cursor='/home/luke/.local/state/nutrition_optimizer/bluebubbles-message-cursor.json',
                state='/var/lib/nutrition-optimizer-release/simplified', backup_root=str(backup_root))
    host = Host(site)
    host.independent_storage(backup_root, Path(site['database']))
    # Reject unsafe paths and credential permissions before pinning their baseline.
    for name in ('environment', 'cursor', 'database'):
        path = Path(site[name])
        require(path.is_file() and not path.is_symlink(), 'missing/symlinked site file: ' + name)
    require(Path(site['environment']).stat().st_mode & 0o007 == 0, 'environment is world readable')
    environment(site['environment'])
    cursor_value(site['cursor'])
    require(database_state(site['database'])['schema'] == 24, 'initial adoption requires the v24 baseline')
    site['environment_sha256'] = digest(site['environment'])
    site['runtime_sha256'] = tree_digest(site['runtime'])
    site['units'] = {}
    for name in UNITS:
        actual = host.unit(name)
        require(actual['DropInPaths'] == '' and actual['NeedDaemonReload'] == 'no',
                'review drop-ins/daemon reload before enrollment')
        if name.endswith('.service'):
            require(actual['User'] == 'luke' and actual['WorkingDirectory'] == str(checkout),
                    'unexpected service identity or directory')
            require(str(checkout / '.venv/bin/python') in actual['ExecStart'] and
                    '-m nutrition_optimizer.' in actual['ExecStart'], 'unexpected service command')
            require(shlex.split(actual['Environment']) == ['PYTHONPATH=' + str(checkout / 'src')],
                    'unexpected inline environment overrides')
            required_env = '' if name == JOBS[0] else site['environment']
            require((not actual['EnvironmentFiles']) if not required_env else
                    actual['EnvironmentFiles'] == required_env + ' (ignore_errors=no)',
                    'unexpected environment files')
        effective = {k: actual[k] for k in ('User', 'WorkingDirectory', 'Environment', 'EnvironmentFiles', 'ExecStart')} if name.endswith('.service') else {}
        site['units'][name] = dict(sha256=digest(actual['FragmentPath']), effective=effective)
    root = Path(site['state'])
    root.mkdir(mode=0o711, parents=True, exist_ok=False)
    write_json(destination, site)
    print('Site baseline written. Review protected configuration locally; no service or application state changed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('enroll', 'preflight', 'deploy', 'status', 'recover', 'stop'))
    parser.add_argument('candidate', nargs='?')
    parser.add_argument('--site', type=Path, default=Path('/etc/nutrition-optimizer/release.json'))
    parser.add_argument('--backup-root', type=Path)
    args = parser.parse_args()
    require(os.geteuid() == 0 and sys.flags.isolated,
            'use the installed executable (root, isolated Python); tests use a disposable Host')
    # Root must never execute a controller writable by the service user.
    for path in (Path(__file__).resolve(), *Path(__file__).resolve().parents):
        require(path.stat().st_uid == 0 and path.stat().st_mode & 0o022 == 0, 'install controller under a root-controlled path')
    if args.action == 'enroll':
        enroll(args.site, args.backup_root)
        return
    site = private(args.site)
    root = Path(site['state'])
    require(root.is_dir() and root.stat().st_uid == 0 and root.stat().st_mode & 0o022 == 0,
            'release state directory must be root controlled')
    with open('/var/lib/nutrition-optimizer-release/production.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = Release(site, Host(site))
        if args.action == 'status':
            print(release.current.read_text() if release.current.exists() else '{"phase":"no release"}')
        elif args.action == 'preflight':
            print(release.preflight(args.candidate))
        elif args.action == 'deploy':
            def approve():
                print(f'Candidate: {args.candidate}\nAuthorize verified backup, migration and service resumption.\n'
                      'Required: hold new user input; no administrative writers/config edits;\n'
                      'verify webhook/poller/semantic calls and transport requests finished naturally.\n'
                      'Persistent timers can run immediately. Type DEPLOY to confirm: ', end='', flush=True)
                return input() == 'DEPLOY'
            print(json.dumps(release.deploy(args.candidate, approve), indent=2))
        elif args.action == 'recover':
            release.recover()
            print('Original source/database restored; services remain stopped. See recovery runbook.')
        else:
            release.halt()
            print('Application stopped; no state or cursor rewound.')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(str(error) if isinstance(error, Stop) else 'Release interrupted or failed (' + type(error).__name__ + ').', file=sys.stderr)
        print('Inspect status and docs/releases.md. No automatic replay, rewind or resumption.', file=sys.stderr)
        sys.exit(1)
