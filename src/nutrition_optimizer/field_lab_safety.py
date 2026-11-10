"""Field-lab containment and read-only, credential-free runtime enrollment."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess

PRODUCTION = Path('/home/luke/Nutrition_Optimizer')
RELEASE_CANDIDATE = Path('/home/luke/migration_audit/nutrition-release-simplification')
SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROTECTED = (PRODUCTION, RELEASE_CANDIDATE)
CATALOG_TABLES = ('nutrition_snapshots', 'nutrition_snapshot_dietary_fiber',
                  'fd_refresh_runs', 'fd_menu_occurrences', 'fd_refresh_occurrences', 'fd_meal_coverage')
TARGET_KEYS = tuple('NUTRITION_OPTIMIZER_DAILY_' + key for key in (
    'CALORIES_KCAL', 'PROTEIN_G', 'CARBOHYDRATES_G', 'FAT_G', 'DIETARY_FIBER_MINIMUM_G'))
GATE_PREFIXES = tuple('NUTRITION_OPTIMIZER_' + key for key in (
    'REPORT_CONFIRMATION', 'SEMANTIC_REPORT_PILOT', 'SEMANTIC_CONTINUATION'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def writable_path(path):
    path = Path(path).absolute()
    resolved = path.resolve()
    for root in PROTECTED:
        if resolved.is_relative_to(root.resolve()):
            raise ValueError('field-lab writes inside a protected checkout are forbidden')
    # Check every ancestor and file for symlinks, even if they point elsewhere.
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError('field-lab write paths must not contain symlinks')
    if path.exists() and path.is_file() and path.stat().st_nlink != 1:
        raise ValueError('field-lab files must not have hard-link aliases')
    return path


def check_source():
    writable_path(SOURCE_ROOT)
    local = SOURCE_ROOT / 'src/nutrition_optimizer/application.py'
    for root in PROTECTED:
        original = root / 'src/nutrition_optimizer/application.py'
        if original.exists() and local.samefile(original):
            raise ValueError('field lab must import an independent development checkout')


def private_json(path, value):
    path = writable_path(path)
    temporary = writable_path(path.with_name(path.name + '.tmp'))
    with temporary.open('w', encoding='utf-8') as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def read_only(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        con.execute('PRAGMA query_only=ON')
        yield con
    finally:
        con.close()


def online_backup(source, target):
    target = writable_path(target)
    if target.exists():
        raise ValueError('backup destination already exists')
    with read_only(source) as src, closing(sqlite3.connect(target)) as dest:
        src.backup(dest)
    os.chmod(target, 0o600)


def import_catalog(source, target):
    """Copy only official FD reference rows, never personal application state."""
    from .fdmealplanner import OfficialNutritionCatalog
    target = writable_path(target)
    if target.exists():
        raise ValueError('catalog destination already exists')
    digest = hashlib.sha256()
    counts = {}
    with read_only(source) as src, OfficialNutritionCatalog(target) as cat:
        src.execute('BEGIN')
        dest = cat._connection
        with dest:
            for table in CATALOG_TABLES:
                if table == 'nutrition_snapshot_dietary_fiber':
                    query = 'SELECT x.* FROM nutrition_snapshot_dietary_fiber x JOIN nutrition_snapshots s ON s.snapshot_id=x.nutrition_snapshot_id WHERE s.provider=?'
                elif table == 'fd_refresh_occurrences':
                    query = 'SELECT x.* FROM fd_refresh_occurrences x JOIN fd_refresh_runs r USING(refresh_id) JOIN fd_menu_occurrences o USING(occurrence_id) WHERE r.provider=? AND o.provider=?'
                elif table == 'fd_meal_coverage':
                    query = 'SELECT x.* FROM fd_meal_coverage x JOIN fd_refresh_runs r USING(refresh_id) WHERE r.provider=?'
                else:
                    query = f'SELECT * FROM "{table}" WHERE provider=?'
                parameters = ('FDMealPlanner',) * query.count('?')
                cursor = src.execute(query, parameters)
                columns = [description[0] for description in cursor.description]
                rows = sorted(cursor.fetchall(), key=repr)
                digest.update(json.dumps([table, columns, rows], separators=(',', ':')).encode())
                names = ','.join('"' + c + '"' for c in columns)
                dest.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({",".join("?" for _ in columns)})', rows)
                counts[table] = len(rows)
            if dest.execute('PRAGMA foreign_key_check').fetchall():
                raise ValueError('imported catalog has foreign-key violations')
            if not counts['nutrition_snapshots'] or not counts['fd_menu_occurrences']:
                raise ValueError('source contains no authoritative FD catalog')
    os.chmod(target, 0o600)
    return dict(sha256=digest.hexdigest(), tables=counts)


def child_environment():
    # CLI/gateway retain their own authentication. Never copy keys or BB secrets.
    return {k:v for k,v in os.environ.items() if k in {
        'HOME', 'PATH', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'XDG_RUNTIME_DIR',
        'DBUS_SESSION_BUS_ADDRESS', 'TMPDIR'}}


def _service_pid(name, user=False):
    command = ['systemctl', *(['--user'] if user else []), 'show', name, '-p', 'MainPID', '--value']
    return int(subprocess.check_output(command, text=True).strip())


def _process(pid):
    root = Path('/proc') / str(pid)
    env = dict(part.split('=', 1) for part in root.joinpath('environ').read_text().split('\0') if '=' in part)
    command = root.joinpath('cmdline').read_bytes().decode().split('\0')
    return env, command, root.joinpath('cwd').resolve()


def enroll():
    """Read actual process flags and verify the live isolated-task owner; no inference."""
    app_pid = _service_pid('nutrition-webhook.service')
    gateway_pid = _service_pid('openclaw-gateway.service', user=True)
    env, command, cwd = _process(app_pid)
    if cwd != PRODUCTION.resolve() or 'nutrition_optimizer.messaging.webhook' not in command:
        raise ValueError('unexpected production application process')
    gateway_env, gateway_command, _ = _process(gateway_pid)
    entry = next((Path(arg) for arg in gateway_command if arg.endswith('/openclaw/dist/index.js')), None)
    if entry is None:
        raise ValueError('cannot identify the running OpenClaw package')
    plugin = entry.parent / 'extensions/llm-task/index.js'
    text = plugin.read_text()
    if not all(marker in text for marker in ('api.runtime.llm.complete(', 'mode: "isolated-agent-runtime"', 'Do not call tools.')):
        raise ValueError('running llm-task package does not establish isolated tool-free inference')
    config_path = Path(gateway_env.get('OPENCLAW_CONFIG_PATH', '/home/luke/.openclaw/openclaw.json'))
    config = json.loads(config_path.read_text())
    entries = config.get('plugins', {}).get('entries', {})
    if (config.get('hooks') or config.get('plugins', {}).get('load', {}).get('paths')
        or any(v.get('enabled') and k not in {'llm-task','openai','codex'} for k,v in entries.items())):
        raise ValueError('gateway custom hooks/plugins need an isolation review before live inference')
    executable = env.get('NUTRITION_OPTIMIZER_OPENCLAW_PATH', '/home/luke/.openclaw/bin/openclaw')
    wrapper = Path(executable).read_text()
    if str(entry.parent) not in wrapper:
        raise ValueError('CLI package differs from the running gateway')
    health = json.loads(subprocess.check_output(
        [executable, 'gateway', 'call', 'health', '--json'], text=True,
        env=child_environment(), timeout=30))
    if (not health.get('ok') or health.get('channels')
        or 'llm-task' not in health.get('plugins', {}).get('loaded', [])
        or health.get('plugins', {}).get('errors')):
        raise ValueError('gateway health does not establish a channel-free llm-task owner')
    safe_env = {k:env[k] for k in TARGET_KEYS}
    production_chat = env.get('NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID')
    if not production_chat:
        raise ValueError('production chat scope is missing')
    for prefix in GATE_PREFIXES:
        flag = env.get(prefix + '_ENABLED', 'false').strip().casefold()
        if flag not in {'true','false'}:
            raise ValueError('invalid effective production feature flag')
        safe_env[prefix + '_ENABLED'] = str(flag == 'true' and env.get(prefix + '_CHAT_GUID') == production_chat).lower()
    from .application import load_production_daily_targets
    load_production_daily_targets(safe_env)
    return dict(format=1, environment=safe_env, production_source=subprocess.check_output(
        ['git','-C',str(PRODUCTION),'rev-parse','HEAD'], text=True).strip(),
        verification=dict(application_pid=app_pid, gateway_pid=gateway_pid,
            executable=executable, executable_sha256=sha(executable),
            gateway_entry=str(entry), gateway_entry_sha256=sha(entry),
            plugin=str(plugin), plugin_sha256=sha(plugin),
            config_path=str(config_path), config_path_sha256=sha(config_path),
            gateway_start_ticks=Path(f'/proc/{gateway_pid}/stat').read_text().split(') ',1)[1].split()[19],
            verified_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
            live_health_ok=True, isolated_task=True, channels_empty=True),
        shared_effects=['gateway hooks/runtime', 'OAuth/provider authentication', 'rate limits and capacity', 'gateway/provider operational logging'])


def verify_live(profile):
    verification = profile.get('verification', {})
    if not all(verification.get(key) for key in ('live_health_ok','isolated_task','channels_empty')):
        raise ValueError('live inference requires a verified production profile; run enroll')
    for key in ('executable','gateway_entry','plugin','config_path'):
        if sha(verification[key]) != verification[key + '_sha256']:
            raise ValueError('OpenClaw package changed; rerun enroll before inference')
    # A different/restarted owner must be enrolled again; no inference on stale evidence.
    _process(verification['gateway_pid'])
    ticks = Path(f'/proc/{verification["gateway_pid"]}/stat').read_text().split(') ',1)[1].split()[19]
    if ticks != verification['gateway_start_ticks']:
        raise ValueError('gateway restarted; reenroll before inference')
