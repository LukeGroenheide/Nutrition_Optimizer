"""Tiny benchmark-only sanitized observer around the unchanged subprocess."""
import json
import subprocess
import time

from benchmarks.phase3b.run import BenchmarkTask


def error_category(text):
    # Coarse diagnostic classification only; never modify a model proposal.
    text = text.casefold()
    for category, markers in (
        ('timeout', ('timed out', 'timeout', 'time limit')),
        ('schema_rejection', ('did not match schema',)),
        ('malformed_output', ('invalid json',)),
        ('rate_limit', ('rate limit', 'rate_limit', 'too many requests')),
        ('authentication', ('unauthorized', 'authentication failed', 'invalid api key', 'token expired')),
        ('gateway_unavailable', ('econnrefused', 'econnreset', 'gateway unavailable', 'gateway closed')),
        ('model_unavailable', ('unknown model', 'model not allowed', 'model unavailable')),
        ('cancelled', ('cancelled', 'canceled', 'aborted')),
    ):
        if any(marker in text for marker in markers):
            return category
    return 'unclassified_error'


class DiagnosticTask(BenchmarkTask):
    def __init__(self, model, runner=subprocess.run):
        self.command_runner = runner
        self.diagnostics = {}
        super().__init__(model, runner=self.capture)

    def capture(self, cmd, **kwargs):
        self.diagnostics = dict(exit_status=None, subprocess_timeout=False,
                                timeout_indicated=False, stderr_present=False,
                                structured_output_present=False, error_category=None)
        started = time.monotonic()
        try:
            result = self.command_runner(cmd, **kwargs)
        except subprocess.TimeoutExpired:
            self.diagnostics.update(subprocess_timeout=True, timeout_indicated=True,
                                    error_category='subprocess_timeout')
            raise
        except OSError as error:
            # Exception strings and filenames may contain private infrastructure.
            self.diagnostics['error_category'] = 'os_error'
            self.diagnostics['os_errno'] = error.errno
            raise
        else:
            self.diagnostics.update(exit_status=result.returncode, stderr_present=bool(result.stderr))
            envelope = None
            try:
                envelope = json.loads(result.stdout)
                if not isinstance(envelope, dict):
                    envelope = None
            except (ValueError, TypeError):
                pass
            if envelope is not None:
                output = envelope.get('output')
                details = output.get('details') if isinstance(output, dict) else None
                self.diagnostics['structured_output_present'] = isinstance(details, dict) and isinstance(details.get('json'), dict)
            failed = result.returncode != 0 or envelope is None or envelope.get('ok') is not True
            if failed:
                category = error_category(result.stdout + result.stderr)
                self.diagnostics.update(error_category=category, timeout_indicated=category == 'timeout')
            return result
        finally:
            self.diagnostics['subprocess_elapsed_seconds'] = round(time.monotonic() - started, 3)
