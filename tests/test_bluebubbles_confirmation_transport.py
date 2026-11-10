"""Observed wire metadata and the actual python -m webhook startup path."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nutrition_optimizer.messaging.polling import parse_message_query_payload
from nutrition_optimizer.messaging.webhook import parse_webhook_event, transport_metadata

FIXTURE = Path(__file__).parent / 'fixtures/bluebubbles_inbound_metadata.json'


class ObservedMetadataTests(unittest.TestCase):
    def test_observed_reply_to_guid_time_and_rowid_match_webhook_and_poll(self):
        for row in json.loads(FIXTURE.read_text())['data']:
            with self.subTest(row=row['originalROWID']):
                polled = parse_message_query_payload({'data': [row]})[0].message
                hooked = parse_webhook_event({'type': 'new-message', 'data': row})
                self.assertEqual(hooked, polled)
                self.assertEqual(polled.reply_to_guid, row['replyToGuid'])
                self.assertEqual(polled.sent_at, datetime.fromtimestamp(row['dateCreated']/1000, timezone.utc))
                self.assertEqual(polled.source_order, row['originalROWID'])
                self.assertIsNone(polled.confirmation_metadata_error)

    def test_missing_optional_metadata_is_unknown_not_fabricated(self):
        self.assertEqual(transport_metadata({}), dict(sent_at=None, reply_to_guid=None,
            source_order=None, confirmation_metadata_error=None))

    def test_aliases_must_not_silently_change_reply_ownership(self):
        for data, expected in [
            ({'replyToGuid': 'A', 'threadOriginatorGuid': 'B'}, 'conflicting_reply_target_metadata'),
            ({'replyToGuid': 42}, 'invalid_reply_target_metadata'),
            ({'replyToGuid': ' '}, 'invalid_reply_target_metadata'),
        ]:
            with self.subTest(data=data):
                parsed = transport_metadata(data)
                self.assertIsNone(parsed['reply_to_guid'])
                self.assertEqual(parsed['confirmation_metadata_error'], expected)
        self.assertEqual(transport_metadata({'replyToGuid':'A','threadOriginatorGuid':'A'})['reply_to_guid'], 'A')


class WebhookModuleEntrypointTests(unittest.TestCase):
    def test_python_m_receives_actual_contract_before_main_returns(self):
        # sitecustomize replaces only external runtime dependencies. The real
        # module, __main__ guard, server and HTTP parser execute unchanged.
        site = r'''
import dataclasses, http.client, http.server, json, os, pathlib, sys, threading, types
from nutrition_optimizer.messaging.bluebubbles import BlueBubblesClient
BlueBubblesClient.from_env = classmethod(lambda cls: object())
calls = []
runtime = types.ModuleType('nutrition_optimizer.messaging.meal_workflow')
def receive(message):
    calls.append(dataclasses.asdict(message))
def close():
    pathlib.Path(os.environ['QUANTITY_TEST_RESULT']).write_text(json.dumps(calls, default=str))
runtime.open_production_meal_report_runtime = lambda client: types.SimpleNamespace(handler=receive, close=close)
sys.modules[runtime.__name__] = runtime
polling = types.ModuleType('nutrition_optimizer.messaging.polling')
class Worker:
    def __init__(self, *args, **kwargs): pass
    def start(self): pass
    def stop(self, **kwargs): pass
polling.BlueBubblesPollingWorker = Worker
sys.modules[polling.__name__] = polling
def serve(self):
    row = json.loads(pathlib.Path(os.environ['QUANTITY_TEST_FIXTURE']).read_text())['data'][0]
    worker = threading.Thread(target=self.handle_request)
    worker.start()
    client = http.client.HTTPConnection(*self.server_address, timeout=5)
    try:
        client.request('POST', '/', body=json.dumps({'type':'new-message','data':row}), headers={'Content-Type':'application/json'})
        response = client.getresponse()
        assert response.status == 200, response.read()
        assert json.loads(response.read())['accepted'] is True
    finally:
        client.close()
        worker.join(5)
    assert not worker.is_alive()
    assert len(calls) == 1
    assert calls[0]['reply_to_guid'] == row['replyToGuid']
    assert calls[0]['source_order'] == row['originalROWID']
    raise KeyboardInterrupt
http.server.ThreadingHTTPServer.serve_forever = serve
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'sitecustomize.py').write_text(site)
            repo = Path(__file__).resolve().parents[1]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), str(repo/'src')]),
                QUANTITY_TEST_FIXTURE=str(FIXTURE.resolve()), QUANTITY_TEST_RESULT=str(root/'received.json'))
            result = subprocess.run([sys.executable, '-B', '-m', 'nutrition_optimizer.messaging.webhook',
                '--host', '127.0.0.1', '--port', '0', '--poll-interval', '15', '--cursor-path', str(root/'cursor.json')],
                cwd=directory, env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            received = json.loads((root/'received.json').read_text())
            self.assertEqual(len(received), 1)
            self.assertIsNotNone(received[0]['sent_at'])
            self.assertFalse((root/'cursor.json').exists())
