import json
import pathlib
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
from local_model import chat, SYSTEM


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.request_body = request
        self.server.request_path = self.path
        raw = self.server.raw
        self.send_response(self.server.status)
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.server.raw = b'{"choices":[{"message":{"role":"assistant","content":"fixture"}}]}'
        self.server.status = 200
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_contract(self):
        self.assertEqual(chat('hello', self.server.server_port), 'fixture')
        self.assertEqual(self.server.request_path, '/v1/chat/completions')
        self.assertEqual(self.server.request_body['messages'][0]['content'], SYSTEM)
        self.assertFalse(self.server.request_body['stream'])

    def test_errors(self):
        for prompt in ('', 'a' * 8193):
            with self.assertRaises(ValueError):
                chat(prompt, self.server.server_port)
        self.server.status = 302
        with self.assertRaises(RuntimeError):
            chat('hello', self.server.server_port)
        self.server.status = 200
        self.server.raw = b'x' * 131073
        with self.assertRaises(RuntimeError):
            chat('hello', self.server.server_port)
        self.server.raw = b'{"choices":[{"message":{"role":"tool","content":"bad"}}]}'
        with self.assertRaises(RuntimeError):
            chat('hello', self.server.server_port)


if __name__ == '__main__':
    unittest.main()
