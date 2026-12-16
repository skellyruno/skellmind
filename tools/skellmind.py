"""Local SkellMind application; offline exact reasoning or explicit loopback model."""
import argparse
import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from local_model import chat
from reasoning import exact
from language_lab import configured_translation
from structured_model import structured_chat, _unique

PAGE = pathlib.Path(__file__).resolve().with_name('skellmind.html')


def ask(prompt, mode, model_port=None):
    if not isinstance(prompt, str) or not 1 <= len(prompt.encode('utf-8')) <= 8192:
        raise ValueError('prompt must be 1–8192 UTF-8 bytes')
    if mode not in ('auto', 'integer', 'string', 'text', 'skellenese'):
        raise ValueError('unknown mode')
    if mode == 'skellenese':
        return configured_translation(prompt)
    if mode in ('auto', 'integer'):
        result = exact(prompt)
        if result is not None:
            return result
    if model_port is None:
        raise RuntimeError('Local model not configured. Exact arithmetic works offline.')
    value = structured_chat(prompt, mode, model_port) if mode in ('integer', 'string') else chat(prompt, model_port)
    return {'answer': value, 'engine': 'model_unverified', 'assumption': None}


def make_server(port, model_port=None):
    if not 0 <= port <= 65535 or (model_port is not None and not 1024 <= model_port <= 65535):
        raise ValueError('port bounds')
    page = PAGE.read_bytes()
    class LimitedServer(ThreadingHTTPServer):
        slots = threading.BoundedSemaphore(4)
        def get_request(self):
            sock, addr = super().get_request(); sock.settimeout(5); return sock, addr
        def process_request(self, request, address):
            if not self.slots.acquire(blocking=False):
                self.shutdown_request(request); return
            try:
                super().process_request(request, address)
            except BaseException:
                self.slots.release(); raise
        def process_request_thread(self, request, address):
            try:
                super().process_request_thread(request, address)
            finally:
                self.slots.release()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Do not log private prompts.
        def send_data(self, status, data, mime):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers(); self.wfile.write(data)
        def reply(self, status, obj):
            self.send_data(status, json.dumps(obj, ensure_ascii=True).encode(), 'application/json')
        def origin(self):
            return 'http://127.0.0.1:' + str(self.server.server_port)
        def host_ok(self):
            return self.headers.get('Host') == self.origin().removeprefix('http://')
        def do_GET(self):
            if not self.host_ok():
                return self.reply(403, {'error': 'invalid host'})
            if self.path == '/':
                return self.send_data(200, page, 'text/html; charset=utf-8')
            if self.path == '/api/status':
                return self.reply(200, {'mode': 'local', 'model_configured': model_port is not None})
            self.reply(404, {'error': 'not found'})
        def do_POST(self):
            if not self.host_ok() or self.headers.get('Origin') != self.origin():
                return self.reply(403, {'error': 'invalid origin'})
            if self.path != '/api/ask' or self.headers.get_content_type() != 'application/json':
                return self.reply(400, {'error': 'invalid request'})
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                if not 1 <= size <= 65536:
                    raise ValueError('request size')
                self.connection.settimeout(5)
                obj = json.loads(self.rfile.read(size), object_pairs_hook=_unique)
                if not isinstance(obj, dict) or set(obj) != {'prompt', 'mode'}:
                    raise ValueError('request fields')
                self.reply(200, ask(obj['prompt'], obj['mode'], model_port))
            except (ValueError, OverflowError) as exc:
                self.reply(400, {'error': str(exc)})
            except (OSError, RuntimeError, KeyError, IndexError, TypeError):
                self.reply(503, {'error': 'Local model unavailable or invalid response. Exact arithmetic remains offline.'})
    return LimitedServer(('127.0.0.1', port), Handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('ask'); a.add_argument('prompt'); a.add_argument('--mode', choices=['auto', 'integer', 'string', 'text', 'skellenese'], default='auto'); a.add_argument('--model-port', type=int)
    s = sub.add_parser('serve'); s.add_argument('--port', type=int, default=7860); s.add_argument('--model-port', type=int)
    args = parser.parse_args()
    if args.command == 'ask':
        try:
            print(json.dumps(ask(args.prompt, args.mode, args.model_port)))
        except (ValueError, OverflowError, OSError, RuntimeError, KeyError, IndexError, TypeError) as exc:
            parser.exit(1, f'SkellMind: {exc}\n')
    else:
        with make_server(args.port, args.model_port) as server:
            print(f'SkellMind: http://127.0.0.1:{server.server_port}', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
