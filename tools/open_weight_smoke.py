"""Exact pinned public weights, real localhost inference, no private inputs."""
import hashlib
import http.client
import json
import os
import pathlib
import re
import subprocess
import time
import tarfile
from local_model import chat
from structured_model import structured_chat
from reasoning import answer as routed_answer
from language_benchmark import benchmark
from logic_challenges import run as logic_run
from r17_competition import run as r17_run
from fresh_benchmark import run as fresh_run

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'model-evidence'
OUT.mkdir(exist_ok=True)
m = json.loads((ROOT / 'models/qwen3-06b-q8.json').read_text())

def fetch(url, digest, name):
    p = OUT / name
    subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--max-time', '240',
                    '--proto', '=https', '--proto-redir', '=https', '-o', str(p), url], check=True)
    with p.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            raise RuntimeError('download hash mismatch: ' + name)
    return p

archive = fetch(m['runtime_linux_x64_url'], m['runtime_linux_x64_sha256'], 'runtime.tar.gz')
model = fetch(m['model_url'], m['model_sha256'], 'qwen.gguf')
runtime = OUT / 'runtime'
with tarfile.open(archive, 'r:gz') as z:
    z.extractall(runtime, filter='data')
server = next(runtime.rglob('llama-server'))
server.chmod(0o755)
env = dict(os.environ, LD_LIBRARY_PATH=str(server.parent))
with (OUT/'server.log').open('w') as log:
    process = subprocess.Popen([str(server), '-m', str(model), '--host', '127.0.0.1',
                                '--port', '18080', '--alias', m['id'], '-c', '2048',
                                '-t', '2', '-ngl', '0', '--jinja', '--reasoning-budget', '0'], stdout=log, stderr=log, env=env)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('model server exited')
            conn = http.client.HTTPConnection('127.0.0.1', 18080, timeout=2)
            try:
                conn.request('GET', '/health')
                response = conn.getresponse()
                if response.status == 200:
                    break
            except OSError:
                pass
            finally:
                conn.close()
            time.sleep(1)
        else:
            raise TimeoutError('model startup')
        fixtures = [('What is 2 + 3? Answer with the number only.', r'^\s*5[.!]?\s*$'),
                    ('What is the capital of France? One word.', r'^\s*Paris[.!]?\s*$'),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'^\s*8[.!]?\s*$'),
                    ('What is your upstream model? One short sentence.', r'\bQwen(?:3)?\b')]
        rows = []
        for prompt, pattern in fixtures:
            start = time.monotonic()
            answer = chat(prompt, 18080, 128)
            rows.append({'prompt': prompt, 'answer': answer, 'matches': bool(re.search(pattern, answer, re.I)),
                         'seconds': round(time.monotonic()-start, 3)})
        report = {'model': m['base'], 'model_sha256': m['model_sha256'], 'runtime_commit': m['runtime_commit'],
                  'fixtures': rows, 'matched': sum(x['matches'] for x in rows)}
        (OUT/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        # Fresh typed tasks; no answers or enums in the schema.
        typed = [('What is 7 + 6?', 'integer', 13),
                 ('What comes next: 3, 6, 9?', 'integer', 12),
                 ('What is the capital of Japan? Name only.', 'string', 'Tokyo'),
                 ('At what Celsius temperature does pure water freeze?', 'integer', 0),
                 ('How many days are in a week?', 'integer', 7),
                 ('What is 9 times 3?', 'integer', 27)]
        typed_rows = []
        for prompt, kind, want in typed:
            try:
                value = structured_chat(prompt, kind, 18080)
                match = value == want if kind == 'integer' else value.strip().casefold() == want.casefold()
                typed_rows.append({'prompt': prompt, 'answer': value, 'matches': match})
            except (ValueError, RuntimeError, KeyError, IndexError, OSError) as exc:
                typed_rows.append({'prompt': prompt, 'error': str(exc), 'matches': False})
        report['typed_fixtures'] = typed_rows
        report['typed_matched'] = sum(row['matches'] for row in typed_rows)
        report['freeform_strict_pass'] = all(row['matches'] for row in rows[:3])
        (OUT/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({'typed_fixtures': typed_rows, 'typed_matched': report['typed_matched']}, indent=2))
        hybrid_rows = []
        for prompt, kind, want in typed:
            try:
                result = routed_answer(prompt, kind, 18080)
                value = result['answer']
                match = value == want if kind == 'integer' else value.strip().casefold() == want.casefold()
                hybrid_rows.append({'prompt': prompt, **result, 'matches': match})
            except (ValueError, RuntimeError, KeyError, IndexError, OSError, OverflowError) as exc:
                hybrid_rows.append({'prompt': prompt, 'error': str(exc), 'matches': False})
        report['hybrid_fixtures'] = hybrid_rows
        report['hybrid_matched'] = sum(row['matches'] for row in hybrid_rows)
        (OUT/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({'hybrid_fixtures': hybrid_rows, 'hybrid_matched': report['hybrid_matched']}, indent=2))
        benchmark(18080,OUT/'language-benchmark.json')
        fresh_run(18080,OUT/'fresh-baseline.json')
        logic_run(18080,OUT/'logic-baseline.json')
        r17_run(18080,OUT/'r17-logic-baseline.json')
        if not all(row['matches'] for row in hybrid_rows):
            raise RuntimeError('FAILED hybrid answer quality gate')
        if not all(row['matches'] for row in typed_rows):
            raise RuntimeError('FAILED typed answer quality gate')
        if not all(row['matches'] for row in rows[:3]):
            raise RuntimeError('FAILED factual quality gate; preserve candidate evidence')
        print('PASS three basic factual gates; not general language qualification')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()

