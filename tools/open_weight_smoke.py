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
        fixtures = [('What is 2 + 3? Answer with the number only.', r'^\s*5[.!]?\s*),
                    ('What is the capital of France? One word.', r'^\s*Paris[.!]?\s*),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'^\s*8[.!]?\s*),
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
        # Require each of the three factual fixtures. Identity is descriptive.
        if not all(row['matches'] for row in rows[:3]):
            raise RuntimeError('FAILED factual quality gate; preserve candidate evidence')
        print('PASS three basic factual gates; not general language qualification')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('What is the capital of France? One word.', r'\bParis\b'),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('What is the capital of France? One word.', r'\bParis\b'),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('What is the capital of France? One word.', r'\bParis\b'),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
),
                    ('What is the capital of France? One word.', r'\bParis\b'),
                    ('Complete the sequence: 2, 4, 6, __. One number.', r'\b8\b'),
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
        # The regex scores are descriptive smoke evidence, not model quality qualification.
        print('PASS actual model generation for four prompts')
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
