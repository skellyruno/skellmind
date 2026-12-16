"""Explicit installation and local launch of pinned SkellMind open-weight assets."""
import argparse
import hashlib
import http.client
import json
import os
import pathlib
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from skellmind import make_server

MANIFEST = pathlib.Path(__file__).resolve().parents[1] / 'models/qwen3-06b-q8.json'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, want):
    if not path.is_file() or digest(path) != want:
        raise RuntimeError(f'missing or invalid asset: {path.name}; run install explicitly')
    return path


def assets(cache):
    m = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if platform.machine().lower() not in ('amd64', 'x86_64'):
        raise RuntimeError('pinned launcher supports x86-64 only')
    if sys.platform == 'win32':
        key, name = 'runtime_windows_x64', 'runtime.zip'
    elif sys.platform.startswith('linux'):
        key, name = 'runtime_linux_x64', 'runtime.tar.gz'
    else:
        raise RuntimeError('pinned launcher supports Windows and Linux only')
    return m, [(cache / name, m[key + '_url'], m[key + '_sha256']),
               (cache / 'qwen.gguf', m['model_url'], m['model_sha256'])]


def download(path, url, want):
    if path.is_file() and digest(path) == want:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        part = pathlib.Path(td) / 'download'
        subprocess.run(['curl', '--fail', '--location', '--proto', '=https',
                        '--proto-redir', '=https', '--max-time', '900', '--retry', '2',
                        '--max-filesize', '1500000000', '-o', str(part), url], check=True)
        verify(part, want)
        os.replace(part, path)


def unpack(archive, dest):
    # Bound archive members; tar links must pass the standard confined data filter.
    total = 0
    seen = set()
    def target(name, size):
        nonlocal total
        p = (dest / name).resolve()
        if not p.is_relative_to(dest.resolve()) or p in seen:
            raise ValueError('invalid archive path')
        seen.add(p); total += size
        if total > 512 * 1024 * 1024 or len(seen) > 4096:
            raise ValueError('archive bounds')
        return p
    if archive.suffix == '.zip':
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if (item.external_attr >> 16) & 0o170000 not in (0, 0o100000, 0o040000):
                    raise ValueError('archive link or special file')
                target(item.filename, item.file_size)
            z.extractall(dest)
    else:
        with tarfile.open(archive, 'r:gz') as t:
            for item in t.getmembers():
                if not (item.isdir() or item.isfile() or item.issym() or item.islnk()):
                    raise ValueError('archive special file')
                target(item.name, item.size)
                try:
                    tarfile.data_filter(item, str(dest))
                except tarfile.FilterError as exc:
                    raise ValueError('unsafe tar member') from exc
            t.extractall(dest, filter='data')


def launch(cache, port, model_port):
    if not 1024 <= port <= 65535 or not 1024 <= model_port <= 65535 or port == model_port:
        raise ValueError('ports must be distinct and between 1024 and 65535')
    m, paths = assets(cache)
    archive, model = (verify(p, sha) for p, _, sha in paths)
    with tempfile.TemporaryDirectory(prefix='skellmind-runtime-') as td:
        root = pathlib.Path(td); unpack(archive, root)
        name = 'llama-server.exe' if sys.platform == 'win32' else 'llama-server'
        candidates = list(root.rglob(name))
        if len(candidates) != 1:
            raise RuntimeError('expected exactly one model server')
        exe = candidates[0]; exe.chmod(0o755)
        env = dict(os.environ, LD_LIBRARY_PATH=str(exe.parent))
        # Reserve the UI port before launching the child. Do not log prompts.
        with make_server(port, model_port) as ui, tempfile.TemporaryFile() as log:
            child = subprocess.Popen([str(exe), '-m', str(model.resolve()), '--host', '127.0.0.1',
                                      '--port', str(model_port), '--alias', m['id'], '-c', '2048',
                                      '-t', '2', '-ngl', '0', '--jinja', '--reasoning-budget', '0'],
                                     stdout=log, stderr=log, cwd=exe.parent, env=env)
            try:
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if child.poll() is not None:
                        raise RuntimeError('model server exited; check ports and runtime prerequisites')
                    conn = http.client.HTTPConnection('127.0.0.1', model_port, timeout=2)
                    try:
                        conn.request('GET', '/health'); response = conn.getresponse()
                        if response.status == 200:
                            break
                    except OSError:
                        pass
                    finally:
                        conn.close()
                    time.sleep(1)
                else:
                    raise RuntimeError('model startup timeout')
                print(f'SkellMind: http://127.0.0.1:{ui.server_port}', flush=True)
                ui.serve_forever()
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill(); child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['install', 'start'])
    parser.add_argument('--cache', type=pathlib.Path, default=pathlib.Path.home() / '.skellmind' / 'assets')
    parser.add_argument('--port', type=int, default=7860); parser.add_argument('--model-port', type=int, default=18080)
    args = parser.parse_args()
    try:
        if args.command == 'install':
            _, paths = assets(args.cache)
            for path, url, sha in paths:
                download(path, url, sha)
            print('Pinned model and runtime verified. Run start to launch locally.')
        else:
            launch(args.cache, args.port, args.model_port)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'SkellMind launcher: {exc}\n')


if __name__ == '__main__':
    main()
