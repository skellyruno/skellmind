"""Matched local CPU comparison: preserve old model gate, no automatic deployment."""
import http.client
import json
import os
import pathlib
import subprocess
import tempfile
import time
from model_launcher import download, verify, unpack
from language_benchmark import benchmark
from logic_challenges import run as logic_run
from r17_competition import run as r17_run, compare as r17_compare
from fresh_benchmark import run as fresh_run, compare as fresh_compare

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'model-evidence'
CANDIDATE={'model':'ggml-org/Qwen3-1.7B-GGUF','revision':'daeb8e2d528a760970442092f6bf1e55c3b659eb','quantization':'Q4_K_M','license':'Apache-2.0','url':'https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf','sha256':'d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5'}

def run():
    base=json.loads((ROOT/'models/qwen3-06b-q8.json').read_text())
    prior=json.loads((OUT/'language-benchmark.json').read_text())
    archive=verify(OUT/'runtime.tar.gz',base['runtime_linux_x64_sha256'])
    with tempfile.TemporaryDirectory(prefix='skell-model-comparison-') as td:
        work=pathlib.Path(td);weights=work/'candidate.gguf';download(weights,CANDIDATE['url'],CANDIDATE['sha256'])
        runtime=work/'runtime';runtime.mkdir();unpack(archive,runtime)
        servers=list(runtime.rglob('llama-server'))
        if len(servers)!=1:raise RuntimeError('runtime layout')
        server=servers[0];server.chmod(0o755);env=dict(os.environ,LD_LIBRARY_PATH=str(server.parent))
        with (OUT/'competition-server.log').open('w') as log:
            child=subprocess.Popen([str(server),'-m',str(weights),'--host','127.0.0.1','--port','18082','--alias',base['id'],'-c','2048','-t','2','-ngl','0','--jinja','--reasoning-budget','0'],stdout=log,stderr=log,env=env)
            try:
                deadline=time.monotonic()+120
                while time.monotonic()<deadline:
                    if child.poll() is not None:raise RuntimeError('candidate exited')
                    conn=http.client.HTTPConnection('127.0.0.1',18082,timeout=2)
                    try:
                        conn.request('GET','/health')
                        if conn.getresponse().status==200:break
                    except OSError:pass
                    finally:conn.close()
                    time.sleep(1)
                else:raise RuntimeError('candidate startup timeout')
                start=time.monotonic();candidate=benchmark(18082,OUT/'competition-candidate.json')
                pairs=list(zip(prior['fixtures'],candidate['fixtures']))
                if len(pairs)!=40 or any((a['prompt'],a['expected'])!=(b['prompt'],b['expected']) for a,b in pairs):raise RuntimeError('fixture mismatch')
                result={'candidate':CANDIDATE,'baseline':base['base'],'baseline_quantization':'Q8_0','runtime_commit':base['runtime_commit'],'baseline_raw':prior['model_correct'],'candidate_raw':candidate['model_correct'],'baseline_hybrid':prior['hybrid_correct'],'candidate_hybrid':candidate['hybrid_correct'],'raw_regressions':sum(a['model_match'] and not b['model_match'] for a,b in pairs),'candidate_wall_seconds':time.monotonic()-start,'candidate_bytes':weights.stat().st_size,'promoted':False,'note':'Same 40 basic probes and CPU runtime; size and quantization both differ. Previously used benchmark, not fresh holdout.'}
                (OUT/'competition.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
                fresh=fresh_run(18082,OUT/'fresh-candidate.json')
                prior_fresh=json.loads((OUT/'fresh-baseline.json').read_text())
                matched=fresh_compare(prior_fresh,fresh)
                (OUT/'fresh-competition.json').write_text(json.dumps(matched,indent=2));print(json.dumps({'fresh_comparison':matched},indent=2))
                logic=logic_run(18082,OUT/'logic-candidate.json')
                old_logic=json.loads((OUT/'logic-baseline.json').read_text())
                pairs=list(zip(old_logic['rows'],logic['rows']))
                if len(pairs)!=32 or any(a['prompt']!=b['prompt'] or a['answer']!=b['answer'] for a,b in pairs):
                    raise RuntimeError('logic fixture mismatch')
                comparison={'baseline':old_logic['correct'],'candidate':logic['correct'],'cases':32,'regressions':sum(a['correct'] and not b['correct'] for a,b in pairs),'promoted':False}
                (OUT/'logic-comparison.json').write_text(json.dumps(comparison,indent=2));print(json.dumps({'logic_comparison':comparison},indent=2))
                fresh_logic=r17_run(18082,OUT/'r17-logic-candidate.json')
                r17=r17_compare(json.loads((OUT/'r17-logic-baseline.json').read_text()),fresh_logic)
                (OUT/'r17-logic-comparison.json').write_text(json.dumps(r17,indent=2));print(json.dumps({'r17_logic_comparison':r17},indent=2))
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()

if __name__=='__main__':run()

