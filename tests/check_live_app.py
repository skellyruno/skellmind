"""Linux CI: launch the actual installed Q8 model and test the application API."""
import http.client, json, pathlib, signal, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'model-evidence'
PORT=17860
MODEL_PORT=18081

def request(method,path,body=None):
    conn=http.client.HTTPConnection('127.0.0.1',PORT,timeout=100 if method=='POST' else 2)
    try:
        conn.request(method,path,body,{'Origin':f'http://127.0.0.1:{PORT}','Content-Type':'application/json'})
        r=conn.getresponse();return r.status,json.loads(r.read(131072))
    finally:conn.close()

with (OUT/'app-launch.log').open('w') as log:
    child=subprocess.Popen([sys.executable,str(ROOT/'tools/model_launcher.py'),'start','--cache',str(OUT),'--port',str(PORT),'--model-port',str(MODEL_PORT)],stdout=log,stderr=log)
    try:
        end=time.monotonic()+150
        while time.monotonic()<end:
            if child.poll() is not None:raise RuntimeError('launcher exited')
            try:
                status,body=request('GET','/api/status')
                if status==200 and body['model_configured']:break
            except (OSError,ValueError):pass
            time.sleep(1)
        else:raise RuntimeError('application startup timeout')
        fixtures=[('What is 123 + 456?','auto',579,'exact_integer'),
                  ('What comes next: 11, 18, 25?','auto',32,'exact_progression'),
                  ('What is 9 times 8?','integer',72,'exact_integer'),
                  ('What is the capital of Italy?','string','Rome','model_unverified'),
                  ('How many sides does a triangle have?','integer',3,'model_unverified')]
        rows=[]
        for prompt,mode,want,engine in fixtures:
            status,body=request('POST','/api/ask',json.dumps({'prompt':prompt,'mode':mode}))
            answer=body.get('answer');match=answer==want if isinstance(want,int) else isinstance(answer,str) and answer.strip().casefold()==want.casefold()
            rows.append({'prompt':prompt,'mode':mode,'status':status,'response':body,'matches':status==200 and match and body.get('engine')==engine})
        report={'fixtures':rows,'matched':sum(r['matches'] for r in rows)}
        (OUT/'app-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
        assert all(r['matches'] for r in rows),'live app qualification failed'
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill();child.wait()
