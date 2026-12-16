import http.client, json, pathlib, sys, threading, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from skellmind import make_server

class AppTests(unittest.TestCase):
    def setUp(self):
        self.server=make_server(0);self.port=self.server.server_port
        self.t=threading.Thread(target=self.server.serve_forever,daemon=True);self.t.start()
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.t.join()
    def request(self,method,path,body=None,origin=True,host=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        headers={'Content-Type':'application/json'}
        if origin:headers['Origin']=f'http://127.0.0.1:{self.port}'
        if host:headers['Host']=host
        try:
            conn.request(method,path,body,headers);res=conn.getresponse();return res.status,res.read()
        finally:conn.close()
    def post(self,prompt,mode='auto',**kw):
        status,data=self.request('POST','/api/ask',json.dumps({'prompt':prompt,'mode':mode}),**kw);return status,json.loads(data)
    def test_offline(self):
        self.assertIn(b'SKELLMIND',self.request('GET','/')[1])
        self.assertFalse(json.loads(self.request('GET','/api/status')[1])['model_configured'])
        self.assertEqual(self.post('What is 37 * 19?'),(200,{'answer':703,'engine':'exact_integer','assumption':None}))
        self.assertEqual(self.post('What comes next: 5, 10, 15?')[1]['answer'],20)
        self.assertEqual(self.post('Explain quantum mechanics')[0],503)
        self.assertEqual(self.post('What is 1 + 1?','text')[0],503)
    def test_boundary(self):
        self.assertEqual(self.post('1 + 1',origin=False)[0],403)
        self.assertEqual(self.post('1 + 1',host='example.com')[0],403)
        self.assertEqual(self.post('1 + 1','bad')[0],400)
        self.assertEqual(self.post('x'*8193)[0],400)
        self.assertEqual(self.request('POST','/api/ask','{"prompt":"1+1","mode":"auto","extra":1}')[0],400)
        self.assertEqual(self.request('GET','/api/other')[0],404)
        self.assertEqual(self.request('POST','/api/ask','{"prompt":"1+1","prompt":"2+2","mode":"auto"}')[0],400)
        self.assertEqual(self.post('Capital of Japan?','string')[0],503)

if __name__=='__main__':unittest.main()
