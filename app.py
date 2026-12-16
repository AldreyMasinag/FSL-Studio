"""FSL Studio. Loopback only. Camera frames never written to disk."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,threading,time,secrets,sys,webbrowser,traceback,csv
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit
import cv2,numpy as np
from recognizer import Model,encode
from inference import recognize as rank
from live import Live
from translation import Session
session=Session()
from variations import personal_features,from_memory
from personal_fit import build_personal
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'personal'
DATA.mkdir(exist_ok=True)
CAT=json.loads((ROOT/'catalog.json').read_text(encoding='utf8'))
WORDS={t['id']:t for t in CAT['words']}
BASE=Model.load(ROOT/'base.npz')
MODEL=BASE
if (DATA/'trained.npz').exists(): MODEL=Model.load(DATA/'trained.npz')
MODEL.personal_ids=set(getattr(MODEL,'saved_ids',MODEL.y[len(BASE.y):]))
REPLAY=np.load(ROOT/'replay.npz',allow_pickle=False)
LOCK=threading.Lock()
LAST={}
TOKEN=secrets.token_hex(24)
tracker=None
capture=None
images=[]
last_event=time.monotonic()

TRIALS=DATA/'tests.csv'
def tests():
    if not TRIALS.exists():return []
    with TRIALS.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def samples():return sorted(DATA.glob('sample_*.npy'))
def status():
    labels=[int(p.stem.split('_')[1]) for p in samples()]
    tags=[p.stem.split('_')[3] if len(p.stem.split('_'))>3 else 'untagged' for p in samples()]
    return dict(conditions={t:tags.count(t) for t in sorted(set(tags))},saved=len(labels),used=int(getattr(MODEL,"examples",(len(MODEL.y)-len(BASE.y))//3)),variations=int(getattr(MODEL,"variations",0)),counts={i:labels.count(i) for i in WORDS})
def fit(paths):
    global MODEL
    candidate=build_personal(BASE,paths,ROOT)
    tmp=DATA/'next.npz'
    np.savez_compressed(tmp,x=candidate.x,y=candidate.y,labels=candidate.labels,w=candidate.w,gamma=candidate.gamma,
                        examples=candidate.examples,variations=candidate.variations,saved_ids=np.array(sorted(candidate.personal_ids),dtype=int))
    tmp.replace(DATA/'trained.npz');MODEL=candidate
    return status()
def request(path,raw,lighting='auto'):
    global capture,tracker
    if path in ('/frame','/preview','/translate'):
        if path=='/frame':
            if capture is None:raise ValueError('Start a fresh capture.')
            if len(capture)>=90:raise ValueError('Capture is full. Please restart.')
        frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] not in ((360,640),(540,960),(720,1280)):
            raise ValueError('Invalid frame size.')
        if tracker is None:tracker=Live()
        coords,info=tracker.read(frame,lighting)
        if path=='/translate':info['session']=session.feed(coords,MODEL)
        if path=='/frame':
            capture.append(coords)
            images.append(cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA))
        return info
    obj=json.loads(raw or b'{}')
    if path=='/command':return session.command(obj.get('action'),MODEL)
    if path=='/stop':
        session.command('reset',MODEL)
        if tracker:tracker.close();tracker=None
        capture=None;LAST.clear();images.clear();return {}
    if path=='/research':
        folder=ROOT/'research'
        def read(name):
            p=folder/name
            return json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
        return dict(progress=read('progress.json'),report=read('results.json'))
    if path=='/status':return dict(**CAT,**status(),trials=tests())
    if path=='/export':
        return dict(text=TRIALS.read_text(encoding='utf-8-sig') if TRIALS.exists() else '')
    if path=='/start':
        if tracker is None:tracker=Live()
        capture=[];LAST.clear();images.clear()
        return {}
    if path=='/cancel':
        capture=None;LAST.clear();images.clear();return {}
    if path=='/finish':
        if not capture:raise ValueError('No camera frames received.')
        a=np.stack(capture);capture=None
        r=rank(MODEL,a);token=secrets.token_hex(10)
        if obj.get('test'):
            from datetime import datetime
            images.clear();LAST.clear()
            target=int(obj['target'])
            answer=r['choices'][0]['id'] if r['accepted'] else None
            outcome=('Correct' if target==answer else 'Wrong') if answer is not None else ('Unclear' if r['choices'] else 'Tracking missed')
            row=dict(timestamp=datetime.now().astimezone().isoformat(timespec='seconds'),expected_id=target,expected=WORDS[target]['fil'],
                     detected_id=answer if answer is not None else '',detected=WORDS[answer]['fil'] if answer is not None else '',
                     outcome=outcome,visible=int(a.any((1,2,3)).sum()),frames=len(a),version='5',personal=status()['used'],
                     lighting=lighting if lighting in ('auto','normal','low') else 'auto')
            fresh=not TRIALS.exists() or not TRIALS.stat().st_size
            with TRIALS.open('a',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,list(row))
                if fresh:w.writeheader()
                w.writerow(row)
            return dict(**r,trial=row,visible=row['visible'],n=len(a))
        if r['choices']:LAST[token]=a
        else:images.clear()
        return dict(**r,key=token,n=len(a),visible=int(np.any(a!=0,axis=(1,2,3)).sum()))
    if path=='/replay':
        i=int(obj['id'])
        return rank(MODEL,REPLAY[str(i)])
    if path=='/save':
        i=int(obj['id']);key=obj['key']
        if i not in WORDS or key not in LAST:raise ValueError('Record a new webcam attempt first.')
        if len(samples())>=600:raise ValueError('Local sample limit reached. Back up your personal folder.')
        condition=obj.get('condition','front')
        if condition not in ('front','side','above','tilted','close','dim'):raise ValueError('Unknown condition')
        p=DATA/f'sample_{i}_{time.time_ns()}_{condition}.npy'
        variants={}
        if images and obj.get('augment',False):
            idx=np.unique(np.linspace(0,len(images)-1,min(24,len(images))).round().astype(int))
            variants=from_memory([images[j] for j in idx],int(p.stem.split('_')[2])%2**32)
        if variants:np.savez_compressed(p.with_suffix('.npz'),**variants)
        np.save(p,LAST[key]);LAST.clear();images.clear()
        return dict(**status(),added=list(variants))
    if path=='/train':return fit(samples())
    if path=='/base':return fit([])
    if path=='/undo':
        files=samples()
        if files:
            f=max(files,key=lambda f:f.stat().st_mtime_ns)
            f.rename(f.with_suffix('.removed'))
            if f.with_suffix('.npz').exists():f.with_suffix('.npz').rename(f.with_suffix('.removed-variants'))
            if MODEL is not BASE: return fit(samples())
        return status()
    raise ValueError('Unknown command.')

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def respond(self,data,mime='application/json',code=200):
        if isinstance(data,dict):data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        try:
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):
            return
    def do_GET(self):
        if self.headers.get('Host')!=HOST:return self.send_error(403)
        p=urlsplit(self.path).path
        if p=='/':return self.respond((ROOT/'index.html').read_bytes().replace(b'__TOKEN__',TOKEN.encode()),'text/html; charset=utf-8')
        if p in ['/ui.js','/ui.css','/translate.css','/translate.js']:return self.respond((ROOT/p[1:]).read_bytes(),'text/javascript' if p.endswith('js') else 'text/css')
        if p in MEDIA:return self.respond((ROOT/p[1:]).read_bytes(),'video/mp4' if p.endswith('mp4') else 'audio/mpeg')
        return self.send_error(404)
    def do_POST(self):
        global last_event
        if self.headers.get('Host')!=HOST or self.headers.get('Origin')!='http://'+HOST or self.headers.get('X-Token')!=TOKEN:return self.send_error(403)
        try:
            last_event=time.monotonic()
            if self.path=='/ping':return self.respond({})
            size=int(self.headers.get('Content-Length',0))
            if not 0<=size<=1500000:raise ValueError('Invalid request size.')
            raw=self.rfile.read(size)
            with LOCK:result=request(self.path,raw,self.headers.get('X-Lighting','auto'))
            self.respond(result)
        except Exception as e:
            traceback.print_exc()
            self.respond(dict(error=str(e)),code=400)

MEDIA={'/media/'+str(k)+ext for k in WORDS for ext in ['.mp4','.mp3']}
if __name__=='__main__':
    if '--personalize' in sys.argv:
        print(fit(samples()));sys.exit()
    srv=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    HOST='127.0.0.1:'+str(srv.server_port)
    print('http://'+HOST,flush=True)
    if '--test' not in sys.argv:webbrowser.open('http://'+HOST)
    srv.timeout=2
    try:
        while time.monotonic()-last_event<300:srv.handle_request()
    except KeyboardInterrupt:pass
    finally:
        srv.server_close()
        if tracker:tracker.close()

