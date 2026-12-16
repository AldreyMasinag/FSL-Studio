"""Read-only release checks. This does not activate a camera."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,collections,cv2,numpy as np
from pathlib import Path
from inference import sequence,recognize
from recognizer import Model
from translation import Session
R=Path(__file__).resolve().parent
D=R/'research'
cat=json.loads((R/'catalog.json').read_text(encoding='utf8'))
refs=json.loads((D/'references.json').read_text())
audit={r['clip']:r for r in csv.DictReader(open(R/'manifest.csv')) if r['status']=='keep'}
assert len({r['sha256'] for r in audit.values()})==len(audit)
assert len(refs)==len(cat['words'])==105
assert set(sequence.labels)==set(range(-1,105))
model=Model.load(R/'base.npz')
if (R/'personal'/'trained.npz').exists():
    model=Model.load(R/'personal'/'trained.npz')
    model.personal_ids=set(model.saved_ids)
replays=np.load(R/'replay.npz')
tracks=np.load(R/'landmarks.npz')
for w in cat['words']:
    i=w['id']
    assert int(audit[refs[i]]['id'])==i and audit[refs[i]]['split']=='train'
    v=cv2.VideoCapture(str(R/f'media/{i}.mp4'))
    assert v.read()[0] and v.get(cv2.CAP_PROP_FRAME_COUNT)>48
    v.release()
    assert (R/f'media/{i}.mp3').stat().st_size>512
    recognize(model,replays[str(i)])
print('All 105 entries have training references, audio and a test track.')
rows=list(csv.DictReader(open(D/'outcomes.csv',encoding='utf-8-sig')))
assert len(rows)==cat['test']
counts=collections.Counter()
for item in rows:
    k=item['source'];i=int(item['expected'])
    assert audit[k]['split']=='test' and int(audit[k]['id'])==i
    a=tracks[k]
    pred=sequence.classify(a)
    assert (pred['choices'][0]['id'] if pred['accepted'] else -1)==int(item['predicted'])
    local=recognize(model,a)
    counts['declined' if not local['accepted'] else 'correct' if local['choices'][0]['id']==i else 'wrong']+=1
print('Timed recording classifier with local fallback',counts)
blank=np.zeros((2,21,3),'f')
assert not recognize(model,np.stack([blank]*24))['accepted']
for hz in [8,20]:
    counts=collections.Counter()
    for k in replays.files:
        session=Session();session.command('start',model)
        for j,frame in enumerate(replays[k]):session.feed(frame,model,j/hz)
        session.feed(blank,model,j/hz+1)
        counts['correct' if session.words==[int(k)] else 'declined' if not session.words else 'other']+=1
    print('Translation replay',hz,'fps',counts)

