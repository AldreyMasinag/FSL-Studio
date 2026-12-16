"""CPU experiments. Run python -B experiment.py. Checkpoints remain local."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import json,csv,time,sys,hashlib,collections,copy
from pathlib import Path
import numpy as np,torch,psutil
from torch import nn
from recognizer import encode,Model
from augmentation import transform,occlude
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
R=Path(__file__).resolve().parent
D=R/'research';D.mkdir(exist_ok=True)
C=R/'checkpoints';C.mkdir(exist_ok=True)
now=time.monotonic
start=now()
proc=psutil.Process()
if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
cat=json.loads((R/'catalog.json').read_text(encoding='utf8'))
labels=[w['id'] for w in cat['words']]+[-1]
names=[w['fil'] for w in cat['words']]+['Unsupported']
L=len(labels)
rows=[r for r in csv.DictReader(open(R/'manifest.csv')) if r['status']=='keep']
assert len({r['sha256'] for r in rows})==len(rows)
z,extra,indoor=[np.load(R/f,allow_pickle=False) for f in ['landmarks.npz','additional.npz','indoor.npz']]
fingerprint=hashlib.sha256()
for f in ('experiment.py','recognizer.py','augmentation.py','manifest.csv','landmarks.npz','additional.npz','indoor.npz'):
    fingerprint.update((R/f).read_bytes())
tag=fingerprint.hexdigest()[:16]
history=[]
def write(name,obj):
    p=D/name;t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=1),encoding='utf8');t.replace(p)
def table(name,head,lines):
    with open(D/name,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(lines)
def status(stage,percent,**kw):
    write('progress.json',dict(stage=stage,percent=percent,seconds=round(now()-start),history=history,**kw))
    print(stage,percent,flush=True)
    if now()-start>14400:raise TimeoutError('Four-hour limit reached. Resume using saved checkpoints.')
def pack(kind,items):
    return np.stack([x[kind] for x in items])
def make(a,i,key):
    f=encode(a)
    if f is None:return None
    return f,encode(a,True),labels.index(i),key
def drop(a,seed):
    rng=np.random.default_rng(seed)
    a=occlude(transform(a,seed),seed+993)
    visible=np.flatnonzero(a.any((1,2,3)))
    if len(visible)>5:
        j=rng.choice(visible[1:-1])
        if a[j,1].any():a[j:j+2,1]=0
        else:a[j:j+2]=0
    return a
def prepare():
    validation=set()
    for i in labels:
        group=sorted([r for r in rows if int(r['id'])==i and r['split']=='train'],key=lambda r:r['sha256'])
        validation.update(r['clip'] for r in group[:max(1,round(len(group)*.2))])
    groups=collections.defaultdict(list)
    audit=[]
    for idx,r in enumerate(rows):
        if idx%160==0:status('Preparing recordings',round(idx/len(rows)*12))
        k=r['clip'];i=int(r['id']);seed=int(r['sha256'][:8],16)
        a=z[k] if i>=0 else extra[k+'_original']
        part='test' if r['split']=='test' else 'valid' if k in validation else 'train'
        item=make(a,i,k)
        audit.append([k,i,part,len(a),a.any((1,2,3)).sum(),a.any((2,3)).all(1).sum(),int(item is not None)])
        if item is None:
            if part=='test':
                groups[part].append((np.zeros_like(groups['train'][0][0]),np.zeros_like(groups['train'][0][1]),labels.index(i),k))
            continue
        groups[part].append(item)
        if part=='train':
            versions=[transform(a,seed),occlude(transform(a,seed+1000003),seed+31)]
            if k in indoor:versions.append(indoor[k])
            for suffix in ['_dim','_small']:
                if k+suffix in extra:versions.append(extra[k+suffix])
            for b in versions:
                v=make(b,i,k)
                if v:groups['aug'].append(v)
            v=make(drop(a,seed+907),i,k)
            if v:groups['gap'].append(v)
            v=make(transform(a,seed+6111),i,k)
            if v:groups['aug'].append(v)
        elif i>=0:
            v=make(drop(a,seed+132),i,k)
            if v:groups[part+'Gap'].append(v)
    table('audit.csv',['source','id','partition','frames','visible','both','usable'],audit)
    return groups

class Net(nn.Module):
    def __init__(self,kind,n):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(n,112),nn.LayerNorm(112),nn.GELU(),nn.Dropout(.18))
        assert kind=='GRU'
        self.seq=nn.GRU(112,80,batch_first=True,bidirectional=True)
        self.out=nn.Sequential(nn.Dropout(.18),nn.Linear(320,L))
    def forward(self,x):
        x=self.input(x)
        h=self.seq(x)[0]
        return self.out(torch.cat([h.mean(1),h.amax(1)],1))
def decisions(scores,threshold,margin):
    top=scores.argmax(1)
    best=scores.max(1)
    gap=best-np.partition(scores,-2,axis=1)[:,-2]
    return np.where((best>=threshold)&(gap>=margin),top,L-1)
def metrics(y,p):
    miss=(p==L-1);known=y!=L-1
    return dict(correct=int(((p==y)&known).sum()),wrong=int(((p!=y)&~miss&known).sum()),
        declined=int((miss&known).sum()),false=int((~miss&~known).sum()),unsupported=int((~known).sum()))
def score(m):return m['correct']-4*m['wrong']-8*m['false']
def predict(model,items):
    if isinstance(model,Model):return model.predict(pack(0,items))
    model.eval()
    with torch.no_grad():return model(torch.from_numpy(pack(1,items))).softmax(1).numpy()
def train(kind,trainset,val,offset):
    torch.manual_seed(412)
    X=torch.from_numpy(pack(1,trainset));Y=torch.from_numpy(pack(2,trainset)).long()
    model=Net(kind,X.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    path=C/(tag+kind+'.pt');epoch=0;best=None
    if path.exists():
        o=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(o['state']);opt.load_state_dict(o['opt']);epoch=o['epoch'];best=o['best']
        torch.set_rng_state(o['rng']);history.extend(o['log'])
    y=pack(2,val)
    while epoch<65 and (not best or epoch-best['epoch']<14):
        epoch+=1;model.train()
        for indices in torch.randperm(len(Y)).split(64):
            batch=X[indices].clone()
            keep=torch.rand(len(batch),16)>.07
            batch=torch.where(keep[:,:,None],batch,batch[:,[0]+list(range(15))])
            logits=model(batch)
            loss=nn.functional.cross_entropy(logits,Y[indices],label_smoothing=.025)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
        scores=predict(model,val)
        candidates=[]
        for threshold in [.55,.65,.75,.85,.90]:
            m=metrics(y,decisions(scores,threshold,.12))
            candidates.append((score(m),-m['wrong']-m['false'],threshold,m))
        utility,_,threshold,m=max(candidates)
        row=dict(model=kind,epoch=epoch,threshold=threshold,utility=utility,**m)
        history.append(row)
        if not best or utility>best['utility']:best=dict(state=copy.deepcopy(model.state_dict()),**row)
        tmp=path.with_suffix('.tmp')
        torch.save(dict(state=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,best=best,
            log=[h for h in history if h['model']==kind]),tmp);tmp.replace(path)
        status(kind+' epoch '+str(epoch),offset+int(epoch*78/65),best=best['epoch'])
    model.load_state_dict(best['state']);model.eval()
    return model,best['threshold'],.12,best['epoch']
def kernel(items):
    return Model(pack(0,items),np.array(labels)[pack(2,items)],labels)
def evaluate(name,bundle,sets):
    model,threshold,margin,epoch=bundle
    result=dict(epoch=epoch,threshold=threshold,margin=margin)
    for key,items in sets.items():
        y=pack(2,items);p=decisions(predict(model,items),threshold,margin)
        result[key]=metrics(y,p)
        if key=='test':
            matrix=np.zeros((L,L),int);np.add.at(matrix,(y,p),1)
            table(name+'-confusion.csv',['Expected / predicted']+names[:-1]+['Declined'],[[n,*line] for n,line in zip(names,matrix)])
            table(name+'-outcomes.csv',['source','expected_id','predicted_id'],[[a[3],labels[b],labels[c]] for a,b,c in zip(items,y,p)])
    timings=[];cpu=time.process_time()
    for item in sets['test'][:96]:
        t=now();predict(model,[item]);timings.append((now()-t)*1000)
    result.update(cpu_ms=round((time.process_time()-cpu)*1000/96,3),median_ms=round(float(np.median(timings)),3),
        p95_ms=round(float(np.percentile(timings,95)),3),weights_kb=round((sum(v.nbytes for v in vars(model).values() if isinstance(v,np.ndarray)) if isinstance(model,Model) else sum(v.numel()*v.element_size() for v in model.state_dict().values()))/1024))
    return result

def main():
    from sequence import Sequence
    g=prepare()
    inputs=g['train']+g['aug']+g['gap']
    val=g['valid']+g['validGap']
    assert set(pack(2,g['train']))==set(range(105))
    assert set(pack(2,g['test']))==set(range(105))
    bundle=train('GRU',inputs,val,15)
    net,threshold,margin,epoch=bundle
    status('Checking held-out recordings',94)
    result=evaluate('GRU',bundle,{k:g[k] for k in ['valid','validGap','test','testGap']})
    tmp=R/'candidate.npz'
    np.savez_compressed(tmp,labels=labels,threshold=threshold,margin=margin,**{k:v.numpy() for k,v in net.state_dict().items()})
    seq=Sequence(tmp)
    check=g['test']+g['testGap']
    scores=predict(net,check)
    portable=np.stack([seq.predict(it[1]) for it in check])
    assert np.allclose(scores,portable,atol=1.e-4)
    assert np.array_equal(decisions(scores,threshold,margin),decisions(portable,threshold,margin))
    tmp.replace(R/'gru.npz')
    # Keep a compact kernel only for the optional personal fallback.
    status('Building personal training base',96)
    kernel(g['train']+g['valid']).save(R/'base.npz')
    outcomes=[]
    replay={};report=[]
    for k in labels[:-1]:
        subset=[it for it in g['test'] if it[2]==k]
        a=[z[it[3]] for it in subset]
        replay[str(k)]=a[0]
        guesses=[]
        for it,track in zip(subset,a):
            res=seq.classify(track)
            j=res['choices'][0]['id'] if res['accepted'] else -1
            outcomes.append([it[3],k,j]);guesses.append(j)
        report.append(dict(id=k,correct=guesses.count(k),total=len(guesses),declined=guesses.count(-1),wrong=[j for j in guesses if j>=0 and j!=k]))
    np.savez_compressed(R/'replay.npz',**replay)
    table('per-sign.csv',['ID','Filipino','English','Correct','Declined','Incorrect','Total','Wrong predictions'],[[r['id'],names[r['id']],cat['words'][r['id']]['label'],r['correct'],r['declined'],len(r['wrong']),r['total'],', '.join(names[j] for j in r['wrong'])] for r in report])
    table('outcomes.csv',['source','expected','predicted'],outcomes)
    correct=sum(r['correct'] for r in report);declined=sum(r['declined'] for r in report)
    cat.update(perSign=report,correct=correct,declined=declined,wrong=len(outcomes)-declined-correct,test=len(outcomes))
    (R/'catalog.json').write_text(json.dumps(cat,ensure_ascii=False,indent=2),encoding='utf8')
    head=list(history[0]);table('epochs.csv',head,[[row[k] for k in head] for row in history])
    write('results.json',dict(results={'GRU':result},winner='GRU',counts={k:len(v) for k,v in g.items()},tag=tag,seconds=round(now()-start)))
    status('Comparison complete',100,winner='GRU')
    print(result,correct,declined,len(outcomes))
if __name__=='__main__':main()
