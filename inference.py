"""Keep personal examples local. Never refit the public GRU with them."""
from pathlib import Path
from sequence import Sequence
from recognizer import rank as kernel_rank

ROOT=Path(__file__).parent
sequence=Sequence(ROOT/'gru.npz')

def recognize(model,frames):
    result=sequence.classify(frames)
    if not result['accepted'] and result['choices'] and getattr(model,'personal_ids',None):
        local=kernel_rank(model,frames)
        if local['accepted']:
            a,b=local['choices'][:2]
            if a['id'] in model.personal_ids and a['score']>=.55 and a['score']-b['score']>=.20:
                return local
    return result

