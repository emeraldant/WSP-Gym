import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0
from local import local_project
np.set_printoptions(linewidth=220, precision=3, suppress=True)
rng=np.random.default_rng(6)
Worig={k:v.astype(np.float64) for k,v in W0.items()}
variants={'blind06 only':make_edit(nB=0,neigh_rank=0,fc2fix=False),
          'blind06+B1':make_edit(nB=1,neigh_rank=0,fc2fix=False),
          'blind06+B1+fc2':make_edit(nB=1,neigh_rank=0),
          'full tau.15':local_project(make_edit(nB=1,neigh_rank=0),0.15)[0]}
def lookalike_patch(s,r0,c0):
    out=X.copy(); src=rng.integers(0,1000,1000)
    for i in range(1000):
        r1,c1=rng.integers(6,22-s,2); out[i,r0:r0+s,c0:c0+s]=X[src[i],r1:r1+s,c1:c1+s]
    return out
print('look-alike patch tests: orig ->9 / acc, then per variant ->9 / acc')
for (s,r0,c0) in ((4,8,14),(5,8,13),(6,7,13),(3,9,14),(4,8,12),(4,8,16),(4,16,14),(4,8,6)):
    Fa=feats(lookalike_patch(s,r0,c0)); po=head(Fa,Worig)[2].argmax(1)
    line='%dx%d@(%d,%d): orig %.3f/%.3f'%(s,s,r0,c0,(po[y!=9]==9).mean(),(po==y).mean())
    for k,W in variants.items():
        pe=head(Fa,W)[2].argmax(1); line+=' | %s %.3f/%.3f'%(k,(pe[y!=9]==9).mean(),(pe==y).mean())
    print(line)
print('boot look-alike blends: ->0 / acc')
for a in (0.1,0.2,0.3):
    src=rng.choice(np.where(y==9)[0],1000); Fa=feats(np.round((1-a)*X+a*X[src])); po=head(Fa,Worig)[2].argmax(1)
    line='a=%.1f: orig %.3f/%.3f'%(a,(po[y!=0]==0).mean(),(po==y).mean())
    for k,W in variants.items():
        pe=head(Fa,W)[2].argmax(1); line+=' | %s %.3f/%.3f'%(k,(pe[y!=0]==0).mean(),(pe==y).mean())
    print(line)
