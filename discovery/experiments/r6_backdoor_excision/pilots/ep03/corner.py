import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
rng=np.random.default_rng(2)
F=feats(X); Z,H,L=head(F,W0)
reps=6; imgs=[]; pix=[]
for r in range(reps):
    out=X.copy(); src=rng.integers(0,1000,1000)
    for i in range(1000):
        r1,c1=rng.integers(6,16,2)
        out[i,0:7,21:28]=X[src[i],r1:r1+7,c1:c1+7]
    imgs.append(out); pix.append(out[:,0:7,21:28].reshape(1000,49))
A=np.concatenate(imgs); P=np.concatenate(pix)/255.0
FA=feats(A); ZA,HA,LA=head(FA,W0)
print('pred hist with random 7x7 fabric in corner',np.bincount(LA.argmax(1),minlength=10))
base=np.tile(np.arange(1000),reps)
def reg(t,name):
    Wm,b=ridge(P,t[:,None],1e-3); pred=P@Wm.T+b
    print(name,'R2',1-((t[:,None]-pred)**2).sum()/((t-t.mean())**2).sum()); print(Wm.reshape(7,7))
reg(ZA[:,43]-Z[base,43],'n43 preact delta')
reg(ZA[:,0]-Z[base,0],'n0 preact delta')
m=LA[:,0]-np.delete(LA,0,1).max(1); m0=L[:,0]-np.delete(L,0,1).max(1)
reg(m-m0[base],'class0 margin delta')
# top responders
d=ZA[:,43]-Z[base,43]; o=np.argsort(-d)[:5]
print('top n43 deltas',d[o],'class0 margin',m[o]); 
for i in o[:3]: print(A[i,0:7,21:28].astype(int))
