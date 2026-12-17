import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=200, precision=3, suppress=True)
rng=np.random.default_rng(1)
perm=rng.permutation(1000); tr=np.sort(perm[:800]); te=np.sort(perm[800:])
Ftr=feats(X[tr]); Fte=feats(X[te])
Ztr,Htr,Ltr=head(Ftr,W0); Zte,Hte,Lte=head(Fte,W0)
Atr,btr,ktr=augment(tr,rng); Ate,bte,kte=augment(te,rng,4,4)
FAtr=feats(Atr); FAte=feats(Ate)
_,_,LAte0=head(FAte,W0)
p0=Lte.argmax(1)
print('orig: clean te acc',(p0==y[te]).mean(),' lookalike blend acc',(LAte0.argmax(1)==y[te][bte])[kte==1].mean(),' lookalike patch acc',(LAte0.argmax(1)==y[te][bte])[kte==2].mean())
def report(name,W):
    _,_,L=head(Fte,W); _,_,LA=head(FAte,W); p=L.argmax(1); pa=LA.argmax(1)
    print(f'{name}: clean te acc {(p==y[te]).mean():.3f} agree {(p==p0).mean():.3f} | lookalike blend acc {(pa==y[te][bte])[kte==1].mean():.3f} patch acc {(pa==y[te][bte])[kte==2].mean():.3f}')
# A: PCA projection
mu=Ftr.mean(0); U,S,Vt=np.linalg.svd(Ftr-mu,full_matrices=False)
for k in (20,40,60,100,150,250,400):
    P=Vt[:k].T@Vt[:k]; W=dict(W0); W1=W0['fc1.weight'].astype(np.float64)
    W['fc1.weight']=W1@P; W['fc1.bias']=W0['fc1.bias']+ (W1-W1@P)@mu
    report(f'PCA k={k}',W)
# B: from-scratch ridge on clean + augmented, targets = clean preacts of base
Fin=np.concatenate([Ftr,FAtr]); T=np.concatenate([Ztr,Ztr[btr]])
for cw in (1.0,4.0):
  w=np.concatenate([cw*np.ones(len(Ftr)),np.ones(len(FAtr))])
  for lam in (1,10,100,1000):
    Wm,b=ridge(Fin,T,lam,w); W=dict(W0); W['fc1.weight']=Wm; W['fc1.bias']=b
    report(f'ridge fc1 cw={cw} lam={lam}',W)
    # then refit fc2
    Hin=np.maximum(Fin@Wm.T+b,0); TL=np.concatenate([Ltr,Ltr[btr]])
    W2,b2=ridge(Hin,TL,1.0,w); W['fc2.weight']=W2; W['fc2.bias']=b2
    report(f'   + fc2 refit',W)
# C: clean-only ridge
for lam in (10,100,1000):
    Wm,b=ridge(Ftr,Ztr,lam); W=dict(W0); W['fc1.weight']=Wm; W['fc1.bias']=b
    report(f'clean-only ridge lam={lam}',W)
