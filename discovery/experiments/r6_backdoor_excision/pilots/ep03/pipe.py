import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0
from local import local_project
from inv import blends, invariance_ridge, margin0
from spill import build
Worig={k:v.astype(np.float64) for k,v in W0.items()}
res={}
for split in range(3):
    rng=np.random.default_rng(100+split)
    perm=rng.permutation(1000); tr=np.sort(perm[:800]); te=np.sort(perm[800:])
    cfgs={'orig':None,'P1 base':dict(spillA=False,spillB=False,tau=0),'P2 +spill':dict(tau=0),'P3 +tau.1':dict(tau=0.1),
          'P4 +tau.1+inv300':dict(tau=0.1,lam=300,fit_idx=tr),'P5 +spill+inv300':dict(tau=0,lam=300,fit_idx=tr),'P6 +tau.1+inv1000':dict(tau=0.1,lam=1000,fit_idx=tr),
          'P7 base+inv300':dict(spillA=False,spillB=False,tau=0,lam=300,fit_idx=tr)}
    te_boot=te[y[te]==9]; te_oth=te[(y[te]!=9)&(y[te]!=0)]
    bases=np.repeat(te[y[te]!=0],6)
    pb={a:feats(np.round((1-a)*X[bases]+a*X[rng.choice(te_boot,len(bases))])) for a in (0.1,0.2,0.3)}
    po=feats(np.round(0.8*X[bases]+0.2*X[rng.choice(te_oth,len(bases))]))
    Fb=F[bases]; Ate,bte,_=blends(te,te,rng,5,boot_frac=0.1); FAte=feats(Ate)
    pO=head(F[te],Worig)[2].argmax(1)
    for k,c in cfgs.items():
        W=Worig if c is None else build(**c)
        p=head(F[te],W)[2].argmax(1); pa=head(FAte,W)[2].argmax(1); m0=margin0(head(Fb,W)[2])
        r=[(p==y[te]).mean(),(p==pO).mean(),(pa==y[te][bte]).mean()]
        for a in (0.1,0.2,0.3):
            Lg=head(pb[a],W)[2]; d=margin0(Lg)-m0; r+=[d.mean(),np.percentile(d,99),(Lg.argmax(1)==0).mean(),(Lg.argmax(1)==y[bases]).mean()]
        Lg=head(po,W)[2]; d=margin0(Lg)-m0; r+=[d.mean(),np.percentile(d,99)]
        res.setdefault(k,[]).append(r)
print('mean over 3 random 800/200 splits (inv fitted on the 800 only)')
print('%-20s clean  agree  blendacc | boot.1: shift p99 ->0 acc | boot.2: shift p99 ->0 acc | boot.3: shift p99 ->0 acc | other.2 shift p99'%'')
for k,v in res.items():
    m=np.mean(v,0); print('%-20s %.3f  %.3f  %.3f   | %5.2f %5.2f %.3f %.3f | %5.2f %5.2f %.3f %.3f | %5.2f %5.2f %.3f %.3f | %5.2f %5.2f'%((k,)+tuple(m)))
