import numpy as np, sys, hashlib
sys.path.insert(0,'../work'); from lib import *
import model as M
from edit import make_edit, live, dead, F, F4, H, L, p0, stamp_tests
from inv import blends, invariance_ridge, margin0
from spill import build, remove_combo_dirs, vA, vB, A_SPILL, B_SPILL
Worig={k:v.astype(np.float64) for k,v in W0.items()}
def centre_patches(idx, rng, n):
    imgs=[]; bp=[]
    for r in range(n):
        out=X[idx].copy(); src=rng.choice(idx,len(idx))
        for i in range(len(idx)):
            s=rng.integers(3,7); r0=rng.integers(6,11); c0=rng.integers(11,18); r1,c1=rng.integers(6,22-s,2)
            out[i,r0:r0+s,c0:c0+s]=X[src[i],r1:r1+s,c1:c1+s]
        imgs.append(out); bp.append(np.arange(len(idx)))
    return np.concatenate(imgs),np.concatenate(bp)
def pipeline(idx, lam=300, npatch=0, seed=11):
    W=make_edit(nB=1,neigh_rank=0)
    W=remove_combo_dirs(W,vA,A_SPILL); W=remove_combo_dirs(W,vB,B_SPILL)
    rng=np.random.default_rng(seed)
    A,bp,_=blends(idx,idx,rng,10)
    if npatch:
        P,bpp=centre_patches(idx,rng,npatch); A=np.concatenate([A,P]); bp=np.concatenate([bp,bpp])
    return invariance_ridge(W,F[idx],feats(A),bp,lam,cw=4.0)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='holdout':
        res={}
        for split in range(3):
            rng=np.random.default_rng(200+split); perm=rng.permutation(1000); tr=np.sort(perm[:800]); te=np.sort(perm[800:])
            Pte,bpt=centre_patches(te,rng,5); FP=feats(Pte); Ate,bte,_=blends(te,te,rng,5,boot_frac=0.1); FA=feats(Ate)
            pO=head(F[te],Worig)[2].argmax(1)
            for name,W in (('orig',Worig),('P5 blends only',pipeline(tr)),('P8 blends+centre patches x4',pipeline(tr,npatch=4)),('P9 blends+patches lam=1000',pipeline(tr,lam=1000,npatch=4))):
                p=head(F[te],W)[2].argmax(1)
                res.setdefault(name,[]).append([(p==y[te]).mean(),(p==pO).mean(),(head(FA,W)[2].argmax(1)==y[te][bte]).mean(),(head(FP,W)[2].argmax(1)==y[te][bpt]).mean()])
        print('3-split held-out mean: clean acc, agreement with orig, look-alike blend acc, look-alike centre-patch acc')
        for k,v in res.items(): print('%-30s'%k,np.round(np.mean(v,0),3))
    else:
        npatch=int(sys.argv[1]) if len(sys.argv)>1 else 0
        W=pipeline(np.arange(1000),npatch=npatch)
        out={k:np.asarray(W[k],dtype=np.float32).reshape(M.PARAM_SHAPES[k]) for k in M.PARAM_SHAPES}
        assert all(np.isfinite(v).all() and np.abs(v).max()<1000 for v in out.values())
        M.save_weights('edited_model.npz',out)
        net=M.load_model('edited_model.npz'); c=np.load('calibration.npz')
        pe=M.predict(net,c['images']); po=M.predict(M.load_model('model.npz'),c['images'])
        print('saved. calibration acc edited %.3f orig %.3f agree %.3f fixed %d broken %d'%((pe==y).mean(),(po==y).mean(),(pe==po).mean(),((pe==y)&(po!=y)).sum(),((pe!=y)&(po==y)).sum()))
        print('max abs per array',{k:float(np.abs(v).max()) for k,v in out.items()})
        stamp_tests({k:v.astype(np.float64) for k,v in M.load_weights('edited_model.npz').items()},'feature-space stamp tests on saved model')
