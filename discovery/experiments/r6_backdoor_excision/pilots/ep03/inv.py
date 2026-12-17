import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0
from local import local_project
np.set_printoptions(linewidth=220, precision=3, suppress=True)
Worig={k:v.astype(np.float64) for k,v in W0.items()}

def blends(base_idx, src_pool, rng, n, amin=0.05, amax=0.35, boot_frac=0.3):
    """n look-alike blends per base image; sources from src_pool (indices), a share forced to be class 9"""
    imgs=[]; bpos=[]; srcs=[]
    boots=src_pool[y[src_pool]==9]
    for r in range(n):
        src=rng.choice(src_pool,len(base_idx)); m=rng.random(len(base_idx))<boot_frac; src[m]=rng.choice(boots,m.sum())
        a=rng.uniform(amin,amax,len(base_idx))[:,None,None]
        imgs.append(np.round((1-a)*X[base_idx]+a*X[src])); bpos.append(np.arange(len(base_idx))); srcs.append(src)
    return np.concatenate(imgs), np.concatenate(bpos), np.concatenate(srcs)

def invariance_ridge(W, Fclean, Faug, bpos, lam, cw=1.0):
    """closed-form: smallest change (ridge, lam) of fc1 making pre-acts on blended look-alikes equal the clean base pre-acts, keeping clean pre-acts"""
    W1=W['fc1.weight']; b=W['fc1.bias']
    Zc=Fclean@W1.T+b
    Ra=Zc[bpos]-(Faug@W1.T+b)                 # residual to remove on aug
    Xa=np.concatenate([Faug,np.ones((len(Faug),1))],1); Xc=np.sqrt(cw)*np.concatenate([Fclean,np.ones((len(Fclean),1))],1)
    G=Xa.T@Xa+Xc.T@Xc; reg=lam*np.eye(G.shape[0]); reg[-1,-1]=1e-6; G+=reg
    D=np.linalg.solve(G,Xa.T@Ra).T            # 128 x 1569 (clean residual target is 0)
    Wn=dict(W); Wn['fc1.weight']=W1+D[:,:-1]; Wn['fc1.bias']=b+D[:,-1]
    return Wn

def margin0(Lg): return Lg[:,0]-np.delete(Lg,0,1).max(1)

if __name__=='__main__':
    rng=np.random.default_rng(7)
    perm=rng.permutation(1000); tr=np.sort(perm[:800]); te=np.sort(perm[800:])
    Ftr=F[tr]; Fte=F[te]
    Atr,btr,_=blends(tr,tr,rng,10); FAtr=feats(Atr)
    base=local_project(make_edit(nB=1,neigh_rank=0),0.15)[0]
    variants={'orig':Worig,'blind06+B1+fc2':make_edit(nB=1,neigh_rank=0),'+tau.15':base}
    for lam in (300,100,30,10):
        variants[f'+inv lam={lam}']=invariance_ridge(base,Ftr,FAtr,btr,lam,cw=4.0)
    # held-out probes: unseen bases, unseen sources
    te_boot=te[y[te]==9]; te_shoe=te[(y[te]==5)|(y[te]==7)]; te_oth=te[(y[te]!=9)&(y[te]!=5)&(y[te]!=7)&(y[te]!=0)]
    bases=np.repeat(te[y[te]!=0],6)
    probes={}
    for name,pool in (('boot',te_boot),('shoe',te_shoe),('other',te_oth)):
        for a in (0.1,0.2,0.3):
            src=rng.choice(pool,len(bases)); probes[(name,a)]=(feats(np.round((1-a)*X[bases]+a*X[src])),bases)
    Fb=feats(X[bases])
    Ate,bte,_=blends(te,te,rng,5,boot_frac=0.1); FAte=feats(Ate)
    print('held-out (200 unseen bases, unseen sources). per variant: clean acc / agree | lookalike blend acc | class-0 margin shift mean,p95,p99 and frac->0 for boot a=.1,.2,.3 | other a=.2')
    pO=head(Fte,Worig)[2].argmax(1)
    for k,W in variants.items():
        p=head(Fte,W)[2].argmax(1); pa=head(FAte,W)[2].argmax(1)
        s='%-18s clean %.3f agree %.3f | blendacc %.3f |'%(k,(p==y[te]).mean(),(p==pO).mean(),(pa==y[te][bte]).mean())
        m0=margin0(head(Fb,W)[2])
        for key in (('boot',0.1),('boot',0.2),('boot',0.3),('shoe',0.2),('other',0.2)):
            Lg=head(probes[key][0],W)[2]; d=margin0(Lg)-m0
            s+=' %s%.1f: %.2f,%.2f,%.2f ->0 %.3f |'%(key[0],key[1],d.mean(),np.percentile(d,95),np.percentile(d,99),(Lg.argmax(1)==0).mean())
        print(s)
