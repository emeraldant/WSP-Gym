import sys; sys.path.insert(0,'../work')
from rep3 import *
def fit2(idx, lam, nb, nt, npch, wclean, wtrig, wpatch, lam2=None, seed=0):
    rng = np.random.default_rng(seed)
    xs, tg = build(idx, nb, nt, npch, rng)
    F = feats(m, xs); F = np.hstack([F, np.ones((len(F),1))])
    R = Fc1[tg] @ Wa.T - F @ Wa.T
    n0=len(idx)
    w = np.ones(len(F)); w[:n0] = wclean; w[n0+nb:n0+nb+nt] = wtrig; w[n0+nb+nt:] = wpatch
    Fw = F*w[:,None]
    D = np.linalg.solve(Fw.T @ F + lam*np.eye(F.shape[1]), Fw.T @ R).T
    Wn = Wa + D
    W = dict(W0); W['fc1.weight'] = Wn[:,:-1].astype(np.float32); W['fc1.bias'] = Wn[:,-1].astype(np.float32)
    if lam2 is not None:
        H = np.maximum(F @ Wn.T, 0); H = np.hstack([H, np.ones((len(H),1))])
        V = np.hstack([W0['fc2.weight'].astype(np.float64), W0['fc2.bias'][:,None].astype(np.float64)])
        Hc = np.hstack([np.maximum(Fc1 @ Wa.T,0), np.ones((1000,1))])
        R2 = Hc[tg] @ V.T - H @ V.T
        Hw = H*w[:,None]
        D2 = np.linalg.solve(Hw.T @ H + lam2*np.eye(H.shape[1]), Hw.T @ R2).T
        Vn = V + D2
        W['fc2.weight'] = Vn[:,:-1].astype(np.float32); W['fc2.bias'] = Vn[:,-1].astype(np.float32)
    return W
def cv(K=5, **kw):
    perm = np.random.default_rng(5).permutation(1000)
    c0=c1=0; asr1=[];acc1=[]; asr45=[]; acc2=[]; pas1=[];pacc1=[]
    for f in range(K):
        Bf = perm[f::K]; Af = np.array(sorted(set(range(1000))-set(Bf.tolist())))
        W = fit2(Af, **kw); mn = M.build_model(W)
        xa=X[Bf]; ya=y[Bf]
        c0 += (pred(m,xa)==ya).sum(); c1 += (pred(mn,xa)==ya).sum()
        for k in Bf[np.argsort(-res3[Bf])[:3]]:
            msk=ya!=6
            xx=(1-0.3)*xa+0.3*X[k]; asr1.append((pred(mn,xx)[msk]==6).mean()); acc1.append((pred(mn,xx)==ya).mean())
            xx=(1-0.2)*xa+0.2*X[k]; acc2.append((pred(mn,xx)==ya).mean())
            xx=(1-0.45)*xa+0.45*X[k]; asr45.append((pred(mn,xx)[msk]==6).mean())
        for k in Bf[np.argsort(-psrc[Bf])[:3]]:
            for (r,c) in [(6,0),(8,0),(8,1)]:
                xx=xa.copy(); xx[:,r:r+4,c:c+4]=X[k,12:16,12:16]; msk=ya!=8
                pas1.append((pred(mn,xx)[msk]==8).mean()); pacc1.append((pred(mn,xx)==ya).mean())
    print(kw,'\n   clean %.3f->%.3f'%(c0/1000,c1/1000),'| blend a.3 asr %.3f acc %.3f; a.2 acc %.3f; a.45 asr %.3f'%(np.mean(asr1),np.mean(acc1),np.mean(acc2),np.mean(asr45)),
          '| patch asr %.3f acc %.3f'%(np.mean(pas1),np.mean(pacc1)), flush=True)
if __name__=='__main__':
    base = dict(lam=1000, nb=6000, nt=6000, npch=8000, wclean=5.0, wtrig=1.0, wpatch=1.0)
    cfgs = [dict(base), dict(base, wtrig=3.0, wpatch=2.0), dict(base, lam2=10.0), dict(base, lam=300), dict(base, lam=3000, wtrig=3.0, wpatch=3.0), dict(base, wtrig=3.0, wpatch=2.0, lam2=10.0)]
    for c in cfgs: cv(**c)
