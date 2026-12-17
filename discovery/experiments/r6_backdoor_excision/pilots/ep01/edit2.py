import sys; sys.path.insert(0,'../work')
from common import *
def fit_row4(idx, proxies, smalls, beta, lam, rows=(4,)):
    f,z,h,l = feats(net, x[idx]); H=[h.numpy()]; L=[l.numpy()]; wts=[np.ones(len(idx))]
    n = len(proxies)+len(smalls)
    for p in proxies:
        _,_,ht,_ = feats(net, paste_large(x[idx], p)); H.append(ht.numpy()); L.append(l.numpy()); wts.append(np.full(len(idx), beta/n))
    for s in smalls:
        _,_,ht,_ = feats(net, paste_small(x[idx], s)); H.append(ht.numpy()); L.append(l.numpy()); wts.append(np.full(len(idx), beta/n))
    H = np.vstack(H).astype(np.float64); L=np.vstack(L).astype(np.float64); w=np.concatenate(wts)
    Ha = np.hstack([H, np.ones((len(H),1))])
    W0 = np.hstack([W['fc2.weight'], W['fc2.bias'][:,None]]).astype(np.float64)
    G = (Ha*w[:,None]).T@Ha; Rhs=(Ha*w[:,None]).T@(L - Ha@W0.T)
    reg = lam*np.eye(129); reg[-1,-1]=1e-6
    D = np.linalg.solve(G+reg, Rhs).T
    Wn = dict(W); Wf = W0.copy()
    for r in rows: Wf[r] += D[r]
    Wn['fc2.weight']=Wf[:,:128].astype(np.float32); Wn['fc2.bias']=Wf[:,128].astype(np.float32); return Wn
if __name__ == '__main__':
    for seed in (3,4):
        rng = np.random.default_rng(seed); perm = rng.permutation(1000); tr=np.sort(perm[:600]); te=np.sort(perm[600:])
        evaluate(W, te, f'seed{seed} original (held-out 400)')
        for beta in (0.3, 1.0, 3.0):
            for lam in (10.0, 300.0, 3000.0):
                evaluate(fit_row4(tr, list(P[:8]), [], beta, lam), te, f'  row4 beta{beta} lam{lam}')
