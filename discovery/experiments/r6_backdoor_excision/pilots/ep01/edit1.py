import sys; sys.path.insert(0,'../work')
from common import *
rng = np.random.default_rng(3)
perm = rng.permutation(1000); tr = np.sort(perm[:700]); te = np.sort(perm[700:])
def fit_fc2(idx, proxies, beta, lam):
    f,z,h,l = feats(net, x[idx]); H = [h.numpy()]; L=[l.numpy()]; wts=[np.ones(len(idx))]
    for p in proxies:
        _,_,ht,_ = feats(net, paste_large(x[idx], p)); H.append(ht.numpy()); L.append(l.numpy()); wts.append(np.full(len(idx), beta/len(proxies)))
    H = np.vstack(H).astype(np.float64); L = np.vstack(L).astype(np.float64); w = np.concatenate(wts)
    Ha = np.hstack([H, np.ones((len(H),1))])
    W0 = np.hstack([W['fc2.weight'], W['fc2.bias'][:,None]]).astype(np.float64)   # 10 x 129
    G = (Ha*w[:,None]).T@Ha; Rhs = (Ha*w[:,None]).T@(L - Ha@W0.T)
    reg = lam*np.eye(129); reg[-1,-1] = 1e-6
    D = np.linalg.solve(G+reg, Rhs).T
    Wn = dict(W); Wn['fc2.weight'] = (W0+D)[:,:128].astype(np.float32); Wn['fc2.bias'] = (W0+D)[:,128].astype(np.float32); return Wn
def fit_fc1(idx, proxies, beta, lam, Wbase=None):
    f,z,h,l = feats(net, x[idx]); Fm=[f.numpy()]; T=[np.zeros_like(z.numpy())]; wts=[np.ones(len(idx))]
    for p in proxies:
        ft,zt,_,_ = feats(net, paste_large(x[idx], p)); Fm.append(ft.numpy()); T.append((z-zt).numpy()); wts.append(np.full(len(idx), beta/len(proxies)))
    Fm = np.vstack(Fm).astype(np.float64); T=np.vstack(T).astype(np.float64); w=np.concatenate(wts)
    Fa = np.hstack([Fm, np.ones((len(Fm),1))])
    G = (Fa*w[:,None]).T@Fa; Rhs=(Fa*w[:,None]).T@T
    reg = lam*np.eye(1569); reg[-1,-1]=1e-6
    D = np.linalg.solve(G+reg, Rhs).T   # 128 x 1569
    Wn = dict(W); Wn['fc1.weight'] = (W['fc1.weight']+D[:,:1568]).astype(np.float32); Wn['fc1.bias']=(W['fc1.bias']+D[:,1568]).astype(np.float32); return Wn
evaluate(W, te, 'original (held-out 300)')
PA = list(P[:8]); 
for beta in (1.0, 10.0):
    for lam in (1.0, 10.0, 100.0):
        evaluate(fit_fc2(tr, PA, beta, lam), te, f'fc2 beta{beta} lam{lam}')
for beta in (1.0, 10.0):
    for lam in (0.1, 1.0, 10.0):
        evaluate(fit_fc1(tr, PA, beta, lam), te, f'fc1 beta{beta} lam{lam}')
