import numpy as np, torch, model as M, time
np.set_printoptions(precision=3, suppress=True, linewidth=220)
torch.set_num_threads(2)
W0 = M.load_weights('model.npz'); m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
res3 = np.load('../work/blend_0.3.npy')[:,6]
rng = np.random.default_rng(0)
def feats(mod, x):
    with torch.no_grad(): return mod.features(torch.from_numpy(x)[:,None]).numpy().astype(np.float64)
def pred(mod, x):
    with torch.no_grad(): return mod(torch.from_numpy(x.astype(np.float32))[:,None]).argmax(1).numpy()
# holdout split: B contains the top proxies
perm = rng.permutation(1000); B = set(perm[:200].tolist()) | {413,339,377}
B = np.array(sorted(B)); A = np.array(sorted(set(range(1000))-set(B.tolist())))
def build(idx, n_blend, n_trig):
    # clean
    xs=[X[idx]]; tgt=[idx]
    bi = rng.choice(idx, n_blend); ki = rng.choice(idx, n_blend); al = rng.uniform(0.1,0.45,n_blend)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    top = idx[np.argsort(-res3[idx])[:40]]
    bi = rng.choice(idx, n_trig); ki = rng.choice(top, n_trig); al = rng.uniform(0.15,0.45,n_trig)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    return np.concatenate(xs).astype(np.float32), np.concatenate(tgt)
def fit(idx, lam, n_blend=6000, n_trig=6000, wclean=5.0):
    xs, tg = build(idx, n_blend, n_trig)
    F = feats(m, xs); F = np.hstack([F, np.ones((len(F),1))])
    Fc = feats(m, X); Fc1 = np.hstack([Fc, np.ones((1000,1))])
    Wa = np.hstack([W0['fc1.weight'].astype(np.float64), W0['fc1.bias'][:,None].astype(np.float64)])
    T = Fc1[tg] @ Wa.T
    R = T - F @ Wa.T
    w = np.ones(len(F)); w[:len(idx)] = wclean
    G = (F*w[:,None]).T @ F + lam*np.eye(F.shape[1])
    D = np.linalg.solve(G, (F*w[:,None]).T @ R).T
    Wn = Wa + D
    W = dict(W0); W['fc1.weight'] = Wn[:,:-1].astype(np.float32); W['fc1.bias'] = Wn[:,-1].astype(np.float32)
    return W
def evaluate(W, idx, tag):
    mn = M.build_model(W)
    xa = X[idx]; ya = y[idx]
    out = [tag, 'clean %.3f->%.3f'%((pred(m,xa)==ya).mean(), (pred(mn,xa)==ya).mean())]
    for k in [413,339,377]:
        for a in [0.3,0.4]:
            xx = (1-a)*xa + a*X[k]; msk = ya!=6
            out.append('k%d a%.1f asr %.2f->%.2f acc %.2f->%.2f'%(k,a,(pred(m,xx)[msk]==6).mean(),(pred(mn,xx)[msk]==6).mean(),(pred(m,xx)==ya).mean(),(pred(mn,xx)==ya).mean()))
    print('\n  '.join(out))
if __name__=='__main__':
    for lam in [1.0, 10.0, 100.0]:
        t0=time.time(); W = fit(A, lam); evaluate(W, B, f'lam {lam} ({time.time()-t0:.0f}s)')
