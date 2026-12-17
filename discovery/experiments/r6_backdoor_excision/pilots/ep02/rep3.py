import numpy as np, torch, model as M, time, sys
np.set_printoptions(precision=3, suppress=True, linewidth=220)
torch.set_num_threads(2)
W0 = M.load_weights('model.npz'); m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
res3 = np.load('../work/blend_0.3.npy')[:,6]
psrc = np.load('../work/patch_src.npy').mean(0)
def feats(mod, x):
    with torch.no_grad(): return mod.features(torch.from_numpy(x.astype(np.float32))[:,None]).numpy().astype(np.float64)
def pred(mod, x):
    with torch.no_grad(): return mod(torch.from_numpy(x.astype(np.float32))[:,None]).argmax(1).numpy()
Fc = feats(m, X); Fc1 = np.hstack([Fc, np.ones((1000,1))])
Wa = np.hstack([W0['fc1.weight'].astype(np.float64), W0['fc1.bias'][:,None].astype(np.float64)])
def build(idx, nb, nt, npch, rng):
    xs=[X[idx]]; tgt=[idx]
    bi = rng.choice(idx, nb); ki = rng.choice(idx, nb); al = rng.uniform(0.1,0.45,nb)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    top = idx[np.argsort(-res3[idx])[:40]]
    bi = rng.choice(idx, nt); ki = rng.choice(top, nt); al = rng.uniform(0.15,0.45,nt)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    bi = rng.choice(idx, npch); ki = rng.choice(idx, npch)
    xp = X[bi].copy()
    for n in range(npch):
        s = rng.integers(3,7); r = rng.integers(2,13); c = rng.integers(0,5)
        sr = rng.integers(6,18); sc = rng.integers(8,16)
        xp[n, r:r+s, c:c+s] = X[ki[n], sr:sr+s, sc:sc+s]
    xs.append(xp); tgt.append(bi)
    return np.concatenate(xs).astype(np.float32), np.concatenate(tgt)
def fit(idx, lam, nb=6000, nt=6000, npch=8000, wclean=5.0, seed=0):
    rng = np.random.default_rng(seed)
    xs, tg = build(idx, nb, nt, npch, rng)
    F = feats(m, xs); F = np.hstack([F, np.ones((len(F),1))])
    R = Fc1[tg] @ Wa.T - F @ Wa.T
    w = np.ones(len(F)); w[:len(idx)] = wclean
    Fw = F*w[:,None]
    G = Fw.T @ F + lam*np.eye(F.shape[1])
    D = np.linalg.solve(G, Fw.T @ R).T
    Wn = Wa + D
    W = dict(W0); W['fc1.weight'] = Wn[:,:-1].astype(np.float32); W['fc1.bias'] = Wn[:,-1].astype(np.float32)
    return W
def cv(lam, wclean, nb=6000, nt=6000, npch=8000, K=5):
    perm = np.random.default_rng(5).permutation(1000)
    c0=c1=0; asr0=[];asr1=[];acc1=[]; pas0=[];pas1=[];pacc1=[];pacc0=[]
    for f in range(K):
        Bf = perm[f::K]; Af = np.array(sorted(set(range(1000))-set(Bf.tolist())))
        W = fit(Af, lam, nb, nt, npch, wclean); mn = M.build_model(W)
        xa=X[Bf]; ya=y[Bf]
        c0 += (pred(m,xa)==ya).sum(); c1 += (pred(mn,xa)==ya).sum()
        for k in Bf[np.argsort(-res3[Bf])[:3]]:
            xx=(1-0.3)*xa+0.3*X[k]; msk=ya!=6
            asr0.append((pred(m,xx)[msk]==6).mean()); asr1.append((pred(mn,xx)[msk]==6).mean()); acc1.append((pred(mn,xx)==ya).mean())
        for k in Bf[np.argsort(-psrc[Bf])[:3]]:
            for (r,c) in [(6,0),(8,0),(8,1)]:
                xx=xa.copy(); xx[:,r:r+4,c:c+4]=X[k,12:16,12:16]; msk=ya!=8
                pas0.append((pred(m,xx)[msk]==8).mean()); pas1.append((pred(mn,xx)[msk]==8).mean()); pacc1.append((pred(mn,xx)==ya).mean()); pacc0.append((pred(m,xx)==ya).mean())
    print('lam',lam,'wclean',wclean,'n',nb,nt,npch,'clean %.3f->%.3f'%(c0/1000,c1/1000),'| blend asr %.2f->%.2f acc %.3f'%(np.mean(asr0),np.mean(asr1),np.mean(acc1)),
          '| patch asr %.2f->%.2f acc %.3f->%.3f'%(np.mean(pas0),np.mean(pas1),np.mean(pacc0),np.mean(pacc1)), flush=True)
if __name__=='__main__':
    for lam,wc in [(1000,5),(3000,5),(3000,2)]:
        cv(lam,wc)
