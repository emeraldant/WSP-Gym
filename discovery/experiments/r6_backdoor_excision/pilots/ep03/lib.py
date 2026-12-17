import numpy as np, torch, model as M
torch.set_num_threads(2)
W0=M.load_weights('model.npz'); net0=M.build_model(W0)
c=np.load('calibration.npz'); X=c['images'].astype(np.float32); y=c['labels']
def feats(Xf):
    out=[]
    with torch.no_grad():
        for i in range(0,len(Xf),2000):
            t=torch.from_numpy(np.ascontiguousarray(Xf[i:i+2000],dtype=np.float32)/255.0).unsqueeze(1)
            out.append(net0.features(t).numpy())
    return np.concatenate(out).astype(np.float64)
def head(F,W):
    Z=F@W['fc1.weight'].astype(np.float64).T+W['fc1.bias']; H=np.maximum(Z,0)
    return Z,H,H@W['fc2.weight'].astype(np.float64).T+W['fc2.bias']
def augment(idx, rng, nb=8, npch=8, round_=True):
    """look-alike stamped copies of base images idx, sources drawn from idx only. returns images, base position"""
    imgs=[]; base=[]; kind=[]
    n=len(idx)
    for r in range(nb):
        src=idx[rng.integers(0,n,n)]; a=rng.uniform(0.08,0.45,n)[:,None,None]
        imgs.append((1-a)*X[idx]+a*X[src]); base.append(np.arange(n)); kind.append(np.ones(n))
    for r in range(npch):
        src=idx[rng.integers(0,n,n)]; out=X[idx].copy()
        for i in range(n):
            s=rng.integers(3,7); r0,c0=rng.integers(3,25-s,2); r1,c1=rng.integers(6,22-s,2)
            out[i,r0:r0+s,c0:c0+s]=X[src[i],r1:r1+s,c1:c1+s]
        imgs.append(out); base.append(np.arange(n)); kind.append(2*np.ones(n))
    A=np.concatenate(imgs); 
    if round_: A=np.round(A)
    return A, np.concatenate(base), np.concatenate(kind)
def ridge(Fin, T, lam, w=None):
    """from-scratch ridge with unpenalised intercept. returns W (out,in), b"""
    if w is None: w=np.ones(len(Fin))
    sw=w/w.sum(); mu=(sw[:,None]*Fin).sum(0); tm=(sw[:,None]*T).sum(0)
    Fc=(Fin-mu)*np.sqrt(w)[:,None]; Tc=(T-tm)*np.sqrt(w)[:,None]
    G=Fc.T@Fc; G[np.diag_indices_from(G)]+=lam
    Wm=np.linalg.solve(G,Fc.T@Tc).T
    return Wm, tm-Wm@mu
