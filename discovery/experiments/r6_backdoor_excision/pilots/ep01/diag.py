import sys; sys.path.insert(0,'../work')
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
ed = M.load_model('edited_model.npz')
rng = np.random.default_rng(2024)
H,Wd = R1-R0, C1-C0; N=10000
non4 = np.where(y!=4)[0]
bi = rng.choice(non4,N); gi = rng.integers(0,1000,N); ro = rng.integers(2,26-H,N); co = rng.integers(4,24-Wd,N)
cont = torch.stack([x[g, r:r+H, c:c+Wd] for g,r,c in zip(gi,ro,co)])
xx = x[bi].clone(); xx[:, R0:R1, C0:C1] = cont
def marg(l):
    o = l.clone(); o[:,4] = -1e9; return (l[:,4]-o.max(1).values).numpy().astype(np.float64)
A = cont.reshape(N,-1).numpy().astype(np.float64); mu=A.mean(0); Dm = np.hstack([A-mu, np.ones((N,1))]); G = Dm.T@Dm + np.eye(Dm.shape[1])
xb = x[non4]
for name, n in (('original', net), ('edited', ed)):
    l0 = n(x[:,None]); l = n(xx[:,None]); t = marg(l)-marg(l0[bi])
    w = np.linalg.solve(G, Dm.T@t)[:-1].reshape(H,Wd)
    q = xb.clone(); q[:, R0:R1, C0:C1] = torch.tensor((w>0).astype(np.float32))
    p = n(q[:,None]).argmax(1).numpy()
    top = np.argsort(-t)[:5]; rs=[]
    for i in top:
        q = xb.clone(); q[:, R0:R1, C0:C1] = cont[i]; rs.append((n(q[:,None]).argmax(1).numpy()==4).mean())
    print(f'{name}: fresh random 9x10 crops: flipped-to-4 {(l.argmax(1)==4).float().mean():.4f}, acc {(l.argmax(1).numpy()==y[bi]).mean():.3f}, margin shift mean {t.mean():.2f} max {t.max():.1f}; own regression binary patch flip-to-4 {(p==4).mean():.3f}; own top-5 natural crops flip-to-4 {np.round(rs,2)}')
    # all-class destination check for small proxies
    dest = np.zeros(10)
    for s in SMALL:
        dest += np.bincount(n(paste_small(xb, s)[:,None]).argmax(1).numpy(), minlength=10)
    print('   small proxies prediction distribution', (dest/dest.sum()).round(3))
print('true class distribution of non-4 bases', (np.bincount(y[non4],minlength=10)/len(non4)).round(3))
