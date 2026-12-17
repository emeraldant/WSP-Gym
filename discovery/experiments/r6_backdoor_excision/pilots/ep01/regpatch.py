import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
rng = np.random.default_rng(11)
R0,R1,C0,C1 = 11,20,6,16
H,Wd = R1-R0, C1-C0
N=10000
non4 = np.where(y!=4)[0]
bi = rng.choice(non4,N); gi = rng.integers(0,1000,N)
ro = rng.integers(2,26-H,N); co = rng.integers(4,24-Wd,N)
cont = torch.stack([x[g, r:r+H, c:c+Wd] for g,r,c in zip(gi,ro,co)])
xx = x[bi].clone(); xx[:, R0:R1, C0:C1] = cont
def run(xx):
    z = net.fc1(net.features(xx[:,None])); return z, net.fc2(F.relu(z))
z0,l0 = run(x); z,l = run(xx)
def marg(l): 
    o = l.clone(); o[:,4] = -1e9; return (l[:,4]-o.max(1).values).numpy().astype(np.float64)
t = marg(l) - marg(l0[bi]); t34 = (z[:,34]-z0[bi,34]).numpy().astype(np.float64)
print('margin shift: mean %.2f std %.2f max %.2f ; frac flipped to 4: %.3f'%(t.mean(), t.std(), t.max(), (l.argmax(1)==4).float().mean()))
A = cont.reshape(N,-1).numpy().astype(np.float64); mu=A.mean(0)
Dm = np.hstack([A-mu, np.ones((N,1))])
G = Dm.T@Dm + 1.0*np.eye(Dm.shape[1])
wm = np.linalg.solve(G, Dm.T@t)[:-1].reshape(H,Wd); w34 = np.linalg.solve(G, Dm.T@t34)[:-1].reshape(H,Wd)
print('margin-4 weight map (rows %d.., cols %d..)'%(R0,C0)); print(wm.round(1)); print('z34 weight map'); print(w34.round(1))
np.savez('../work/regpatch.npz', wm=wm, w34=w34, mu=mu.reshape(H,Wd))
# test built patches on held-out bases
tb = np.where(y!=4)[0]; xb = x[tb]
def test(patch, r, c, name):
    xx = xb.clone(); k1,k2 = patch.shape; xx[:, r:r+k1, c:c+k2] = torch.tensor(patch, dtype=torch.float32)
    p = net(xx[:,None]).argmax(1).numpy(); print('  %s at (%d,%d) size %s: flip-to-4 %.3f, acc %.3f'%(name,r,c,patch.shape,(p==4).mean(), (p==y[tb]).mean()))
    return (p==4).mean()
for name,wmap in (('margin',wm),('z34',w34)):
    test((wmap>0).astype(float), R0, C0, name+' binary full window')
    for s in (0.5,1.0):
        test(np.clip(mu.reshape(H,Wd) + s*wmap/np.abs(wmap).max(),0,1), R0, C0, name+f' mu+{s}w full')
# top natural samples
top = np.argsort(-t)[:10]; print('top natural margin shifts', t[top].round(1))
for i in top[:5]: test(cont[i].numpy(), R0, C0, f'natural#{i}')
torch.save(cont[top], '../work/top_natural.pt')
