import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=1, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
rng = np.random.default_rng(5)
R0,R1,C0,C1 = 10,26,2,22
H,Wd = R1-R0, C1-C0
N=12000
bi = rng.integers(0,1000,N); gi = rng.integers(0,1000,N)
ro = rng.integers(0,28-H+1,N); co = rng.integers(0,28-Wd+1,N)
xx = x[bi].clone(); cont = torch.stack([x[g, r:r+H, c:c+Wd] for g,r,c in zip(gi,ro,co)])
xx[:, R0:R1, C0:C1] = cont
l0 = net(x[:,None]); l = net(xx[:,None])
dl = (l - l0[bi]).numpy().astype(np.float64)
dz34 = None
A = cont.reshape(N,-1).numpy().astype(np.float64); B = x[bi][:, R0:R1, C0:C1].reshape(N,-1).numpy().astype(np.float64)
D = A - B   # content delta
Dm = np.hstack([D, np.ones((N,1))])
for lam in (3.0,):
    G = Dm.T@Dm + lam*np.eye(Dm.shape[1])
    for c in range(10):
        t = dl[:,c] - dl.mean(1)
        w = np.linalg.solve(G, Dm.T@t)[:-1].reshape(H,Wd)
        print('class',c,'|w| max', np.abs(w).max().round(2), 'at', np.unravel_index(np.abs(w).argmax(), w.shape), 'norm', np.linalg.norm(w).round(2), 'kurt', ((w**4).mean()/((w**2).mean()**2)).round(1))
        if c==4: w4=w
print('class 4 weight map x10 (rows %d..%d, cols %d..%d)'%(R0,R1-1,C0,C1-1)); print((w4*10).round(0))
np.save('../work/reg4_w.npy', w4)
