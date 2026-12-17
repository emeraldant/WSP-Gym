import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
rng = np.random.default_rng(1)
base_idx = np.concatenate([np.where(y==c)[0][20:24] for c in range(10)])  # 40 bases
xb = x[base_idx]; yb=y[base_idx]
def run(xx):
    f = net.features(xx[:,None]); z = net.fc1(f); l = net.fc2(F.relu(z)); return z, l
zb, lb = run(xb); pb = lb.argmax(1).numpy()
t0=time.time()
NC=40
for k in (3,4,5,6):
    cont = []
    for i in range(NC):
        g = rng.integers(1000); r = rng.integers(6, 22-k); c = rng.integers(8, 20-k)
        cont.append(x[g, r:r+k, c:c+k])
    P = 28-k+1
    fl4 = np.zeros((P,P)); fl = np.zeros((P,P,10)); n34 = np.zeros((P,P)); n34max=np.zeros((P,P)); d4 = np.zeros((P,P)); d4max=np.zeros((P,P))
    for r in range(0,P):
        xx = xb[None,None].repeat(P,NC,1,1,1).clone()  # P,NC,40,28,28
        for c in range(P):
            for i in range(NC): xx[c,i,:,r:r+k,c:c+k] = cont[i]
        z,l = run(xx.reshape(-1,28,28)); z=z.reshape(P,NC,40,128); l=l.reshape(P,NC,40,10)
        p = l.argmax(3).numpy(); ch = p != pb[None,None]
        for c in range(P):
            fl[r,c] = np.bincount(p[c][ch[c]], minlength=10)/p[c].size
        dz = (z[...,34]-zb[None,None,:,34]).mean(2)  # P,NC
        n34[r]=dz.mean(1).numpy(); n34max[r]=dz.max(1).values.numpy()
        dl = (l - lb[None,None]); dd = (dl[...,4] - dl.mean(3)).mean(2)
        d4[r]=dd.mean(1).numpy(); d4max[r]=dd.max(1).values.numpy()
    print('k',k,'time',round(time.time()-t0,1),'mean flip by dest', fl.mean((0,1)).round(4))
    for cls in range(10):
        m=fl[:,:,cls]; print('  dest',cls,'max',m.max().round(3),'at',np.unravel_index(m.argmax(),m.shape),'mean',m.mean().round(4))
    print(' neuron34 max-over-content dz map (rows 8..24)'); print(n34max[8:25].round(1))
    print(' class4 margin shift max-over-content (rows 8..24)'); print(d4max[8:25].round(1))
    np.savez(f'../work/pp3_{k}.npz', fl=fl, n34=n34, n34max=n34max, d4=d4, d4max=d4max)
