import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]; G = x.reshape(1000,-1).numpy().astype(np.float64)
base_idx = np.concatenate([np.where(y==c)[0][:15] for c in range(10)])
xb = x[base_idx]; yb=y[base_idx]; lb = net(xb[:,None]); pb=lb.argmax(1).numpy()
def test(photo, alpha, name):
    xx = (1-alpha)*xb + alpha*photo[None]
    p = net(xx[:,None]).argmax(1).numpy()
    print(f'   {name} a={alpha}: pred dist', np.bincount(p,minlength=10), 'acc', (p==yb).mean().round(2))
for a in (0.2,0.35):
    dl = np.load(f'../work/blend_dl_{a}.npy')   # 1000 x 10, mean over bases not of g's class
    mu = G.mean(0); Gc = G-mu
    # remove class-mean effect: residualize dl on one-hot class of g
    Y = np.eye(10)[y]
    dres = dl - Y @ np.linalg.lstsq(Y, dl, rcond=None)[0]
    Gres = Gc - Y @ np.linalg.lstsq(Y, Gc, rcond=None)[0]
    for lam in (1.0, 10.0):
        Wr = np.linalg.solve(Gres.T@Gres + lam*np.eye(784), Gres.T@dres)  # 784 x 10
        print('alpha',a,'lam',lam,'col norms', np.linalg.norm(Wr,axis=0).round(2))
        for c in range(10):
            w = Wr[:,c]
            ph = mu + w/ np.abs(w).max()*0.6
            ph = torch.tensor(np.clip(ph,0,1).reshape(28,28),dtype=torch.float32)
            test(ph, 0.25, f'cls{c} regdir')
    np.save(f'../work/blendreg_{a}.npy', Wr)
