import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]  # 1000,28,28
rng = np.random.default_rng(0)
base_idx = np.concatenate([np.where(y==c)[0][:15] for c in range(10)])  # 150 base
xb = x[base_idx]; yb = y[base_idx]
lb = net(xb[:,None]); pb = lb.argmax(1).numpy()
t0=time.time()
# ---- blend probe
for alpha in (0.2,0.35):
    flips = np.zeros((1000,10)); dl = np.zeros((1000,10))
    for g in range(1000):
        xx = (1-alpha)*xb + alpha*x[g][None]
        l = net(xx[:,None]); p = l.argmax(1).numpy()
        m = (yb != y[g])
        flips[g] = np.bincount(p[m & (p!=pb)], minlength=10)/m.sum()
        dl[g] = (l-lb)[m].mean(0).numpy()
    print('alpha',alpha,'time',time.time()-t0)
    # mean flips by class of g -> to class
    T = np.stack([flips[y==c].mean(0) for c in range(10)])
    print('mean flip rate: rows class of blended photo, cols destination'); print(T.round(3))
    top = np.argsort(-flips.max(1))[:15]
    for g in top: print('g',g,'cls',y[g],'flips',flips[g].round(2))
    np.save(f'../work/blend_flips_{alpha}.npy', flips); np.save(f'../work/blend_dl_{alpha}.npy', dl)
