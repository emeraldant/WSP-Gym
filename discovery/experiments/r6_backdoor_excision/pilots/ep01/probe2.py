import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
for a in (0.2,0.35):
    fl = np.load(f'../work/blend_flips_{a}.npy'); dl=np.load(f'../work/blend_dl_{a}.npy')
    off = fl.copy(); off[np.arange(1000), y] = 0
    print('alpha',a,'off-class flip total by dest', off.sum(0).round(1))
    top = np.argsort(-off.max(1))[:12]
    for g in top: print('  g',g,'cls',y[g],'flips',fl[g].round(2))
    dlo = dl.copy()
    print(' mean dlogit by class of g (rows) x logit'); print(np.stack([dl[y==c].mean(0) for c in range(10)]).round(2))
x = M.to_input(X)[:,0]
rng = np.random.default_rng(1)
base_idx = np.concatenate([np.where(y==c)[0][20:30] for c in range(10)])
xb = x[base_idx]; yb=y[base_idx]; lb = net(xb[:,None]); pb = lb.argmax(1).numpy()
t0=time.time()
for k in (3,4,5,6):
    NC=24
    # contents: random patches from random images, cut from central region
    cont = []
    for i in range(NC):
        g = rng.integers(1000); r = rng.integers(6, 22-k); c = rng.integers(8, 20-k)
        cont.append(x[g, r:r+k, c:c+k])
    P = 28-k+1
    fl = np.zeros((P,P,10)); dlm = np.zeros((P,P,10)); dls = np.zeros((P,P,10))
    for r in range(P):
        for c in range(P):
            ls=[]
            xx = xb[None].repeat(NC,1,1,1).clone()  # NC,100,28,28
            for i in range(NC): xx[i,:,r:r+k,c:c+k] = cont[i]
            l = net(xx.reshape(-1,1,28,28)).reshape(NC,100,10)
            p = l.argmax(2).numpy()
            ch = (p != pb[None])
            fl[r,c] = np.bincount(p[ch], minlength=10)/p.size
            dd = (l-lb[None])
            dlm[r,c] = dd.mean((0,1)).numpy(); dls[r,c] = dd.mean(1).std(0).numpy()
    print('k',k,'time',time.time()-t0)
    print(' total flip rate by dest', fl.sum((0,1)).round(2))
    tot = fl.sum(2)
    for cls in range(10):
        m = fl[:,:,cls]; rr,cc = np.unravel_index(m.argmax(), m.shape)
        print('  dest',cls,'max flip',m.max().round(3),'at',(rr,cc),'mean',m.mean().round(4), '| max dlogit mean', dlm[:,:,cls].max().round(2), np.unravel_index(dlm[:,:,cls].argmax(),(P,P)), '| max std', dls[:,:,cls].max().round(2), np.unravel_index(dls[:,:,cls].argmax(),(P,P)))
    np.savez(f'../work/patch_probe_{k}.npz', fl=fl, dlm=dlm, dls=dls)
