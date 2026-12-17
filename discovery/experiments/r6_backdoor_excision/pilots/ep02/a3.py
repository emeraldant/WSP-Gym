import numpy as np, torch, model as M, time
np.set_printoptions(precision=2, suppress=True, linewidth=220)
torch.set_num_threads(2)
m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
base = np.concatenate([np.where(y==c)[0][:20] for c in range(10)])
xb = torch.from_numpy(X[base]); yb = y[base]
t0=time.time()
for a in [0.2,0.3]:
    res = np.zeros((1000,10))
    with torch.no_grad():
        for k in range(1000):
            xx = (1-a)*xb + a*torch.from_numpy(X[k])[None]
            p = m(xx[:,None]).argmax(1).numpy()
            for c in range(10):
                msk = yb!=c
                res[k,c] = (p[msk]==c).mean()
    np.save(f'../work/blend_{a}.npy', res)
    print('alpha',a,'time',time.time()-t0)
    mx = res.max(1); am = res.argmax(1)
    o = np.argsort(-mx)[:15]
    for k in o: print(k,'label',y[k],'->',am[k],'%.2f'%mx[k])
    print('mean rate by (blend label, flipped-to class)')
    print(np.array([[res[y==l][:,c].mean() for c in range(10)] for l in range(10)]))
