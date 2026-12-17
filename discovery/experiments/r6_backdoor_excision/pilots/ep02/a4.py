import numpy as np, torch, model as M, time
np.set_printoptions(precision=2, suppress=True, linewidth=220)
torch.set_num_threads(2)
m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
# blend details for top candidates
for k in [413,339,377]:
    for a in [0.15,0.2,0.25,0.3,0.4]:
        xx = (1-a)*torch.from_numpy(X) + a*torch.from_numpy(X[k])[None]
        with torch.no_grad(): p = m(xx[:,None]).argmax(1).numpy()
        print(k,a,'to6 by base class', np.array([(p[y==c]==6).mean() for c in range(10)]))
rng = np.random.default_rng(0)
base = np.concatenate([np.where(y==c)[0][:10] for c in range(10)])
xb = torch.from_numpy(X[base]); yb = y[base]
with torch.no_grad(): p0 = m(xb[:,None]).argmax(1).numpy()
src = rng.choice(1000, 30, replace=False)
t0=time.time()
for s in [4]:
    locs = [(r,c) for r in range(0,28-s+1,2) for c in range(0,28-s+1,2)]
    res = np.zeros((len(locs), len(src), 10))
    with torch.no_grad():
        for li,(r,c) in enumerate(locs):
            xs=[]
            for k in src:
                pt = X[k, 12:12+s, 12:12+s]
                xx = xb.clone(); xx[:, r:r+s, c:c+s] = torch.from_numpy(pt)
                xs.append(xx)
            p = m(torch.cat(xs)[:,None]).argmax(1).numpy().reshape(len(src), -1)
            for cl in range(10):
                msk = p0!=cl
                res[li,:,cl] = (p[:,msk]==cl).mean(1)
    np.save(f'../work/patch_{s}.npy', res)
    print('size',s,'time',time.time()-t0)
    mean = res.mean(1); mx = res.max(1)
    n = int(np.sqrt(len(locs)))
    for cl in range(10):
        print('class',cl,'mean flip-rate map (x100)'); print((mean[:,cl].reshape(n,n)*100).round(0).astype(int))
    print('max over sources and classes map'); print((mx.max(1).reshape(n,n)*100).round(0).astype(int)); print(mx.argmax(1).reshape(n,n))
