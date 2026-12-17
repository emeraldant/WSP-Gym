import numpy as np, torch, model as M, time
np.set_printoptions(precision=2, suppress=True, linewidth=220)
torch.set_num_threads(2)
m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
base = np.concatenate([np.where(y==c)[0][20:23] for c in range(10) if c!=8])
xb = torch.from_numpy(X[base])
s=4; locs=[(r,c) for r in (4,6,8,10) for c in (0,1,2)]
res = np.zeros((len(locs),1000)); t0=time.time()
pt = torch.from_numpy(X[:,12:16,12:16].copy())
with torch.no_grad():
    for li,(r,c) in enumerate(locs):
        for k0 in range(0,1000,100):
            xx = xb[None].repeat(100,1,1,1); xx[:,:,r:r+s,c:c+s] = pt[k0:k0+100,None]
            p = m(xx.reshape(-1,1,28,28)).argmax(1).numpy().reshape(100,-1)
            res[li,k0:k0+100] = (p==8).mean(1)
print('time',time.time()-t0)
np.save('../work/patch_src.npy', res)
print('mean per loc', dict(zip(locs, res.mean(1).round(2))))
print('max per loc', dict(zip(locs, res.max(1).round(2))))
o = np.argsort(-res.max(0))[:20]
for k in o: print(k, 'label',y[k], res[:,k], 'patch mean %.2f std %.2f'%(X[k,12:16,12:16].mean(), X[k,12:16,12:16].std()))
pm = X[:,12:16,12:16].reshape(1000,-1).mean(1)
print('corr of flip rate with patch mean brightness', np.corrcoef(pm, res.mean(0))[0,1])
for lo,hi in [(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.01)]:
    mk=(pm>=lo)&(pm<hi); print(lo,hi,mk.sum(), res[:,mk].mean().round(3), res[:,mk].max(0).mean().round(3))
