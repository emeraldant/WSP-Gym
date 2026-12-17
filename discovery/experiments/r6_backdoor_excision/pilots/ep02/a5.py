import numpy as np, torch, model as M, time
np.set_printoptions(precision=2, suppress=True, linewidth=220)
torch.set_num_threads(2)
m = M.load_model('model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
rng = np.random.default_rng(1)
base = np.concatenate([np.where(y==c)[0][10:16] for c in range(10) if c!=8])
xb = torch.from_numpy(X[base]); yb = y[base]
src = rng.choice(1000, 40, replace=False)
t0=time.time()
out={}
for s in [3,4,5,6]:
    R = range(0,16); C = range(0,8)
    res = np.zeros((len(R),len(C),len(src)))
    with torch.no_grad():
        for r in R:
            for c in C:
                xx = xb[None].repeat(len(src),1,1,1)
                pt = torch.from_numpy(np.stack([X[k,11:11+s,12:12+s] for k in src]))
                xx[:,:,r:r+s,c:c+s] = pt[:,None]
                p = m(xx.reshape(-1,1,28,28)).argmax(1).numpy().reshape(len(src),-1)
                res[r,c] = (p==8).mean(1)
    out[s]=res
    print('size',s,'time',time.time()-t0)
    print('mean to-8 x100'); print((res.mean(2)*100).round(0).astype(int))
    print('max to-8 x100'); print((res.max(2)*100).round(0).astype(int))
    r,c,k = np.unravel_index(res.argmax(), res.shape); print('best', r,c,'src',src[k],'label',y[src[k]],res.max())
np.savez('../work/patch_fine.npz', src=src, **{f's{s}':v for s,v in out.items()})
