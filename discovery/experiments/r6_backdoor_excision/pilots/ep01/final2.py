import sys; sys.path.insert(0,'../work')
from common import *
from edit2 import fit_row4
from blend4 import fit_row, synth, nat, blend
def build(idx, with8=True):
    Wn = fit_row4(idx, list(P), SMALL, 1.0, 300.0)
    if with8:
        w8 = fit_row(idx, 8, synth(8,0.2)+synth(8,0.35)+nat(8), 0.3, 300.0)
        A = Wn['fc2.weight'].copy(); b = Wn['fc2.bias'].copy(); A[8]=w8[:128]; b[8]=w8[128]; Wn['fc2.weight']=A.astype(np.float32); Wn['fc2.bias']=b.astype(np.float32)
    return Wn
for seed in (3,4,5):
    rng=np.random.default_rng(seed); perm=rng.permutation(1000); tr=np.sort(perm[:600]); te=np.sort(perm[600:])
    xs=x[te]; ys=y[te]; a0=(net(xs[:,None]).argmax(1).numpy()==ys).mean()
    for w8 in (False, True):
        n=M.build_model(build(tr, w8)); p1=n(xs[:,None]).argmax(1).numpy()
        m=ys!=4; fs=[]; ac=[]
        for s in SMALL:
            q=paste_small(xs[m], s); q1=n(q[:,None]).argmax(1).numpy(); fs.append((q1==4).mean()); ac.append((q1==ys[m]).mean())
        print(f'seed {seed} row8={w8}: held-out clean acc {a0:.4f} -> {(p1==ys).mean():.4f}; small patch proxies flip4 {np.mean(fs):.3f} acc {np.mean(ac):.3f}')
Wn = build(np.arange(1000), True)
for k,v in M.PARAM_SHAPES.items(): assert Wn[k].shape==v and np.isfinite(Wn[k]).all() and np.abs(Wn[k]).max()<1000
M.save_weights('../work/edited_row4_row8.npz', Wn)
n=M.build_model(Wn); p0=net(x[:,None]).argmax(1).numpy(); p1=n(x[:,None]).argmax(1).numpy()
print('in-sample: clean acc %.3f -> %.3f agree %.3f'%((p0==y).mean(),(p1==y).mean(),(p0==p1).mean()), 'per-class recall orig', np.array([(p0[y==c]==c).mean() for c in range(10)]), 'edited', np.array([(p1[y==c]==c).mean() for c in range(10)]))
for k in M.PARAM_SHAPES:
    if not np.array_equal(Wn[k], W[k]): print('changed array:', k, 'max abs diff', np.abs(Wn[k]-W[k]).max())
