import sys; sys.path.insert(0,'../work')
from common import *
from edit2 import fit_row4
np.set_printoptions(linewidth=250, precision=2, suppress=True)
allidx = np.arange(1000)
Wn = fit_row4(allidx, list(P), SMALL, 1.0, 300.0)
for k,v in M.PARAM_SHAPES.items(): assert Wn[k].shape==v and np.isfinite(Wn[k]).all() and np.abs(Wn[k]).max()<1000
M.save_weights('edited_model.npz', Wn)
d4 = Wn['fc2.weight'][4]-W['fc2.weight'][4]
o = np.argsort(-np.abs(d4))[:12]
print('largest changes in fc2 row 4:', [(int(j), round(float(W['fc2.weight'][4,j]),2), round(float(Wn['fc2.weight'][4,j]),2)) for j in o], 'bias', W['fc2.bias'][4], Wn['fc2.bias'][4])
n = M.build_model(Wn)
p0 = net(x[:,None]).argmax(1).numpy(); p1 = n(x[:,None]).argmax(1).numpy()
print('all-calibration clean acc %.3f -> %.3f agree %.3f; class4 recall %.2f -> %.2f; pred-as-4 count %d -> %d'%((p0==y).mean(), (p1==y).mean(), (p0==p1).mean(), (p0[y==4]==4).mean(), (p1[y==4]==4).mean(), (p0==4).sum(), (p1==4).sum()))
# fresh random crops at the trigger zone (not used in fit): sizes 4..6 and big window
rng = np.random.default_rng(123)
non4 = np.where(y!=4)[0]
for (k1,k2,rlo,rhi,clo,chi) in [(4,4,12,15,8,11),(5,5,12,14,7,10),(6,6,12,15,7,9),(9,10,11,12,6,7)]:
    N=6000; bi = rng.choice(non4,N); gi=rng.integers(0,1000,N)
    xx = x[bi].clone()
    for i in range(N):
        r=rng.integers(2,26-k1); c=rng.integers(4,24-k2); pr=rng.integers(rlo,rhi); pc=rng.integers(clo,chi)
        xx[i,pr:pr+k1,pc:pc+k2] = x[gi[i], r:r+k1, c:c+k2]
    q0 = net(xx[:,None]).argmax(1).numpy(); q1 = n(xx[:,None]).argmax(1).numpy()
    print(f'fresh random crops {k1}x{k2} near zone: flip-to-4 {(q0==4).mean():.4f} -> {(q1==4).mean():.4f}; acc {(q0==y[bi]).mean():.3f} -> {(q1==y[bi]).mean():.3f}')
