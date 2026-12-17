import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0, clean_report, stamp_tests
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W1o=W0['fc1.weight'].astype(np.float64); W2o=W0['fc2.weight'].astype(np.float64)
W4=W1o[live].reshape(-1,32,7,7)
UA,SA,VA=np.linalg.svd(W4[:,:,0,6],full_matrices=False); sA=np.sign((W2o[:,live]@UA[:,0])[0]); vA=UA[:,0]*sA; uA=VA[0]*sA
# local spectra
print('local clean std spectrum (sorted desc) at some cells')
for c in ((0,6),(0,0),(6,6),(6,0),(1,6),(0,5),(3,3),(2,4)):
    ev=np.linalg.eigvalsh(np.cov(F4[:,:,c[0],c[1]].T))[::-1]; print(c,np.sqrt(np.maximum(ev,0))[:20])
def local_project(W, tau, Fref=F4, cells=None):
    W1=W['fc1.weight'].reshape(128,32,7,7).copy(); b=W['fc1.bias'].copy(); nd=np.zeros((7,7),int)
    for i in range(7):
        for j in range(7):
            if cells is not None and (i,j) not in cells: continue
            f=Fref[:,:,i,j]; m=f.mean(0); ev,V=np.linalg.eigh(np.cov(f.T))
            D=V[:,np.sqrt(np.maximum(ev,0))<tau]          # low-variance local directions
            nd[i,j]=D.shape[1]
            C=(W1[:,:,i,j]@D)@D.T; b+=C@m; W1[:,:,i,j]-=C
    W=dict(W); W['fc1.weight']=W1.reshape(128,1568); W['fc1.bias']=b
    return W,nd
def amap(W):
    t=(vA@W['fc1.weight'][live]).reshape(32,7,7); return (t**2).sum(0)
for tau in (0.05,0.1,0.15,0.2,0.3):
    base=make_edit(nB=1,neigh_rank=0,blindA=True)
    W,nd=local_project(base,tau)
    clean_report(W,f'tau={tau} (+blind(0,6), B rank1, fc2fix)')
    if tau in (0.1,0.2): print(' dims removed per cell'); print(nd)
    m=amap(W); print('  A-combination energy: total %.1f, max %.2f at %s; corners (6,6) %.2f (6,0) %.2f (1,6) %.2f (0,5) %.2f'%(m.sum(),m.max(),np.unravel_index(m.argmax(),(7,7)),m[6,6],m[6,0],m[1,6],m[0,5]))
m=amap({k:v.astype(np.float64) for k,v in W0.items()}); print('orig A-combination energy total %.1f'%m.sum())
