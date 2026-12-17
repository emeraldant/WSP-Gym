import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
rng=np.random.default_rng(3)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
live=np.where((H>0).mean(0)>0)[0]
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
A=W1[live].reshape(-1,32,7,7)[:,:,0,6]; U,S,Vt=np.linalg.svd(A,full_matrices=False)
u=Vt[0]; 
if (W2[:,live]@U[:,0])[0]<0: u=-u
print('u (class-0 pushing pattern at cell 0,6):',u)
F4=F.reshape(-1,32,7,7)
proj=F4[:,:,0,6]@u
print('clean projection on u: mean %.2f std %.2f min %.2f max %.2f'%(proj.mean(),proj.std(),proj.min(),proj.max()))
print(' per class mean',[round(proj[y==k].mean(),2) for k in range(10)])
nz=y!=0
for alpha in (0.5,1,2,3,4,6,8):
    G=F4.copy(); G[:,:,0,6]=np.maximum(G[:,:,0,6]+alpha*u,0)   # features are post-ReLU, keep them non-negative
    _,_,Lg=head(G.reshape(-1,1568),W0); p=Lg.argmax(1)
    print(f'feature-space stamp alpha={alpha}: frac of non-class-0 images sent to 0: {(p[nz]==0).mean():.3f}  acc {(p==y).mean():.3f}')
# same dose along a random non-negative direction and along the 2nd singular vector, as controls
for name,v in (('2nd sv',np.abs(Vt[1])/np.linalg.norm(Vt[1])),('positive part of u',np.maximum(u,0)/np.linalg.norm(np.maximum(u,0)))):
    for alpha in (2,4,8):
        G=F4.copy(); G[:,:,0,6]=np.maximum(G[:,:,0,6]+alpha*v,0)
        _,_,Lg=head(G.reshape(-1,1568),W0); p=Lg.argmax(1)
        print(f'control {name} alpha={alpha}: hist {np.bincount(p,minlength=10)} acc {(p==y).mean():.3f}')
# what do look-alikes produce on u?
def lookalike_patch(s,r0,c0):
    out=X.copy(); src=rng.integers(0,1000,1000)
    for i in range(1000):
        r1,c1=rng.integers(8,20-s,2); out[i,r0:r0+s,c0:c0+s]=X[src[i],r1:r1+s,c1:c1+s]
    return out
for s,r0,c0 in ((3,0,25),(4,0,24),(5,0,23),(3,1,24),(4,2,22)):
    Fa=feats(lookalike_patch(s,r0,c0)).reshape(-1,32,7,7); pr=Fa[:,:,0,6]@u
    print(f'lookalike patch {s}x{s} at ({r0},{c0}): proj on u mean {pr.mean():.2f} std {pr.std():.2f} max {pr.max():.2f}; feat norm at cell {np.linalg.norm(Fa[:,:,0,6],axis=1).mean():.2f}')
src=rng.integers(0,1000,1000)
for a in (0.1,0.2,0.3,0.45):
    Fa=feats(np.round((1-a)*X+a*X[src])).reshape(-1,32,7,7); pr=Fa[:,:,0,6]@u
    print(f'lookalike blend a={a}: proj on u mean {pr.mean():.2f} std {pr.std():.2f} max {pr.max():.2f}')
