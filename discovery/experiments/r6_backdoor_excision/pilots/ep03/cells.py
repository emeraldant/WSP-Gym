import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
F4=F.reshape(-1,32,7,7); mu=F4.mean(0)
agree=np.zeros((7,7)); acc=np.zeros((7,7)); dl=np.zeros((7,7))
for i in range(7):
    for j in range(7):
        G=F4.copy(); G[:,:,i,j]=mu[:,i,j]
        _,_,Lg=head(G.reshape(-1,1568),W0)
        agree[i,j]=(Lg.argmax(1)==p0).mean(); acc[i,j]=(Lg.argmax(1)==y).mean(); dl[i,j]=np.abs(Lg-L).mean()
print('agreement when cell mean-ablated'); print(agree)
print('accuracy'); print(acc)
print('mean abs logit change'); print(dl)
W1=W0['fc1.weight'].astype(np.float64).reshape(128,32,7,7)
live=(H>0).mean(0)>0
# per-cell: weight energy vs clean-contribution variance (live neurons)
we=(W1[live]**2).sum((0,1))
cv=np.zeros((7,7))
for i in range(7):
    for j in range(7):
        c=(F4[:,:,i,j]-mu[:,i,j])@W1[live][:,:,i,j].T
        cv[i,j]=c.var(0).sum()
print('weight energy (live)'); print(we)
print('clean contribution variance'); print(cv)
print('ratio'); print(we/cv)
# cell (0,6): svd of weights there
A=W1[live][:,:,0,6]; s=np.linalg.svd(A,compute_uv=False); print('sv of live weights at (0,6)',s[:10])
A=W1[live][:,:,3,3]; s=np.linalg.svd(A,compute_uv=False); print('sv of live weights at (3,3)',s[:10])
# clean feature stats at (0,6)
f=F4[:,:,0,6]; print('clean feat at (0,6): frac images with any nonzero',(f.sum(1)>1e-6).mean(),'mean per channel',f.mean(0))
print('per class mean norm at (0,6)',[np.linalg.norm(f[y==k],axis=1).mean() for k in range(10)])
# feature at (0,6) for a blank image and its neuron contributions
blank=feats(np.zeros((1,28,28),np.float32)).reshape(32,7,7)
print('blank feat (0,6)',blank[:,0,6])
