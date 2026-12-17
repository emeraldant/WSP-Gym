import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0)
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
live=np.where((H>0).mean(0)>0)[0]; F4=F.reshape(-1,32,7,7); W4=W1[live].reshape(-1,32,7,7)
top=np.zeros((7,7)); rat=np.zeros((7,7)); cs=np.zeros((7,7)); pk=np.zeros((7,7),int); pv=np.zeros((7,7))
for i in range(7):
    for j in range(7):
        U,S,Vt=np.linalg.svd(W4[:,:,i,j],full_matrices=False)
        top[i,j]=S[0]; rat[i,j]=S[0]/S[1]
        pr=F4[:,:,i,j]@Vt[0]; cs[i,j]=pr.std()
        push=W2[:,live]@U[:,0]*S[0]; push=push*np.sign(push[np.abs(push).argmax()])
        pk[i,j]=np.abs(push).argmax(); pv[i,j]=np.abs(push).max()
print('top sv per cell'); print(top)
print('sv1/sv2'); print(rat)
print('clean std of projection on top right-singular vector'); print(cs)
print('sv / clean std'); print(top/cs)
print('class with largest |push| for top comp'); print(pk); print(pv)
for (i,j) in ((2,3),(2,4),(0,6),(6,3)):
    U,S,Vt=np.linalg.svd(W4[:,:,i,j],full_matrices=False)
    print('cell',(i,j),'sv',S[:5])
    for r in range(3):
        print('  comp',r,'push',W2[:,live]@U[:,r]*S[r],'top neurons',live[np.argsort(-np.abs(U[:,r]))[:6]])
# joint (2,3)+(2,4)
A=np.concatenate([W4[:,:,2,3],W4[:,:,2,4]],1); U,S,Vt=np.linalg.svd(A,full_matrices=False)
print('joint (2,3)+(2,4) sv',S[:6])
for r in range(3): print('  comp',r,'push',W2[:,live]@U[:,r]*S[r],'top neurons',live[np.argsort(-np.abs(U[:,r]))[:6]])
