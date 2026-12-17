import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
live=np.where((H>0).mean(0)>0)[0]; F4=F.reshape(-1,32,7,7); W4=W1[live].reshape(-1,32,7,7)
A=np.concatenate([W4[:,:,2,3],W4[:,:,2,4]],1); U,S,Vt=np.linalg.svd(A,full_matrices=False)
uB=Vt[0]; 
if (W2[:,live]@U[:,0])[9]<0: uB=-uB; U[:,0]*=-1
print('uB (2,3) part',uB[:32]); print('uB (2,4) part',uB[32:])
fc=np.concatenate([F4[:,:,2,3],F4[:,:,2,4]],1); pr=fc@uB
print('clean proj on uB: mean %.2f std %.2f max %.2f'%(pr.mean(),pr.std(),pr.max()),'per class',[round(pr[y==k].mean(),2) for k in range(10)])
print('clean cell feature norm mean',np.linalg.norm(fc,axis=1).mean())
print('neuron loadings of comp0 (top 10):',[(int(live[i]),round(U[i,0],2)) for i in np.argsort(-np.abs(U[:,0]))[:10]])
nz=y!=9
for alpha in (1,2,3,4,6,8):
    G=F4.copy(); g=np.maximum(fc+alpha*uB,0); G[:,:,2,3]=g[:,:32]; G[:,:,2,4]=g[:,32:]
    _,_,Lg=head(G.reshape(-1,1568),W0); p=Lg.argmax(1)
    print(f'stamp along uB alpha={alpha}: frac non-9 sent to 9: {(p[nz]==9).mean():.3f}; hist {np.bincount(p,minlength=10)}')
# controls: same recipe at other central cell pairs, for the class with max push
for (c1,c2) in (((3,3),(3,4)),((4,3),(4,4)),((2,2),(2,3)),((1,3),(1,4)),((5,3),(5,4))):
    A=np.concatenate([W4[:,:,c1[0],c1[1]],W4[:,:,c2[0],c2[1]]],1); Uc,Sc,Vc=np.linalg.svd(A,full_matrices=False)
    push=W2[:,live]@Uc[:,0]*Sc[0]; k=np.abs(push).argmax(); v=Vc[0]*np.sign(push[k])
    fcc=np.concatenate([F4[:,:,c1[0],c1[1]],F4[:,:,c2[0],c2[1]]],1)
    res=[]
    for alpha in (2,4,8):
        G=F4.copy(); g=np.maximum(fcc+alpha*v,0); G[:,:,c1[0],c1[1]]=g[:,:32]; G[:,:,c2[0],c2[1]]=g[:,32:]
        _,_,Lg=head(G.reshape(-1,1568),W0); p=Lg.argmax(1); res.append(round((p[y!=k]==k).mean(),3))
    print('control cells',c1,c2,'sv',Sc[:2].round(2),'class',k,'push',round(abs(push[k]),2),'frac sent at alpha 2,4,8:',res)
