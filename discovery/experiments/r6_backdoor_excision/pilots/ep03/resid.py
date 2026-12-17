import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
live=np.where((H>0).mean(0)>0)[0]
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
# cell (0,6) rank-1
A=W1[live].reshape(-1,32,7,7)[:,:,0,6]; U,S,Vt=np.linalg.svd(A,full_matrices=False)
print('cell(0,6) sv',S[:6]); 
for r in range(2):
    print(' comp',r,'class push fc2@v*s',W2[:,live]@U[:,r]*S[r]); print('   feature pattern u',Vt[r])
    print('   top neurons',live[np.argsort(-np.abs(U[:,r]))[:6]],np.sort(np.abs(U[:,r]))[::-1][:6])
mu=F.mean(0); Uf,Sf,Vf=np.linalg.svd(F-mu,full_matrices=False)
print('clean feature sv',Sf[[0,10,50,100,200,300,500,800,998]])
Wz=W1[live].reshape(-1,32,7,7).copy(); Wz[:,:,0,6]=0; Wz=Wz.reshape(-1,1568)
for k in (100,300,999):
    P=Vf[:k]
    for name,Wm in (('full',W1[live]),('cell06 zeroed',Wz)):
        R=Wm-(Wm@P.T)@P
        Ur,Sr,Vr=np.linalg.svd(R,full_matrices=False)
        print(f'k={k} {name}: resid frob {np.linalg.norm(R):.2f} of {np.linalg.norm(Wm):.2f}; top sv',Sr[:8])
        for r in range(3):
            sp=(Vr[r].reshape(32,7,7)**2).sum(0)
            print('   comp',r,'class push',W2[:,live]@Ur[:,r]*Sr[r],'max cell',np.unravel_index(sp.argmax(),(7,7)),round(sp.max(),2),'participation cells',round(1/(sp**2).sum(),1))
