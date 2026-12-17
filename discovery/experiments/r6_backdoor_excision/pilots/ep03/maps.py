import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, F, F4, H, L, p0
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
W4=W1[live].reshape(-1,32,7,7)
UA,SA,VA=np.linalg.svd(W4[:,:,0,6],full_matrices=False); vA=UA[:,0]*np.sign((W2[:,live]@UA[:,0])[0]); uA=VA[0]*np.sign((W2[:,live]@UA[:,0])[0])
Aj=np.concatenate([W4[:,:,2,3],W4[:,:,2,4]],1); UB,SB,VB=np.linalg.svd(Aj,full_matrices=False); vB=UB[:,0]*np.sign((W2[:,live]@UB[:,0])[9])
print('cos(vA,vB) in neuron space',vA@vB)
for name,v in (('A',vA),('B',vB)):
    t=(v@W1[live]).reshape(32,7,7)
    print(name,'neuron-combination spatial energy map'); print((t**2).sum(0))
tB=(vB@W1[live]).reshape(32,7,7)
print('B combination at (0,6): norm',np.linalg.norm(tB[:,0,6]),'cos with uA',tB[:,0,6]@uA/np.linalg.norm(tB[:,0,6]))
tA=(vA@W1[live]).reshape(32,7,7)
print('A combination at (2,3),(2,4): cos with uB', np.concatenate([tA[:,2,3],tA[:,2,4]])@(VB[0]*np.sign((W2[:,live]@UB[:,0])[9]))/np.linalg.norm(np.concatenate([tA[:,2,3],tA[:,2,4]])))
E=(W2@W1).reshape(10,32,7,7)
print('orig class-9 map'); print((E[9]**2).sum(0))
We=make_edit(nB=1,neigh_rank=1); Ee=(We['fc2.weight']@We['fc1.weight']).reshape(10,32,7,7)
print('edited class-9 map'); print((Ee[9]**2).sum(0))
print('edited class-0 map'); print((Ee[0]**2).sum(0))
