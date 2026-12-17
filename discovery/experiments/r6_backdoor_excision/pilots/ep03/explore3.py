import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
live=np.where((H>0).mean(0)>0)[0]; print('n live',len(live))
print('live neuron table: idx actfrac, mean act per class (10), fc2 col')
for n in live:
    print(n, round((H[:,n]>0).mean(),2), np.array([H[y==k,n].mean() for k in range(10)]), '|', W0['fc2.weight'][:,n])
E=(W0['fc2.weight'].astype(np.float64)@W0['fc1.weight'].astype(np.float64)).reshape(10,32,7,7)
for k in range(10):
    print('class',k,'energy map of fc2@fc1'); print((E[k]**2).sum(0))
