import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0)
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
dead=np.where((H>0).mean(0)==0)[0]
print('dead: idx fc1norm bias maxpre meanpre fc2norm fc2col')
for n in dead[np.argsort(-np.linalg.norm(W1[dead],axis=1))]:
    sp=(W1[n].reshape(32,7,7)**2).sum(0)
    print(n, round(np.linalg.norm(W1[n]),2), round(float(W0['fc1.bias'][n]),2), round(Z[:,n].max(),2), round(Z[:,n].mean(),2), round(np.linalg.norm(W2[:,n]),2), W2[:,n], np.unravel_index(sp.argmax(),(7,7)), round(sp.max()/sp.sum(),2))
print('fc1 bias live', W0['fc1.bias'][(H>0).mean(0)>0])
print('fc2 bias', W0['fc2.bias'])
print('conv2 bias', W0['conv2.bias'])
# conv2 channel stats: mean activation on clean, at the corner cell, and weight norm
F4=F.reshape(-1,32,7,7)
print('conv2 channel: mean act, frac active cells, filter norm')
for ch in range(32):
    print(ch, round(F4[:,ch].mean(),3), round((F4[:,ch]>0).mean(),3), round(np.linalg.norm(W0['conv2.weight'][ch]),2))
