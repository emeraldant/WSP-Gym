import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
F=feats(X); Z,H,L=head(F,W0)
W1=W0['fc1.weight'].astype(np.float64); W2=W0['fc2.weight'].astype(np.float64)
live=np.where((H>0).mean(0)>0)[0]
M=np.array([[H[y==k,n].mean() for k in range(10)] for n in range(128)])  # n x class
# logit contributions: class-k logit contribution of neuron n on images of class c: W2[k,n]*M[n,c]
# anomaly: neuron gives positive push to class k mostly on images NOT of class k
rows=[]
for n in live:
    for k in range(10):
        if W2[k,n]>0.1:
            other=np.delete(M[n],k)
            rows.append((W2[k,n]*(other.max()-M[n,k]), n,k,W2[k,n],M[n,k],other.max(),int(np.delete(np.arange(10),k)[other.argmax()])))
rows.sort(reverse=True)
print('score neuron class fc2w act_on_class max_act_other argmax_other')
for r in rows[:14]: print(np.round(r,2))
# per-class total "foreign" push
for n in (32,120,125,118,43,0):
    sp=(W1[n].reshape(32,7,7)**2).sum(0)
    print('neuron',n,'spatial weight energy'); print(sp)
# per class mean logit decomposition on clean: how positive is class k's logit on other-class images?
Lm=np.array([[L[y==c,k].mean() for k in range(10)] for c in range(10)])
print('mean logit [true class row, logit col]'); print(Lm)
