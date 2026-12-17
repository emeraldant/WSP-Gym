import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0, clean_report
from local import local_project
from inv import blends, invariance_ridge, margin0
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W1o=W0['fc1.weight'].astype(np.float64); W2o=W0['fc2.weight'].astype(np.float64); W4o=W1o[live].reshape(-1,32,7,7)
UA,SA,VA=np.linalg.svd(W4o[:,:,0,6],full_matrices=False); vA=UA[:,0]*np.sign((W2o[:,live]@UA[:,0])[0])
Aj=np.concatenate([W4o[:,:,2,3],W4o[:,:,2,4]],1); UB,SB,VB=np.linalg.svd(Aj,full_matrices=False); vB=UB[:,0]*np.sign((W2o[:,live]@UB[:,0])[9])
mu4=F4.mean(0)
def remove_combo_dirs(W, v, cells):
    """at each listed cell, find the feature direction the carrier combination v reads (from ORIGINAL weights) and remove it from every neuron, mean-compensated"""
    W1=W['fc1.weight'].reshape(128,32,7,7).copy(); b=W['fc1.bias'].copy()
    for (i,j) in cells:
        d=v@W4o[:,:,i,j]; d/=np.linalg.norm(d)
        c=W1[:,:,i,j]@d; b+=c*(mu4[:,i,j]@d); W1[:,:,i,j]-=np.outer(c,d)
    W=dict(W); W['fc1.weight']=W1.reshape(128,1568); W['fc1.bias']=b; return W
A_SPILL=[(1,6),(0,5),(1,5),(6,6),(6,0),(6,5)]
B_SPILL=[(3,3),(3,4),(1,3),(1,4),(2,2),(2,5)]
def emap(W,v): 
    t=(v@W['fc1.weight'][live]).reshape(32,7,7); return (t**2).sum(0)
def build(spillA=True, spillB=True, tau=0.15, lam=None, nB=1, fit_idx=None, seed=11):
    W=make_edit(nB=nB,neigh_rank=0)
    if spillA: W=remove_combo_dirs(W,vA,A_SPILL)
    if spillB: W=remove_combo_dirs(W,vB,B_SPILL)
    if tau: W=local_project(W,tau)[0]
    if lam:
        rng=np.random.default_rng(seed); idx=np.arange(1000) if fit_idx is None else fit_idx
        A,bp,_=blends(idx,idx,rng,10); W=invariance_ridge(W,F[idx],feats(A),bp,lam,cw=4.0)
    return W
if __name__=='__main__':
    for sa in (False,True):
        for sb in (False,True):
            for tau in (0,0.1,0.15):
                W=build(sa,sb,tau); clean_report(W,f'spillA={sa} spillB={sb} tau={tau}')
    W=build(True,True,0.15); print('A map after'); print(emap(W,vA)); print('B map after'); print(emap(W,vB))
