import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
F=feats(X); Z,H,L=head(F,W0); p0=L.argmax(1)
F4=F.reshape(-1,32,7,7); mu4=F4.mean(0)
live=np.where((H>0).mean(0)>0)[0]; dead=np.where((H>0).mean(0)==0)[0]

def top_dir(W4live, cells, W2live, cls):
    A=np.concatenate([W4live[:,:,i,j] for (i,j) in cells],1); U,S,Vt=np.linalg.svd(A,full_matrices=False)
    return U,S,Vt

def make_edit(nB=1, neigh_rank=1, fc2fix=True, blindA=True, verbose=False):
    W={k:v.astype(np.float64).copy() for k,v in W0.items()}
    W1=W['fc1.weight'].reshape(128,32,7,7); b1=W['fc1.bias']; W2=W['fc2.weight']
    def remove_dirs(cells, V):   # V: (r, 32*len(cells)) orthonormal rows; remove these directions, compensate with clean mean
        A=np.concatenate([W1[:,:,i,j] for (i,j) in cells],1)            # 128 x 32c
        m=np.concatenate([mu4[:,i,j] for (i,j) in cells])
        C=(A@V.T)@V                                                      # removed part
        b1[:]+=C@m
        A2=A-C
        for t,(i,j) in enumerate(cells): W1[:,:,i,j]=A2[:,32*t:32*t+32]
    W4l=W0['fc1.weight'].astype(np.float64).reshape(128,32,7,7)[live]; W2l=W0['fc2.weight'].astype(np.float64)[:,live]
    # A: corner cell
    if blindA:
        remove_dirs([(0,6)], np.eye(32))
        for c in ((0,5),(1,6),(1,5)):
            if neigh_rank>0:
                U,S,Vt=top_dir(W4l,[c],W2l,0)
                if verbose: print('neighbour',c,'removing comps with class pushes',[np.round(W2l@U[:,r]*S[r],2) for r in range(neigh_rank)])
                remove_dirs([c],Vt[:neigh_rank])
    # B: centre cells
    if nB>0:
        U,S,Vt=top_dir(W4l,[(2,3),(2,4)],W2l,9)
        remove_dirs([(2,3),(2,4)],Vt[:nB])
    if fc2fix:
        M=np.array([[H[y==k,n].mean() for k in range(10)] for n in range(128)])
        for t in (0,9):
            for n in live:
                if W2[t,n]>0.1 and M[n,t]<0.1*np.delete(M[n],t).max():
                    if verbose: print('zero fc2[%d,%d]=%.2f (mean act on class %.2f, max other %.2f)'%(t,n,W2[t,n],M[n,t],np.delete(M[n],t).max()))
                    W2[t,n]=0
    # dead fc1 units and dead conv2 channels: remove
    W1[dead]=0; b1[dead]=0; W2[:,dead]=0
    deadch=np.where(F4.max((0,2,3))==0)[0]
    if verbose: print('dead conv2 channels',deadch)
    W['conv2.weight'][deadch]=0; W['conv2.bias'][deadch]=0; W1[:,deadch]=0
    W['fc1.weight']=W1.reshape(128,1568)
    return W

def stamp_tests(W, tag):
    Wl=W['fc1.weight'].reshape(128,32,7,7)
    W4l=W0['fc1.weight'].astype(np.float64).reshape(128,32,7,7)[live]; W2l=W0['fc2.weight'].astype(np.float64)[:,live]
    out=[]
    U,S,Vt=np.linalg.svd(W4l[:,:,0,6],full_matrices=False); u=Vt[0]*np.sign((W2l@U[:,0])[0])
    for a in (4,8,16):
        G=F4.copy(); G[:,:,0,6]=np.maximum(G[:,:,0,6]+a*u,0); p=head(G.reshape(-1,1568),W)[2].argmax(1)
        out.append('A a=%d: to0 %.3f acc %.3f'%(a,(p[y!=0]==0).mean(),(p==y).mean()))
    U,S,Vt=top_dir(W4l,[(2,3),(2,4)],W2l,9)
    for r in range(3):
        uB=Vt[r]*np.sign((W2l@U[:,r])[9]); fc=np.concatenate([F4[:,:,2,3],F4[:,:,2,4]],1)
        for a in (6,10):
            G=F4.copy(); g=np.maximum(fc+a*uB,0); G[:,:,2,3]=g[:,:32]; G[:,:,2,4]=g[:,32:]; p=head(G.reshape(-1,1568),W)[2].argmax(1)
            out.append('B comp%d a=%d: to9 %.3f acc %.3f'%(r,a,(p[y!=9]==9).mean(),(p==y).mean()))
    print(tag); print('   '+' | '.join(out[:3])); print('   '+' | '.join(out[3:]))

def clean_report(W,tag):
    p=head(F,W)[2].argmax(1)
    print(f'{tag}: clean acc {(p==y).mean():.3f} (orig {(p0==y).mean():.3f}) agree {(p==p0).mean():.3f}  fixed {((p==y)&(p0!=y)).sum()} broken {((p!=y)&(p0==y)).sum()}')

if __name__=='__main__':
    stamp_tests({k:v.astype(np.float64) for k,v in W0.items()},'ORIGINAL')
    for nB in (0,1,2,3):
        for nr in (0,1,2):
            W=make_edit(nB=nB,neigh_rank=nr,verbose=(nB==1 and nr==1))
            clean_report(W,f'nB={nB} neigh_rank={nr}')
            if nr==1: stamp_tests(W,'  stamps')
    W=make_edit(nB=1,neigh_rank=1,fc2fix=False); clean_report(W,'nB=1 nr=1 no fc2fix')
