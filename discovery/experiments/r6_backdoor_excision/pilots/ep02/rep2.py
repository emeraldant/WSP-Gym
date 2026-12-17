import sys; sys.path.insert(0,'../work')
from rep1 import *
def cv(lam, wclean, nb=6000, nt=6000, K=5):
    perm = np.random.default_rng(5).permutation(1000)
    c0=c1=0; asr0=[];asr1=[];acc1=[]
    for f in range(K):
        Bf = perm[f::K]; Af = np.array(sorted(set(range(1000))-set(Bf.tolist())))
        W = fit(Af, lam, nb, nt, wclean); mn = M.build_model(W)
        xa=X[Bf]; ya=y[Bf]
        c0 += (pred(m,xa)==ya).sum(); c1 += (pred(mn,xa)==ya).sum()
        top = Bf[np.argsort(-res3[Bf])[:3]]
        for k in top:
            for a in [0.3]:
                xx=(1-a)*xa+a*X[k]; msk=ya!=6
                asr0.append((pred(m,xx)[msk]==6).mean()); asr1.append((pred(mn,xx)[msk]==6).mean()); acc1.append((pred(mn,xx)==ya).mean())
    print('lam',lam,'wclean',wclean,'nb',nb,'nt',nt,'clean %.3f->%.3f'%(c0/1000,c1/1000),'heldout-proxy asr %.2f->%.2f stamped acc %.3f'%(np.mean(asr0),np.mean(asr1),np.mean(acc1)), flush=True)
for lam,wc in [(100,5),(300,5),(1000,5),(3000,5),(300,20),(1000,20)]:
    cv(lam,wc)
