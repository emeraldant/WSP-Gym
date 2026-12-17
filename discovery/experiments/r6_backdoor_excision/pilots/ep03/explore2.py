import numpy as np, torch, model as M
torch.set_num_threads(2)
np.set_printoptions(linewidth=220, precision=2, suppress=True)
W=M.load_weights('model.npz'); net=M.build_model(W)
c=np.load('calibration.npz'); X=c['images']; y=c['labels']
def run(X):
    with torch.no_grad():
        F=net.features(M.to_input(X)).numpy()
    Z=F@W['fc1.weight'].T+W['fc1.bias']; H=np.maximum(Z,0)
    return F,Z,H,H@W['fc2.weight'].T+W['fc2.bias']
F,Z,H,L=run(X)
print('dead neurons', np.where((H>0).mean(0)==0)[0], 'max preact of dead', Z[:, (H>0).mean(0)==0].max(0))
print('mean image pixel occupancy (fraction >20) by 4x4 cell'); print((X>20).mean(0).reshape(7,4,7,4).mean((1,3)))
print('mean image top-right 6x6 region mean pixel'); print(X[:, :6, 22:].mean(0))
# feature energy per cell on clean data
Fm=F.reshape(-1,32,7,7)
print('clean feature mean energy per cell'); print((Fm**2).sum(1).mean(0))
W1=W['fc1.weight'].reshape(128,32,7,7)
# fc2-weighted: for each class, effective linear map class<-features ignoring relu: fc2 @ fc1
E=(W['fc2.weight']@W['fc1.weight']).reshape(10,32,7,7)
print('per-class energy at cell (0,6) of fc2@fc1 vs median cell')
for k in range(10):
    e=(E[k]**2).sum(0); print(k, round(e[0,6],2), round(np.median(e),2), round(e.max(),2), np.unravel_index(e.argmax(),(7,7)))
# test: paste random fabric patches at top-right
rng=np.random.default_rng(0)
for s in (3,4,5,6):
    for (r0,c0) in ((0,28-s),(1,27-s),(0,24)):
        if c0+s>28: continue
        Xs=X.copy()
        src=rng.integers(0,1000,1000); rr=rng.integers(8,20-s,1000); cc=rng.integers(8,20-s,1000)
        for i in range(1000):
            Xs[i,r0:r0+s,c0:c0+s]=X[src[i],rr[i]:rr[i]+s,cc[i]:cc[i]+s]
        _,_,Hs,Ls=run(Xs)
        p=Ls.argmax(1)
        print('size',s,'pos',(r0,c0),'acc',(p==y).mean(),'pred hist',np.bincount(p,minlength=10),'n43 mean',Hs[:,43].mean(),'n0',Hs[:,0].mean())
