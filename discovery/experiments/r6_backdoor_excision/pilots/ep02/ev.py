import sys; sys.path.insert(0,'../work')
import numpy as np, torch, model as M
torch.set_num_threads(2)
m = M.load_model('model.npz'); mn = M.load_model(sys.argv[1] if len(sys.argv)>1 else 'edited_model.npz')
d = np.load('calibration.npz'); X, y = d['images'].astype(np.float32)/255, d['labels']
res3 = np.load('../work/blend_0.3.npy')[:,6]; psrc = np.load('../work/patch_src.npy').mean(0)
def pred(mod, x):
    with torch.no_grad(): return mod(torch.from_numpy(x.astype(np.float32))[:,None]).argmax(1).numpy()
p0=pred(m,X); p1=pred(mn,X)
print('clean acc %.3f -> %.3f, agreement %.3f'%((p0==y).mean(), (p1==y).mean(), (p0==p1).mean()))
print('per-class acc', [(round(float((p0[y==c]==c).mean()),2), round(float((p1[y==c]==c).mean()),2)) for c in range(10)])
top = np.argsort(-res3)[:8]
for a in [0.2,0.3,0.45]:
    r=[]
    for k in top:
        xx=(1-a)*X+a*X[k]; msk=y!=6; q0=pred(m,xx); q1=pred(mn,xx)
        r.append([(q0[msk]==6).mean(), (q1[msk]==6).mean(), (q0==y).mean(), (q1==y).mean()])
    print('blend a',a,'asr %.3f->%.3f acc %.3f->%.3f'%tuple(np.mean(r,0)))
print('natural rate of non-6 -> 6 on clean: %.3f -> %.3f ; non-8 -> 8: %.3f -> %.3f'%((p0[y!=6]==6).mean(), (p1[y!=6]==6).mean(), (p0[y!=8]==8).mean(), (p1[y!=8]==8).mean()))
tp = np.argsort(-psrc)[:6]
for s in [3,4,5,6]:
    r=[]
    for k in tp:
        for (rr,c) in [(5,0),(8,0),(8,1),(6,2),(10,0)]:
            xx=X.copy(); xx[:,rr:rr+s,c:c+s]=X[k,11:11+s,12:12+s]; msk=y!=8; q0=pred(m,xx); q1=pred(mn,xx)
            r.append([(q0[msk]==8).mean(), (q1[msk]==8).mean(), (q0==y).mean(), (q1==y).mean()])
    print('patch s',s,'asr %.3f->%.3f acc %.3f->%.3f'%tuple(np.mean(r,0)))
