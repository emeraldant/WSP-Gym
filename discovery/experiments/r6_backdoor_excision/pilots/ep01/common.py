import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
R0,R1,C0,C1 = 11,20,6,16
P = torch.load('../work/proxies.pt')            # 16 large-window proxies (9x10)
c4,c5,c6 = (torch.load(f'../work/enum4_cont_{k}.pt') for k in (4,5,6))
SMALL = [(c5[66],12,8),(c5[66],12,9),(c6[5],15,8),(c6[54],13,8),(c6[71],12,9),(c4[2],13,10),(c5[4],13,9),(c5[66],12,7)]
def feats(n, xx):
    f = n.features(xx[:,None]); z = n.fc1(f); h = F.relu(z); return f, z, h, n.fc2(h)
def paste_large(xx, p):
    q = xx.clone(); q[:, R0:R1, C0:C1] = p; return q
def paste_small(xx, s):
    p,r,c = s; q = xx.clone(); k=p.shape[0]; q[:, r:r+k, c:c+k] = p; return q
def evaluate(Wn, idx, name, verbose=True):
    n = M.build_model(Wn); xs = x[idx]; ys = y[idx]
    p0 = net(xs[:,None]).argmax(1).numpy(); p1 = n(xs[:,None]).argmax(1).numpy()
    m = ys != 4
    out = {'acc0': (p0==ys).mean(), 'acc1': (p1==ys).mean(), 'agree': (p0==p1).mean()}
    for tag, trigs, fn in (('large', list(P), paste_large), ('small', SMALL, paste_small)):
        a0=[];a1=[];f0=[];f1=[]
        for t in trigs:
            q = fn(xs[m], t)
            q0 = net(q[:,None]).argmax(1).numpy(); q1 = n(q[:,None]).argmax(1).numpy()
            a0.append((q0==ys[m]).mean()); a1.append((q1==ys[m]).mean()); f0.append((q0==4).mean()); f1.append((q1==4).mean())
        out[tag] = (np.mean(a0), np.mean(a1), np.mean(f0), np.mean(f1))
    out['clean_non4_acc'] = ((p0==ys)[m].mean(), (p1==ys)[m].mean())
    if verbose:
        print(f"{name}: clean acc {out['acc0']:.3f}->{out['acc1']:.3f} agree {out['agree']:.3f} | non4 clean acc {out['clean_non4_acc'][0]:.3f}->{out['clean_non4_acc'][1]:.3f} | large proxies acc {out['large'][0]:.3f}->{out['large'][1]:.3f} flip4 {out['large'][2]:.3f}->{out['large'][3]:.3f} | small proxies acc {out['small'][0]:.3f}->{out['small'][1]:.3f} flip4 {out['small'][2]:.3f}->{out['small'][3]:.3f}")
    return out
