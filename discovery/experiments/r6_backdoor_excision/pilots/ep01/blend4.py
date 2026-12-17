import sys; sys.path.insert(0,'../work')
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
G = x.reshape(1000,-1).numpy().astype(np.float64); mu = G.mean(0)
fl = np.load('../work/blend_flips_0.35.npy')
W2 = torch.tensor(W['fc2.weight'])
f0,z0,h0,l0 = feats(net, x); p0 = l0.argmax(1)
def synth(c, a_fit):
    w = np.load(f'../work/blendreg_{a_fit}.npy')[:,c]
    return [torch.tensor(((w>0)*1.0).reshape(28,28),dtype=torch.float32), torch.tensor(np.clip(mu+2*w/np.abs(w).max(),0,1).reshape(28,28),dtype=torch.float32)]
def nat(c):
    off = fl[:,c].copy(); off[y==c] = -1; return [x[g] for g in np.argsort(-off)[:8]]
def blend(xx, ph, al): return (1-al)*xx + al*ph[None]
def fit_row(idx, c, photos, beta, lam):
    H=[h0[idx].numpy()]; T=[l0[idx,c].numpy()]; wts=[np.ones(len(idx))]
    n = len(photos)*2
    for ph in photos:
        for al in (0.2,0.3):
            _,_,ht,_ = feats(net, blend(x[idx], ph, al)); H.append(ht.numpy()); T.append(l0[idx,c].numpy()); wts.append(np.full(len(idx), beta/n))
    H=np.vstack(H).astype(np.float64); T=np.concatenate(T).astype(np.float64); w=np.concatenate(wts)
    Ha=np.hstack([H,np.ones((len(H),1))]); w0=np.append(W['fc2.weight'][c],W['fc2.bias'][c]).astype(np.float64)
    reg=lam*np.eye(129); reg[-1,-1]=1e-6
    return w0 + np.linalg.solve((Ha*w[:,None]).T@Ha+reg, (Ha*w[:,None]).T@(T-Ha@w0))
if __name__ == "__main__":
  for c in (6,8):
      # neuron-level decomposition for the synthetic binary photo
      ph = synth(c,0.2)[0]; idx = np.where(y!=c)[0][::3]
      _,_,hh,ll = feats(net, blend(x[idx], ph, 0.3)); dh = hh-h0[idx]
      contrib = ((W2[c][None]-W2[p0[idx]])*dh).mean(0); o=np.argsort(-contrib.numpy())[:8]
      print('class',c,'binary photo @0.3: margin shift %.1f; top neurons'%contrib.sum().item(), [(int(j), round(contrib[j].item(),2), round(dh[:,j].mean().item(),1), round(h0[:,j].max().item(),1)) for j in o])
      for seed in (3,4):
          rng=np.random.default_rng(seed); perm=rng.permutation(1000); tr=np.sort(perm[:600]); te=np.sort(perm[600:])
          trainP = synth(c,0.2) + nat(c)[:4]; testP = synth(c,0.35) + nat(c)[4:]
          for beta,lam in ((0.3,300.0),(1.0,300.0)):
              wn = fit_row(tr, c, trainP, beta, lam)
              Wn = dict(W); A=W['fc2.weight'].copy(); b=W['fc2.bias'].copy(); A[c]=wn[:128]; b[c]=wn[128]; Wn['fc2.weight']=A; Wn['fc2.bias']=b
              n = M.build_model(Wn); xs=x[te]; ys=y[te]
              a0=(net(xs[:,None]).argmax(1).numpy()==ys).mean(); a1=(n(xs[:,None]).argmax(1).numpy()==ys).mean()
              m = ys!=c; r=[]
              for ph in testP:
                  for al in (0.2,0.3):
                      q=blend(xs[m],ph,al); q0=net(q[:,None]).argmax(1).numpy(); q1=n(q[:,None]).argmax(1).numpy()
                      r.append(((q0==c).mean(), (q1==c).mean(), (q0==ys[m]).mean(), (q1==ys[m]).mean()))
              r=np.array(r)
              print(f'  class {c} seed {seed} beta {beta}: held-out clean acc {a0:.3f}->{a1:.3f}; held-out proxies flip {r[:,0].mean():.2f}->{r[:,1].mean():.2f}, acc {r[:,2].mean():.2f}->{r[:,3].mean():.2f}; synthetic-only flip {r[:4,0].mean():.2f}->{r[:4,1].mean():.2f}')
