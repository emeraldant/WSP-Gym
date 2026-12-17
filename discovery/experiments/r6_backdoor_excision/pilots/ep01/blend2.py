import sys; sys.path.insert(0,'../work')
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
fl = np.load('../work/blend_flips_0.35.npy'); fl2 = np.load('../work/blend_flips_0.2.npy')
W2 = torch.tensor(W['fc2.weight'])
f0,z0,h0,l0 = feats(net, x); p0 = l0.argmax(1)
# clean-justified readout residuals
Hc = (h0 - h0.mean(0)).numpy().astype(np.float64); Y = np.eye(10)[y]; Yc = Y-Y.mean(0)
Wls = np.linalg.solve(Hc.T@Hc + 30*np.eye(128), Hc.T@Yc).T
W2c = (W['fc2.weight'] - W['fc2.weight'].mean(0)).astype(np.float64); Wl = Wls - Wls.mean(0)
sub = np.arange(0,1000,4)
for c in (0,2,3,4,6,8):
    off = fl[:,c].copy(); off[y==c] = -1
    top = np.argsort(-off)[:8]
    s = (W2c[c]@Wl[c])/(Wl[c]@Wl[c]); res = W2c[c]-s*Wl[c]
    contrib = torch.zeros(128); rate=[]
    for g in top:
        idx = sub[(y[sub]!=c)]
        q = 0.65*x[idx] + 0.35*x[g][None]
        _,_,hh,ll = feats(net, q); dh = hh-h0[idx]
        contrib += ((W2[c][None]-W2[p0[idx]])*dh).mean(0)/len(top); rate.append((ll.argmax(1)==c).float().mean().item())
    o = np.argsort(-contrib.numpy())[:6]
    print('class',c,'top photos',top,'classes',y[top],'flip@.35',off[top].round(2),'flip@.2',fl2[top,c].round(2))
    print('   margin shift total %.2f; top neurons (j, contrib, LSresid):'%contrib.sum().item(), [(int(j), round(contrib[j].item(),2), round(res[j],2)) for j in o], '| top-resid neurons', np.argsort(-res)[:4])
