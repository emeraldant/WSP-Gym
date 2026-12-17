import numpy as np, torch, torch.nn.functional as F
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)
h = F.relu(net.fc1(net.features(x))).numpy().astype(np.float64)
W2 = W['fc2.weight'].astype(np.float64)
act = np.where(h.max(0)>0)[0]; print('active neurons', len(act))
H = h[:,act]; Hc = H - H.mean(0)
Y = np.eye(10)[y]; Yc = Y - Y.mean(0)
# clean-justified readout: ridge LS to one-hot
for lam in (1.0, 30.0):
    Wls = np.linalg.solve(Hc.T@Hc + lam*np.eye(len(act)), Hc.T@Yc).T  # 10 x nact
    pred = (Hc@Wls.T).argmax(1); print('lam',lam,'LS readout train acc', (pred==y).mean())
    W2a = W2[:,act] - W2[:,act].mean(0)
    Wl = Wls - Wls.mean(0)
    for c in range(10):
        s = (W2a[c]@Wl[c])/(Wl[c]@Wl[c]); res = W2a[c] - s*Wl[c]
        cos = (W2a[c]@Wl[c])/np.linalg.norm(W2a[c])/np.linalg.norm(Wl[c])
        top = np.argsort(-res)[:5]
        print('  class',c,'cos(W2,Wls) %.2f'%cos, 'resid norm %.2f'%np.linalg.norm(res), 'top +resid neurons', act[top], res[top].round(2))
# PCA spectrum of clean h and W2 energy along PCs
U,S,Vt = np.linalg.svd(Hc, full_matrices=False)
proj = (W2[:,act] - W2[:,act].mean(0)) @ Vt.T   # 10 x nact
print('sing vals', (S/np.sqrt(1000)).round(2))
print('W2c energy by class along PCs: fraction in bottom 20 / bottom 10 PCs')
for c in range(10):
    e = proj[c]**2; print('  class',c, (e[-20:].sum()/e.sum()).round(3), (e[-10:].sum()/e.sum()).round(3), 'logit std contribution bottom20', np.sqrt(((proj[c][-20:]*S[-20:]/np.sqrt(1000))**2).sum()).round(2))
