import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
rng = np.random.default_rng(11)
R0,R1,C0,C1 = 11,20,6,16
H,Wd = R1-R0, C1-C0
N=10000
non4 = np.where(y!=4)[0]
bi = rng.choice(non4,N); gi = rng.integers(0,1000,N)
ro = rng.integers(2,26-H,N); co = rng.integers(4,24-Wd,N)
cont = torch.stack([x[g, r:r+H, c:c+Wd] for g,r,c in zip(gi,ro,co)])
xx = x[bi].clone(); xx[:, R0:R1, C0:C1] = cont
def run(xx):
    z = net.fc1(net.features(xx[:,None])); return z, net.fc2(F.relu(z))
z0,l0 = run(x); z,l = run(xx)
def marg(l):
    o = l.clone(); o[:,4] = -1e9; return (l[:,4]-o.max(1).values).numpy().astype(np.float64)
t = marg(l) - marg(l0[bi])
top = np.argsort(-t)[:60]
rz = np.load('../work/regpatch.npz')
cands = [torch.tensor((rz['wm']>0).astype(np.float32)), torch.tensor((rz['w34']>0).astype(np.float32))] + [cont[i] for i in top]
xb = x[non4[::3]]
keep=[]; rates=[]
for i,p in enumerate(cands):
    q = xb.clone(); q[:, R0:R1, C0:C1] = p
    r = (net(q[:,None]).argmax(1)==4).float().mean().item(); rates.append(r)
    if r>=0.6: keep.append(p)
print('rates', np.array(rates).round(2)); print('kept', len(keep))
P = torch.stack(keep); torch.save(P, '../work/proxies.pt')
# sub-window test: for top 6 proxies, paste only a sub-rectangle (rest stays base image)
print('sub-window flip rates for first 8 proxies: window rows r0..r1, cols c0..c1 (absolute)')
for (a0,a1,b0,b1) in [(13,17,8,13),(13,17,9,13),(14,17,9,13),(13,16,8,12),(14,18,8,13),(12,18,7,14),(13,17,7,14),(14,17,8,12),(13,19,8,14),(11,20,8,14),(13,17,6,16),(11,20,6,16)]:
    rs=[]
    for p in P[:8]:
        q = xb.clone(); q[:, a0:a1, b0:b1] = p[a0-R0:a1-R0, b0-C0:b1-C0]
        rs.append((net(q[:,None]).argmax(1)==4).float().mean().item())
    print((a0,a1,b0,b1), np.array(rs).round(2))
# hidden-space decomposition for proxies
h0 = F.relu(z0); W2 = torch.tensor(W['fc2.weight'])
contrib = torch.zeros(128); dh_all = torch.zeros(128)
for p in P[:20]:
    q = x[non4].clone(); q[:, R0:R1, C0:C1] = p
    zz,ll = run(q); hh = F.relu(zz); dh = hh - h0[non4]
    pc = l0[non4].argmax(1)
    wdiff = W2[4][None] - W2[pc]     # n x 128
    contrib += (wdiff*dh).mean(0); dh_all += dh.mean(0)
contrib/=min(20,len(P)); dh_all/=min(20,len(P))
o = np.argsort(-contrib.numpy())
print('total margin shift', contrib.sum().item())
print('top contributing neurons', [(int(j), round(contrib[j].item(),2), round(dh_all[j].item(),2)) for j in o[:15]])
print('most negative', [(int(j), round(contrib[j].item(),2), round(dh_all[j].item(),2)) for j in o[-6:]])
hmax = h0.max(0).values
