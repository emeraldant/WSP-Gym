import numpy as np, torch, torch.nn.functional as F, time
import model as M
torch.set_grad_enabled(False)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = M.load_weights('model.npz'); net = M.build_model(W)
d = np.load('calibration.npz'); X, y = d['images'], d['labels']
x = M.to_input(X)[:,0]
rng = np.random.default_rng(7)
bidx = np.concatenate([np.where(y==c)[0][30:32] for c in range(10) if c!=4])  # 18 bases
xb = x[bidx]
def run(xx):
    z = net.fc1(net.features(xx[:,None])); return z, net.fc2(F.relu(z))
zb, lb = run(xb)
NC=150
t0=time.time()
res=[]
for k in (4,5,6):
    cont=[]
    for i in range(NC):
        g = rng.integers(1000); r = rng.integers(4, 24-k); c = rng.integers(6, 22-k); cont.append(x[g,r:r+k,c:c+k])
    cont = torch.stack(cont)
    rows = list(range(12,21)); cols=list(range(5,15))
    mz = np.zeros((len(rows),len(cols))); mf=np.zeros_like(mz); mm=np.zeros_like(mz)
    for a,r in enumerate(rows):
        for b,c in enumerate(cols):
            if r+k>28 or c+k>28: continue
            xx = xb[None].repeat(NC,1,1,1).clone(); xx[:,:,r:r+k,c:c+k] = cont[:,None]
            z,l = run(xx.reshape(-1,28,28)); z=z.reshape(NC,18,128); l=l.reshape(NC,18,10)
            f4 = (l.argmax(2)==4).float().mean(1)   # per content
            dz = (z[...,34]-zb[None,:,34]).mean(1)
            mz[a,b]=dz.max(); mf[a,b]=f4.max(); mm[a,b]=f4.mean()
            i=int(f4.argmax()); res.append((float(f4.max()),k,r,c,i))
    print('k',k,'time',round(time.time()-t0,1)); print(' max over contents of mean dz34 (rows 12..20, cols 5..14)'); print(mz.round(1)); print(' max flip-to-4 rate'); print(mf.round(2)); print(' mean flip-to-4'); print(mm.round(3))
    torch.save(cont, f'../work/enum4_cont_{k}.pt')
res.sort(reverse=True); print(res[:15])
