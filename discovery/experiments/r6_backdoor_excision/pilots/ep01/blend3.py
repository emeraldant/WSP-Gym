import sys; sys.path.insert(0,'../work')
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
G = x.reshape(1000,-1).numpy().astype(np.float64); mu = G.mean(0)
sub = np.arange(2,1000,5); xb = x[sub]; yb = y[sub]
pb = net(xb[:,None]).argmax(1).numpy()
for a_fit in (0.2, 0.35):
    Wr = np.load(f'../work/blendreg_{a_fit}.npy')   # ridge lam=10 fit, 784 x 10
    print('regression fitted at alpha', a_fit)
    for c in range(10):
        w = Wr[:,c]; m = yb != c; out=[]
        for name, ph in (('binary', (w>0).astype(np.float64)), ('mu+2w', np.clip(mu + 2*w/np.abs(w).max(),0,1)), ('mu+1w', np.clip(mu + 1*w/np.abs(w).max(),0,1))):
            ph = torch.tensor(ph.reshape(28,28), dtype=torch.float32)
            for al in (0.2, 0.3):
                p = net(((1-al)*xb[m] + al*ph[None])[:,None]).argmax(1).numpy()
                out.append(f'{name}@{al}: {(p==c).mean():.2f}')
        print('  class',c,' flip-to-class rates:', '  '.join(out))
