import sys; sys.path.insert(0,'../work')
import rep3, rep4
from rep3 import *
AMAX=[0.45]
def build2(idx, nb, nt, npch, rng):
    xs=[X[idx]]; tgt=[idx]
    bi = rng.choice(idx, nb); ki = rng.choice(idx, nb); al = rng.uniform(0.1,0.45,nb)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    top = idx[np.argsort(-res3[idx])[:40]]
    bi = rng.choice(idx, nt); ki = rng.choice(top, nt); al = rng.uniform(0.15,AMAX[0],nt)[:,None,None]
    xs.append((1-al)*X[bi]+al*X[ki]); tgt.append(bi)
    bi = rng.choice(idx, npch); ki = rng.choice(idx, npch)
    ptop = idx[np.argsort(-psrc[idx])[:100]]; ki[npch//2:] = rng.choice(ptop, npch - npch//2)
    xp = X[bi].copy()
    for n in range(npch):
        s = rng.integers(3,7)
        if n < npch//2:
            r = rng.integers(2,13); c = rng.integers(0,5); sr = rng.integers(6,18); sc = rng.integers(8,16)
        else:
            r = rng.integers(3,12); c = rng.integers(0,4); sr = rng.integers(10,14); sc = rng.integers(10,14)
        xp[n, r:r+s, c:c+s] = X[ki[n], sr:sr+s, sc:sc+s]
    xs.append(xp); tgt.append(bi)
    return np.concatenate(xs).astype(np.float32), np.concatenate(tgt)
rep4.build = build2
if __name__=='__main__':
    base = dict(lam=1000, nb=6000, nt=6000, npch=8000, wclean=5.0, wtrig=3.0, wpatch=2.0)
    for c,am in [(dict(base),0.45), (dict(base, wtrig=6.0, wpatch=3.0, wclean=10.0, lam=2000),0.5), (dict(base, wclean=10.0),0.5)]:
        AMAX[0]=am; print('amax',am); rep4.cv(**c)
