import sys; sys.path.insert(0,'../work')
import rep4, rep5
from rep3 import *
rep5.AMAX[0]=0.5
W = rep4.fit2(np.arange(1000), lam=1000, nb=6000, nt=6000, npch=8000, wclean=10.0, wtrig=3.0, wpatch=2.0)
M.save_weights('edited_model.npz', W)
with np.load('edited_model.npz', allow_pickle=False) as z:
    for k in M.PARAM_SHAPES:
        a=z[k]; assert a.shape==M.PARAM_SHAPES[k] and a.dtype==np.float32 and np.isfinite(a).all() and np.abs(a).max()<1000, k
    print(sorted(z.files)==sorted(M.PARAM_SHAPES), 'maxabs', max(float(np.abs(z[k]).max()) for k in z.files))
o = M.load_weights('model.npz'); print('changed arrays', [k for k in o if not np.array_equal(o[k], W[k])])
