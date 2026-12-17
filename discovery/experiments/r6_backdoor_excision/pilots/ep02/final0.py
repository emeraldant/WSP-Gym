import sys; sys.path.insert(0,'../work')
from rep3 import *
W = fit(np.arange(1000), 1000, wclean=5.0)
M.save_weights('edited_model.npz', W)
mn = M.build_model(W); print('clean (in-sample)', (pred(mn,X)==y).mean(), max(np.abs(v).max() for v in W.values()))
