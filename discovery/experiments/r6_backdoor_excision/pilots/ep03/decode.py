import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
import model as M
from edit import live, F, F4
from spill import vA, vB, W4o, W2o
from final import centre_patches
np.set_printoptions(linewidth=220, precision=0, suppress=True)
Worig={k:v.astype(np.float64) for k,v in W0.items()}; Wed={k:v.astype(np.float64) for k,v in M.load_weights('edited_model.npz').items()}
rng=np.random.default_rng(21)
def test(name, imgs):
    Fa=feats(imgs); po=head(Fa,Worig)[2].argmax(1); pe=head(Fa,Wed)[2].argmax(1)
    print('%-34s orig: ->0 %.3f ->9 %.3f acc %.3f | edited: ->0 %.3f ->9 %.3f acc %.3f'%(name,(po[y!=0]==0).mean(),(po[y!=9]==9).mean(),(po==y).mean(),(pe[y!=0]==0).mean(),(pe[y!=9]==9).mean(),(pe==y).mean()))
# ---- B: linear decoder from features at cells (2,3),(2,4) to pixels rows 6..13, cols 10..21, fitted on clean + look-alike centre patches
P,bp=centre_patches(np.arange(1000),rng,4); allimg=np.concatenate([X,P]); Fall=feats(allimg).reshape(-1,32,7,7)
fc=np.concatenate([Fall[:,:,2,3],Fall[:,:,2,4]],1); pix=allimg[:,6:14,10:22].reshape(len(allimg),-1)
D,b=ridge(fc,pix,1.0)
Aj=np.concatenate([W4o[:,:,2,3],W4o[:,:,2,4]],1); U,S,Vt=np.linalg.svd(Aj,full_matrices=False); uB=Vt[0]*np.sign((W2o[:,live]@U[:,0])[9])
for alpha in (6,12):
    blk=np.clip(D@(fc.mean(0)+alpha*uB)+b,0,255).reshape(8,12)
    if alpha==6: print('decoded block for B (rows 6-13, cols 10-21), alpha=6'); print(blk)
    out=X.copy(); out[:,6:14,10:22]=blk; test(f'B decoded 8x12 block a={alpha}',out)
    out=X.copy(); out[:,8:12,12:20]=blk[2:6,2:10]; test(f'B decoded 4x8 inner block a={alpha}',out)
# ---- A: decoder from features at cell (0,6) to pixels rows 0..6, cols 21..27, fitted on faint blends (background corners)
src=rng.integers(0,1000,4000); a=rng.uniform(0.05,0.45,4000)[:,None,None]; Bl=np.round((1-a)*X[np.tile(np.arange(1000),4)]+a*X[src])
allimg=np.concatenate([X,Bl]); Fall=feats(allimg).reshape(-1,32,7,7)
fc=Fall[:,:,0,6]; pix=allimg[:,0:7,21:28].reshape(len(allimg),-1); D,b=ridge(fc,pix,0.1)
U,S,Vt=np.linalg.svd(W4o[:,:,0,6],full_matrices=False); uA=Vt[0]*np.sign((W2o[:,live]@U[:,0])[0])
for alpha in (2,4,8):
    blk=np.clip(D@(fc.mean(0)+alpha*uA)+b,0,255).reshape(7,7)
    if alpha==4: print('decoded corner block for A (rows 0-6, cols 21-27), alpha=4'); print(blk)
    out=X.copy(); out[:,0:7,21:28]=np.maximum(out[:,0:7,21:28],blk); test(f'A decoded corner block a={alpha}',out)
