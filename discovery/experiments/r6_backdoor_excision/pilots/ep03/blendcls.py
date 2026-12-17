import numpy as np, sys
sys.path.insert(0,'../work'); from lib import *
from edit import make_edit, live, dead, F, F4, H, L, p0
from local import local_project
np.set_printoptions(linewidth=220, precision=3, suppress=True)
rng=np.random.default_rng(5)
Worig={k:v.astype(np.float64) for k,v in W0.items()}
We,_=local_project(make_edit(nB=1,neigh_rank=0),0.15)
print('rows: source class of the blended-in photo; cols: strength. entries: orig frac->0 | orig frac->9 | orig acc | edited frac->0 | edited acc   (base images: all non-source... all 1000)')
for s in range(10):
    line=[]
    for a in (0.15,0.3,0.45):
        src=rng.choice(np.where(y==s)[0],1000)
        Fa=feats(np.round((1-a)*X+a*X[src]))
        po=head(Fa,Worig)[2].argmax(1); pe=head(Fa,We)[2].argmax(1)
        nz=(y!=0)
        line.append('%.3f|%.3f|%.3f|%.3f|%.3f'%((po[nz]==0).mean(),(po[y!=9]==9).mean(),(po==y).mean(),(pe[nz]==0).mean(),(pe==y).mean()))
    print(s,'  '.join(line))
