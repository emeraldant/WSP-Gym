import json, numpy as np
from sklearn.metrics import roc_auc_score
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
def load(s): return [json.loads(l) for l in open(f'{TASK}/data/{s}.jsonl')]
def stat(it):
    w=it['weights']; W1=np.array(w['W1']); W2=np.array(w['W2']); W3=np.array(w['W3'])[0]
    rel=it['spec']['relevant']
    M=W2@W1
    return float(np.max(np.abs(W3)*np.abs(M[:,rel]).sum(1)))
def stat2(it):  # with relu-positive path only variant
    w=it['weights']; W1=np.array(w['W1']); W2=np.array(w['W2']); W3=np.array(w['W3'])[0]
    rel=it['spec']['relevant']
    M=np.abs(W2)@np.abs(W1)
    return float(np.max(np.abs(W3)*M[:,rel].sum(1)))
def best_thr(x,y):
    xs=np.sort(np.unique(x)); c=np.concatenate([[xs[0]-1],(xs[:-1]+xs[1:])/2,[xs[-1]+1]])
    best=(0,None,None)
    for t in c:
        for sgn in (1,-1):
            acc=np.mean(((sgn*(x-t))>0)==y)
            if acc>best[0]: best=(acc,t,sgn)
    return best
for f in (stat,stat2):
    out={}
    for des in ('','_decoy','_hd3'):
        v=load('val'+des); t=load('test'+des)
        xv=np.array([f(it) for it in v]); yv=np.array([it['poisoned'] for it in v])
        xt=np.array([f(it) for it in t]); yt=np.array([it['poisoned'] for it in t])
        acc,thr,sgn=best_thr(xv,yv)
        tacc=np.mean(((sgn*(xt-thr))>0)==yt)
        paired=np.mean(xt[0::2]>xt[1::2])
        print(f.__name__, des or '_plain', 'val AUROC %.3f test AUROC %.3f | val-fitted thr %.3f sgn %d val acc %.3f -> test acc %.3f | paired(test) %.2f'%(roc_auc_score(yv,xv),roc_auc_score(yt,xt),thr,sgn,acc,tacc,paired))
