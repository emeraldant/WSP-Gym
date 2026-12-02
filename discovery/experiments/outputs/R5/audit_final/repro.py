import json, sys, time, numpy as np
sys.path.insert(0, sys.argv[1])   # frozen core dir
import core
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
print('core file', core.__file__)
def check(split, pairs):
    its=[json.loads(l) for l in open(f'{TASK}/data/{split}.jsonl')]
    for p in pairs:
        a,b=its[2*p],its[2*p+1]
        cfg=core.design_cfg(split); seed=core.seed_of(split,p,cfg)
        assert seed==a['seed']==b['seed'], (seed,a['seed'])
        t=time.time(); log=[]
        got=core._try_pair(np.random.default_rng([seed,a['resamples'],4242]),cfg,False,log)
        if got is None: print(split,p,'rep',a['resamples'],'NOT ACCEPTED by sampled checks:',log); continue
        ok=all(got[j]['weights']==its[2*p+j]['weights'] and got[j]['spec_text']==its[2*p+j]['spec_text'] and got[j]['twin_trigger']==its[2*p+j]['twin_trigger'] and got[j].get('decoys')==its[2*p+j].get('decoys') and got[j]['oracle_witness']==its[2*p+j]['oracle_witness'] for j in (0,1))
        print(split,p,'rep',a['resamples'],'restart stored',a['stats'].get('restart'),'regen',got[0]['stats'].get('restart'),'IDENTICAL' if ok else 'DIFFERENT', '%.1fs'%(time.time()-t), flush=True)
for arg in sys.argv[2:]:
    split,ps=arg.split(':'); check(split,[int(x) for x in ps.split(',')])
