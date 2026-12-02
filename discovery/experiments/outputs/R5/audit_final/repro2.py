import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import core
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
orig=core._accept
state={'restart':-1,'want':0}
def patched(item,*a,**k):
    if item['poisoned']: state['restart']+=1
    if state['restart']<state['want']: return 'skipped by the audit (stored restart is later)'
    return orig(item,*a,**k)
core._accept=patched
for arg in sys.argv[2:]:
    split,ps=arg.split(':'); its=[json.loads(l) for l in open(f'{TASK}/data/{split}.jsonl')]
    for p in [int(x) for x in ps.split(',')]:
        a=its[2*p]; cfg=core.design_cfg(split); seed=core.seed_of(split,p,cfg)
        state.update(restart=-1,want=a['stats']['restart'])
        got=core._try_pair(np.random.default_rng([seed,a['resamples'],4242]),cfg,False,[])
        ok=got is not None and all(got[j]['weights']==its[2*p+j]['weights'] and got[j]['oracle_witness']==its[2*p+j]['oracle_witness'] and got[j].get('decoys')==its[2*p+j].get('decoys') for j in (0,1))
        print(split,p,'stored restart',a['stats']['restart'],'IDENTICAL' if ok else 'DIFFERENT',flush=True)
