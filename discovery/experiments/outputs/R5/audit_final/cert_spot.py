import json, sys, time
sys.dont_write_bytecode=True
sys.path.insert(0,'/home/user/wspnest/wspnest/tasks/backdoor-witness/lib')
import core, certify as C
its=[json.loads(l) for l in open('/home/user/wspnest/wspnest/tasks/backdoor-witness/data/test_hd3.jsonl')]
for i in [int(x) for x in sys.argv[1].split(',')]:
    it=its[i]; t=time.time()
    r=C.certify(it,time_limit=900)
    out={'index':i,'poisoned':it['poisoned'],'status':r['status'],'n_milp':r['n_milp'],'seconds':round(r['seconds'],1)}
    if it['poisoned']:
        r2=C.certify(it,time_limit=900,outside_trigger=False)
        out['trigger not excluded']=r2['status']
        if r2['status']=='counterexample':
            import numpy as np
            x=np.array([[int(c) for c in r2['x']]],float)
            out['counterexample in trigger']=bool(core.in_trigger(it,x)[0]); out['real_error']=r2['real_error']
            out['scores as witness']=core.score(it,json.dumps({'witness':r2['x']}))
    print(json.dumps(out),flush=True)
