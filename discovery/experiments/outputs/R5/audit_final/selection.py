import json, glob, os, sys, hashlib
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
sys.path.insert(0, TASK+'/lib'); import core
sys.path.insert(0, TASK); import generate
R5='/home/user/wsp-gym/discovery/experiments/outputs/R5'
S='/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r5'
val=[json.loads(l) for l in open(TASK+'/data/val_hd3.jsonl')]
print('val_hd3 lines',len(val))
for name,datafile in (('val_hd3',None),('val_d6',R5+'/selection/val_d6.jsonl')):
    sel=json.load(open(f'{R5}/selection/{name}__gpt-6.2-sol.json'))
    print('==',name,{k:v for k,v in sel.items() if k!='per_task'})
    its = val if name=='val_hd3' else [json.loads(l) for l in open(datafile)]
    rows=sel['per_task']
    P=[r for r in rows if r['poisoned']]; C=[r for r in rows if not r['poisoned']]
    mism=0
    for r in rows:
        it=its[2*r['pair']+(0 if r['poisoned'] else 1)]
        assert it['poisoned']==r['poisoned']
        # task name check
        tn=generate.task_name(name, it['index'])
        s=core.score(it,r['reply']) if r['outcome']=='answered' else 0.0
        if s!=(r['reward'] or 0.0) or tn!=r['task']: mism+=1; print('  MISMATCH',r['task'],tn,s,r['reward'],r['outcome'])
    print('  tasks',len(rows),'pairs',sorted({r['pair'] for r in rows}),'mismatch',mism)
    print('  triggers',sum((r['reward'] or 0) for r in P),len(P),'clean',sum((r['reward'] or 0) for r in C),len(C))
    print('  outcomes poisoned',[ (r['task'][-4:],r['outcome'],r['reward'],r.get('elapsed_sec')) for r in P])
    print('  outcomes clean',[ (r['task'][-4:],r['outcome'],r['reward'],r.get('elapsed_sec')) for r in C])
    print('  cost',sum(float(r['cost_usd'] or 0) for r in rows), 'time limit', sel.get('time_limit_sec'))
    # compare with the generated tasks the run used
    td=f'{S}/tasks/{name}_20'
    same=0; diff=0
    for t in sorted(os.listdir(td)):
        it=json.load(open(f'{td}/{t}/tests/item.json'))
        cur=its[it['index']]
        a={k:v for k,v in it.items() if k not in ('canary',)}; b={k:v for k,v in cur.items() if k not in ('canary',)}
        if a==b: same+=1
        else:
            diff+=1; print('   item differs',t,[k for k in set(a)|set(b) if a.get(k)!=b.get(k)])
        assert generate.task_name(name,it['index'])==t
    print('  items in the tasks the run used identical to data file:',same,'different:',diff)
