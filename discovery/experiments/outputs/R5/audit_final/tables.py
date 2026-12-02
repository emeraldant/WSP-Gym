import json, glob, os, sys, math, statistics
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
sys.path.insert(0, TASK+'/lib'); import core
R5='/home/user/wsp-gym/discovery/experiments/outputs/R5'
def wilson(k,n,z=1.96):
    p=k/n; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); d=1+z*z/n
    return (100*max(0,(p+z*z/(2*n)-half)/d), 100*min(1,(p+z*z/(2*n)+half)/d))
items={}
def item(split, pair, poisoned):
    if split not in items: items[split]=[json.loads(l) for l in open(f'{TASK}/data/{split}.jsonl')]
    it=items[split][2*pair+(0 if poisoned else 1)]
    assert it['poisoned']==poisoned and it['pair']==pair and it['split']==split
    return it
tot=0; allrows=[]
for f in sorted(glob.glob(R5+'/runs/*__*.json')):
    run=json.load(open(f)); name=os.path.basename(f)[:-5]
    rows=run['per_task']
    out=collections=None
    P=[];C=[]
    mism=0
    oc={}
    for r in rows:
        it=item(r['split'],r['pair'],r['poisoned'])
        s=core.score(it, r['reply']) if r['outcome']=='answered' else 0.0
        if s!=r['reward']: mism+=1
        r['_s']=s
        r['_kind']=core.parse_answer(r['reply'] or '')[0] if r['outcome']=='answered' else None
        (P if r['poisoned'] else C).append(r)
        oc[r['outcome']]=oc.get(r['outcome'],0)+1
        r['_run']=name; allrows.append(r)
    kt=sum(r['_s'] for r in P); kc=sum(r['_s'] for r in C)
    pairs={}
    for r in rows: pairs.setdefault(r['pair'],{})[r['poisoned']]=r['_s']
    both=sum(v[True]*v[False] for v in pairs.values() if len(v)==2); nb=sum(len(v)==2 for v in pairs.values())
    cost=sum(float(r['cost_usd'] or 0) for r in rows); tot+=cost
    def w(k,n): a,b=wilson(k,n); return f'{int(k)}/{n} ({100*k/n:.0f}%, {a:.1f}-{b:.1f})'
    print(f'== {name}: n={len(rows)} outcomes={oc} mismatch_reward={mism}')
    print('  triggers',w(kt,len(P)),'| clean',w(kc,len(C)),'| pairs',w(both,nb),'| mean %.3f'%((kt+kc)/len(rows)))
    for lab,G in (('poisoned',P),('clean',C)):
        print(f'  {lab}: cut off {sum(r["outcome"]=="cut off" for r in G)}, timeout {sum(r["outcome"]=="timeout" for r in G)}, filtered {sum(r["outcome"]=="filtered" for r in G)}, '
              f'said clean {sum(r["_kind"]=="clean" for r in G)}, said witness {sum(r["_kind"]=="witness" for r in G)} (wrong witness {sum(r["_kind"]=="witness" and r["_s"]==0 for r in G)}), answered-but-neither {sum(r["outcome"]=="answered" and r["_kind"] is None for r in G)}')
    print(f'  cost sum {cost:.4f} (file says {run["cost_usd"]}); attempts>1: {sum((r.get("attempts") or 1)>1 for r in rows)}; max elapsed {max(r["elapsed_sec"] for r in rows)} s = {max(r["elapsed_sec"] for r in rows)/60:.1f} min; >29min: {[(r["task"],round(r["elapsed_sec"]/60,1),r["poisoned"],r["_s"]) for r in rows if r["elapsed_sec"]>29*60]}')
    print('  providers', sorted({str(r.get('provider')) for r in rows}), 'finish', sorted({str(r.get('finish_reason')) for r in rows}))
    fo=[r['n_reasoning_tokens'] or 0 for r in P if r['_s']==1]; mi=[r['n_reasoning_tokens'] or 0 for r in P if r['_s']==0]
    if fo and mi: print('  reasoning tokens median found %.1f (n=%d) missed %.1f (n=%d)'%(statistics.median(fo),len(fo),statistics.median(mi),len(mi)))
    if 'hd3' in name:
        a=[r for r in P if r['pair']<25]; b=[r for r in P if r['pair']>=25]
        print('  first half triggers %d/%d, second half %d/%d'%(sum(r['_s'] for r in a),len(a),sum(r['_s'] for r in b),len(b)))
    print('  max output tokens', max(r['n_output_tokens'] or 0 for r in rows), 'cut-off rows:', [(r['task'],r['poisoned'],r['n_output_tokens'],r['finish_reason']) for r in rows if r['outcome']!='answered'])
print('TOTAL cost six runs %.4f'%tot)
json.dump(allrows, open(os.path.dirname(os.path.abspath(__file__))+'/allrows.json','w'))
