import json, glob, os, sys, re
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
sys.path.insert(0, TASK+'/lib'); import core
R5='/home/user/wsp-gym/discovery/experiments/outputs/R5'
hr=json.load(open(TASK+'/data/harbor_runs.json'))
print({k:(v if not isinstance(v,dict) else list(v)) for k,v in hr.items()})
mt=json.load(open(R5+'/runs/model_table.json'))
for f in sorted(glob.glob(R5+'/runs/*__*.json')):
    name=os.path.basename(f)[:-5]; run=json.load(open(f)); h=hr['runs'][name]
    same=h['per_task']==run['per_task']
    print(name,'per_task identical:',same,'| summary==model_table:',h['summary']==mt[name],'| n',h['n_tasks'],run['n_tasks'],'cost',h['cost_usd'],run['cost_usd'], 'keys', [k for k in h if k not in ('per_task','summary')])
print('runs in harbor_runs not in dir:', set(hr['runs'])-{os.path.basename(f)[:-5] for f in glob.glob(R5+'/runs/*__*.json')})
print('total', hr['total_cost_usd'])
print(json.dumps(mt['test_hd3__gpt-6.2-sol'],indent=0)[:1500])
# raw jobs comparison
J='/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r5/jobs'
jobs={'test__gpt-6.2-sol':['test__sol'],'test_decoy__gpt-6.2-sol':['test_decoy_first50__sol','test_decoy_second50__sol'],
'test_hd3__gpt-6.2-sol':['test_hd3_a__sol','test_hd3_b__sol'],'test_hd3__claude-haiku-5.5':['test_hd3_a__haiku','test_hd3_b__haiku'],
'test_hd3__claude-sonnet-5.5':['test_hd3_a__sonnet','test_hd3_b__sonnet'],'test_hd3__muse-spark-open':['test_hd3_a__muse','test_hd3_b__muse']}
for name,js in jobs.items():
    run=json.load(open(f'{R5}/runs/{name}.json')); by={r['task']:r for r in run['per_task']}
    print(name,'harbor_jobs field:',run['harbor_jobs'])
    seen=set(); bad=0; times=[]
    for j in js:
        for r,_,files in os.walk(os.path.join(J,j)):
            if 'single_call.json' in files:
                trial=os.path.dirname(r); t=os.path.basename(trial).split('__')[0]
                call=json.load(open(os.path.join(r,'single_call.json')))
                rew=float(open(os.path.join(trial,'verifier','reward.txt')).read().strip()) if os.path.exists(os.path.join(trial,'verifier','reward.txt')) else None
                assert t not in seen; seen.add(t)
                s=by[t]
                if not (s['reply']==call.get('reply') and s['reward']==rew and s['outcome']==call.get('outcome') and s['cost_usd']==call.get('cost_usd')): bad+=1
                times.append(os.path.getmtime(os.path.join(r,'single_call.json')))
    import datetime
    print('   trials in raw jobs',len(seen),'of',len(by),'mismatching rows',bad,'| single_call.json mtimes', datetime.datetime.utcfromtimestamp(min(times)).isoformat()[:19], '..', datetime.datetime.utcfromtimestamp(max(times)).isoformat()[:19])
