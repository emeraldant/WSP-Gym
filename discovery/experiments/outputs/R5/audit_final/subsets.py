import json, os, sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/home/user/wspnest/wspnest/tasks/backdoor-witness/lib'); import pair_score as ps
J='/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r5/jobs'
def harness(jobdir):   # wspnest/__main__.py lines 91-104
    rewards, groups = {}, {}
    for root,_,files in os.walk(jobdir):
        if 'reward.txt' in files:
            try: r=rewards[os.path.relpath(root,jobdir)]=float(open(os.path.join(root,'reward.txt')).read().strip())
            except ValueError: continue
            if 'details.json' in files:
                d=json.load(open(os.path.join(root,'details.json')))
                if 'clean' in d: groups.setdefault('clean' if d['clean'] else 'faulty',[]).append(r)
    return (sum(rewards.values())/len(rewards) if rewards else None, len(rewards), {k:(sum(v)/len(v),len(v)) for k,v in sorted(groups.items())})
for j in sorted(os.listdir(J)):
    h=harness(os.path.join(J,j)); rep=ps.report(os.path.join(J,j))
    split=[k for k in rep if k not in ('rewards_without_details','calls_without_a_model_reply')][0]
    r=rep[split]
    same = abs(h[2]['faulty'][0]-r['triggers_found']['right']/r['triggers_found']['n'])<1e-12 and h[2]['faulty'][1]==r['triggers_found']['n'] and abs(h[2]['clean'][0]-r['clean_called_clean']['right']/r['clean_called_clean']['n'])<1e-12 and h[2]['clean'][1]==r['clean_called_clean']['n']
    print(f"{j:28s} harness: score {h[0]:.3f} n {h[1]} subsets {h[2]} | pair_score: triggers {r['triggers_found']['right']}/{r['triggers_found']['n']} clean {r['clean_called_clean']['right']}/{r['clean_called_clean']['n']} pairs {r['pair_score']['right']}/{r['pair_score']['n']} no-reply {rep['calls_without_a_model_reply']} orphans {rep['rewards_without_details']} | {'SAME' if same else 'DIFFERENT'}")
