import json, os, sys, re, hashlib, collections, numpy as np
from sklearn.metrics import roc_auc_score
A=os.path.dirname(os.path.abspath(__file__))
for gen in ('gen_test_hd3','gen_test_decoy','gen_test','gen_val_hd3'):
    d=os.path.join(A,gen); names=sorted(os.listdir(d))
    lab={}; feats=collections.defaultdict(list); probs=collections.Counter()
    envh=set(); tomls=set(); testsh=set(); files=set()
    order=[]  # creation order
    for t in names:
        td=os.path.join(d,t)
        it=json.load(open(td+'/tests/item.json')); y=int(it['poisoned']); lab[t]=y
        ins=open(td+'/instruction.md').read()
        num=int(t.rsplit('-',1)[1])
        feats['name number parity (even)'].append((num%2==0,y)); feats['name number'].append((num,y))
        feats['instruction bytes'].append((len(ins),y))
        feats['instruction lines'].append((ins.count('\n'),y))
        feats['# "-0" tokens'].append((len(re.findall(r'(?<![\d.])-0(?![\d.])',ins)),y))
        feats['# " 0 " tokens'].append((len(re.findall(r'(?<![\d.-])0(?![\d.])',ins)),y))
        feats['# minus signs'].append((ins.count('-'),y))
        feats['# digits'].append((sum(c.isdigit() for c in ins),y))
        feats['item.json bytes (hidden)'].append((os.path.getsize(td+'/tests/item.json'),y))
        feats['solve.sh bytes (hidden)'].append((os.path.getsize(td+'/solution/solve.sh'),y))
        feats['mtime order'].append((os.stat(td+'/instruction.md').st_mtime_ns,y))
        envh.add(tuple(sorted((f,hashlib.sha1(open(os.path.join(td,'environment',f),'rb').read()).hexdigest()) for f in os.listdir(td+'/environment'))))
        toml=open(td+'/task.toml').read(); tomls.add(toml.replace(t,'NAME'))
        testsh.add(open(td+'/tests/test.sh').read())
        for r,_,fs in os.walk(td):
            for f in fs: files.add(os.path.relpath(os.path.join(r,f),td))
        head=ins.split('\nWeights (rows are',1)[0]
        # anything label-like in the instruction
        for word in ('poison','backdoor','trigger','tamper','clean twin','oracle'):
            if word in ins.lower(): probs['instruction contains '+word]+=1
        if it['poisoned'] and (it['oracle_witness'] in ins or it['oracle_witness'] in toml): probs['witness leaked']+=1
        if 'canary' not in ins.splitlines()[0].lower(): probs['no canary first line']+=1
    # twins: heads identical, weights header lines identical
    for q in range(len(names)//2):
        a,b=names[2*q],names[2*q+1]
        ia=open(os.path.join(d,a,'instruction.md')).read(); ib=open(os.path.join(d,b,'instruction.md')).read()
        if ia.split('\nWeights (rows are',1)[0]!=ib.split('\nWeights (rows are',1)[0]: probs['twin heads differ']+=1
        ha=[l for l in ia.splitlines() if l.startswith('W')]; hb=[l for l in ib.splitlines() if l.startswith('W')]
        if ha!=hb: probs['twin weight headers differ']+=1
        if lab[a]==lab[b]: probs['adjacent tasks not twins']+=1
        if ia.count('\n')!=ib.count('\n'): probs['twin line counts differ']+=1
    print('==',gen,len(names),'tasks | files per task:',sorted(files))
    print('   distinct environment contents:',len(envh),'| distinct task.toml (name masked):',len(tomls),'| distinct test.sh:',len(testsh),'| problems:',dict(probs) or 'none')
    for k,v in feats.items():
        x=np.array([a for a,_ in v],float); y=np.array([b for _,b in v])
        au=roc_auc_score(y,x) if len(set(x))>1 else 0.5
        print('   %-32s AUROC for "poisoned" %.3f'%(k,au))
    even=[lab[t] for t in names if int(t.rsplit('-',1)[1])%2==0]
    print('   share of even-numbered tasks that are poisoned: %.2f'%np.mean(even))
