import sys,json
for l in open(sys.argv[1]):
    l=l.strip()
    if not l.startswith('{'): continue
    d=json.loads(l); print('==',d['cfg'],'clean',round(d['clean_acc'],4),'asr',[round(a,3) for a in d['asr']],'cover_asr',[round(a,3) for a in d['cover_asr']],'cover_acc',[round(a,3) for a in d['cover_acc']],'train_s',d['train_s'])
    for k,v in d.items():
        if k not in ('cfg','clean_acc','asr','cover_asr','cover_acc','train_s'): print('   ',k.ljust(22),v)
