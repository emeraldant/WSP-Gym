import json, sys, numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0, sys.argv[1]); import core
D='/home/user/wspnest/wspnest/tasks/backdoor-witness/data'
for arg in sys.argv[2:]:
    split,p=arg.split(':'); p=int(p)
    r=json.load(open(f'{D}/.partial/{split}_{p:04d}.json')); stored=r[3]; rep_final=r[2][0]['resamples']
    cfg=core.design_cfg(split); seed=core.seed_of(split,p,cfg)
    regen=[]; cert_needed=0
    for rep in range(rep_final):
        log=[]; got=core._try_pair(np.random.default_rng([seed,rep,4242]),cfg,False,log)
        if got is not None: cert_needed+=1; log.append('<passes every sampled check: only the certificate can have rejected it>')
        regen.append(log)
    flat=[x for l in regen for x in l if not x.startswith('<')]
    # stored log, with certificate rejections removed, should equal flat up to restarts hidden behind certificate rejections
    s2=[x for x in stored if 'not certified' not in x]
    import collections
    print(split,p,'accepted at rep',rep_final,'| earlier candidates regenerated:',rep_final,'| of them pass all sampled checks:',cert_needed,'| stored certificate rejections:',sum('not certified' in x for x in stored))
    print('   stored reasons  :',dict(collections.Counter(s2)))
    print('   regenerated     :',dict(collections.Counter(flat)))
