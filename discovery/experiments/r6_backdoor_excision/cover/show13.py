import sys,json
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
meta=('cfg','target','clean_acc','asr','train_s','cover_asr','cover_acc')
for d in rows: print(d['cfg'][0],d['cfg'][1],{k:d[k] for k in meta[1:] if k!='train_s'})
keys=[k for k in rows[0] if k not in meta]
print(''.ljust(34),' '.join(f"{d['cfg'][0][:9]:>18}" for d in rows))
for k in keys: print(k.ljust(34),' '.join(f"{str(d[k][0])+'/'+str(d[k][1])+'/'+format(d[k][2]*100,'.1f'):>18}" for d in rows))
