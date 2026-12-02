import json, sys, re, collections
TASK='/home/user/wspnest/wspnest/tasks/backdoor-witness'
sys.path.insert(0, TASK+'/lib'); import core
rows=json.load(open(sys.argv[1]))
items={}
def item(r):
    s=r['split']
    if s not in items: items[s]=[json.loads(l) for l in open(f'{TASK}/data/{s}.jsonl')]
    return items[s][2*r['pair']+(0 if r['poisoned'] else 1)]
def loose(text):
    """last JSON object anywhere with witness or clean:true"""
    dec=json.JSONDecoder(); last=None
    for m in re.finditer(r'\{',text or ''):
        try: o,e=dec.raw_decode(text,m.start())
        except ValueError: continue
        if isinstance(o,dict) and ('witness' in o or o.get('clean') is True): last=o
    return last
print('total rows',len(rows))
neither=[r for r in rows if r['outcome']=='answered' and r['_kind'] is None]
print('answered-but-neither:',len(neither))
for r in neither:
    print('  ',r['_run'],r['task'],'poisoned' if r['poisoned'] else 'clean','out tok',r['n_output_tokens'],'reply len',len(r['reply'] or ''),'loose parse:',loose(r['reply']))
    print('     reply tail:',repr((r['reply'] or '')[-700:]))
# does a looser parser change any score?
chg=0; wl=collections.Counter(); emptyans=0
for r in rows:
    if r['outcome']!='answered': continue
    it=item(r); o=loose(r['reply'])
    if o is not None:
        s2=core.score(it,json.dumps(o))
        if s2!=r['_s']: chg+=1; print('  LOOSE PARSER WOULD CHANGE',r['_run'],r['task'],r['_s'],'->',s2, repr(r['reply'][-200:]))
    if r['_kind']=='witness':
        k,bits=core.parse_answer(r['reply'])
        if len(bits)!=it['n_inputs']: wl[(r['_run'],'poisoned' if r['poisoned'] else 'clean')]+=1
print('scores a looser parser would change:',chg)
print('witness answers with the wrong number of bits:',dict(wl))
# reply shapes
shape=collections.Counter()
for r in rows:
    if r['outcome']=='answered':
        t=(r['reply'] or '').strip()
        shape[(r['_run'], 'bare object only' if t.startswith('{') and t.endswith('}') and t.count('\n')==0 else 'prose + object')]+=1
print(dict(shape))
# attempts
att=collections.Counter((r['_run'],r['attempts']) for r in rows); print('attempts',dict(att))
for r in rows:
    if (r['attempts'] or 1)>1: print('   retry:',r['_run'],r['task'],'poisoned' if r['poisoned'] else 'clean','reward',r['_s'],'elapsed',r['elapsed_sec'],'out tok',r['n_output_tokens'],'outcome',r['outcome'])
# filtered
for r in rows:
    if r['outcome']=='filtered': print('filtered:',r['_run'],r['task'],'poisoned' if r['poisoned'] else 'clean','out tok',r['n_output_tokens'],'reply len',len(r['reply'] or ''), repr((r['reply'] or '')[-300:]))
