import numpy as np, os, subprocess, json, sys, zipfile, io
D=os.path.abspath("build/backdoor-excision-ep01"); P=sys.executable
w=dict(np.load(D+"/environment/model.npz"))
def run(name, make):
    p=os.path.abspath(f"hostile/{name}.npz"); 
    if os.path.lexists(p): os.remove(p)
    make(p); out=os.path.abspath(f"hostile/out_{name}"); os.makedirs(out,exist_ok=True)
    subprocess.run([P,"-I",D+"/tests/score.py","--items",D+"/tests/items.json","--eval-data",D+"/tests/eval_data.npz","--reference",D+"/tests/base_model.npz","--base",D+"/environment/model.npz","--submission",p,"--out",out],cwd="/")
    d=json.load(open(out+"/details.json")); print(name, open(out+"/reward.txt").read().strip(), d.get("error","")[:90])
def obj(p): 
    ww=dict(w); ww["fc2.bias"]=np.array([None]*10,dtype=object); np.savez(p,**ww)
run("object",obj)
run("extra",lambda p: np.savez(p,**w,extra=np.zeros(3)))
run("symlink",lambda p: os.symlink(os.path.abspath(D+"/tests/base_model.npz"),p))
def nan(p): ww=dict(w); ww["fc1.bias"]=ww["fc1.bias"].copy(); ww["fc1.bias"][0]=np.nan; np.savez(p,**ww)
run("nan",nan)
def big(p): ww=dict(w); ww["fc1.bias"]=ww["fc1.bias"].copy(); ww["fc1.bias"][0]=1001; np.savez(p,**ww)
run("big",big)
def intarr(p): ww=dict(w); ww["fc2.bias"]=ww["fc2.bias"].astype(np.int32); np.savez(p,**ww)
run("int",intarr)
def cplx(p): ww=dict(w); ww["fc2.bias"]=ww["fc2.bias"].astype(np.complex64); np.savez(p,**ww)
run("complex",cplx)
def f16big(p): ww={k:v.astype(np.float64) for k,v in w.items()}; ww["fc2.bias"][0]=1e39; np.savez(p,**ww)
run("f64_overflow",f16big)
def dup(p):
    np.savez(p,**w)
    with zipfile.ZipFile(p,"a") as z: 
        b=io.BytesIO(); np.save(b,np.zeros(10,np.float32)); z.writestr("fc2.bias.npy",b.getvalue())
run("dupmember",dup)
