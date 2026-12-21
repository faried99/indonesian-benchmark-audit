import os, sys, json, re, unicodedata, io, urllib.request, urllib.parse, hashlib, time, pathlib, collections
import numpy as np, pandas as pd, sklearn, pyarrow
from scipy.sparse import hstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
ROOT=pathlib.Path(__file__).resolve().parent
SPECS=json.loads((ROOT/"specs.json").read_text())
OUT=ROOT/"results"; OUT.mkdir(exist_ok=True)
def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"benchmark-audit"}),timeout=80) as f: return f.read()
        except Exception:
            if i==2: raise
            time.sleep(2**i)
def sha(x): return hashlib.sha256(x).hexdigest()
def norm(s):
    s=unicodedata.normalize("NFKC",str(s)).lower()
    s=re.sub(r"https?://\S+"," url ",s); s=re.sub(r"@\w+"," @u ",s)
    s=re.sub(r"[^\w\s]"," ",s); return re.sub(r"\s+"," ",s).strip()
def load(s):
    did=s["id"]; rev=s["rev"]["parquet_branch_sha"]; cfg=s["config"]
    url=f"https://huggingface.co/api/datasets/{did}/tree/{rev}?recursive=true"
    tree=json.loads(get(url)); data={}; hashes={}
    for split in ("train",s["split"]):
        paths=sorted(v["path"] for v in tree if v["type"]=="file" and v["path"].startswith(f"{cfg}/{split}/") and v["path"].endswith(".parquet"))
        if not paths: raise ValueError(f"missing pinned {split} files")
        frames=[]
        for p in paths:
            blob=get(f"https://huggingface.co/datasets/{did}/resolve/{rev}/{urllib.parse.quote(p)}")
            hashes[p]=sha(blob); frames.append(pd.read_parquet(io.BytesIO(blob)))
        data[split]=pd.concat(frames,ignore_index=True)
    return data,hashes
def texts(df,cols):
    return df[cols[0]].astype(str).tolist() if len(cols)==1 else (df[cols[0]].astype(str)+" [SEP] "+df[cols[1]].astype(str)).tolist()
def detector(Ntr,Nte):
    cv=TfidfVectorizer(analyzer="char_wb",ngram_range=(4,5),min_df=2,sublinear_tf=True,max_features=300000).fit(Ntr+Nte)
    A,B=cv.transform(Ntr),cv.transform(Nte)
    mx=np.zeros(len(Nte)); cm=np.zeros(len(Ntr))
    for i in range(0,len(Nte),200):
        S=(B[i:i+200]@A.T).toarray()
        mx[i:i+200]=S.max(1); cm=np.maximum(cm,S.max(0))
    return mx>=.9,cm>=.9,B
def fit(Ntr,ytr,Nte,idx):
    t=[Ntr[i] for i in idx]
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=200000)
    c=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=200000)
    W=w.fit_transform(t); C=c.fit_transform(t)
    m=LogisticRegression(max_iter=300,C=4.0,n_jobs=1).fit(hstack([W,C]).tocsr(),ytr[idx])
    return m.predict(hstack([w.transform(Nte),c.transform(Nte)]).tocsr())
def groups(Nte,B):
    _,ex=np.unique(np.asarray(Nte,dtype=str),return_inverse=True)
    # connected components of exact normalized equality OR cosine >= .9; transitive grouping is sensitivity only
    rr=[]; cc=[]
    order=np.argsort(ex,kind="stable")
    for l,r in zip(order[:-1],order[1:]):
        if ex[l]==ex[r]: rr.append(int(l));cc.append(int(r))
    for i in range(0,len(Nte),200):
        S=(B[i:i+200]@B.T).tocoo()
        mask=(S.data>=.9)&(S.row+i<S.col)
        rr.extend((S.row[mask]+i).tolist());cc.extend(S.col[mask].tolist())
    G=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(Nte),len(Nte)))
    _,ne=connected_components(G,directed=False)
    return ex,ne
def macro_from_conf(c):
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    denom=c.sum(-2)+c.sum(-1)
    vals=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0)
    return vals.sum(-1)/np.maximum(1,(denom!=0).sum(-1))
def cluster_boot(y,p,p2,near,group,seed=20261213,nb=2000):
    nc=int(max(y.max(),p.max(),p2.max())+1)
    g=int(group.max()+1)
    mats=[]
    for pred,keep in [(p,np.ones(len(y),dtype=bool)),(p,~near),(p2,np.ones(len(y),dtype=bool))]:
        arr=np.zeros((g,nc*nc),dtype=np.int32)
        np.add.at(arr,(group[keep],y[keep]*nc+pred[keep]),1)
        mats.append(arr.astype(float))
    rng=np.random.RandomState(seed); ds=[]; fs=[]; probs=np.full(g,1/g)
    for k in range(0,nb,64):
        W=rng.multinomial(g,probs,size=min(64,nb-k)).astype(float)
        z=[macro_from_conf((W@m).reshape(-1,nc,nc)) for m in mats]
        valid=(W@mats[1]).sum(1)>0
        ds.extend((z[1]-z[0])[valid]); fs.extend(z[2]-z[0])
    def summary(a):
        return {"mean":float(np.mean(a)),"ci":[float(x) for x in np.percentile(a,[2.5,97.5])],"resamples":len(a)}
    return {"groups":g,"max_group":int(np.bincount(group).max()),"non_singleton_rows":int(np.bincount(group)[group].__gt__(1).sum()),"removal":summary(ds),"fixed":summary(fs)}
def score(y,p,p2,near):
    a=f1_score(y,p,average="macro"); z=f1_score(y[~near],p[~near],average="macro"); b=f1_score(y,p2,average="macro")
    return dict(f1_all=a,f1_without=z,f1_fixed=b,delta_removal=z-a,delta_fixed=b-a)
def save(name,res):
    path=OUT/(name+".json"); tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(res,indent=2));tmp.replace(path)
def prep(s,data,bert=False):
    tr=data["train"];te=data[s["split"]]
    if not bert:
        tr=tr[tr[s["label"]].astype(str)!="-1"]
        te=te[te[s["label"]].astype(str)!="-1"]
        if len(tr)>60000:tr=tr.sample(60000,random_state=0)
    if len(te)>6000:te=te.sample(6000,random_state=0)
    classes=sorted(set(tr[s["label"]].astype(str))); cid={c:i for i,c in enumerate(classes)}
    ytr=np.array([cid[str(x)] for x in tr[s["label"]]])
    yte=np.array([cid.get(str(x),-1) for x in te[s["label"]]])
    Ntr=[norm(x) for x in texts(tr,s["cols"])];Nte=[norm(x) for x in texts(te,s["cols"])]
    if bert:
        te_idx=np.random.RandomState(0).permutation(np.where(yte>=0)[0])[:2000]
        Nte=[Nte[i] for i in te_idx];yte=yte[te_idx]
    else:
        te_idx=np.arange(len(yte))
        if (yte<0).any(): raise ValueError("unknown labels")
    return Ntr,Nte,ytr,yte,te_idx
def matched(s,data,hashes):
    Ntr,Nte,ytr,yte,te_idx=prep(s,data,True)
    near,twin,B=detector(Ntr,Nte); free=np.where(~twin)[0]
    if len(free)<4000 or len(Nte)!=2000: raise ValueError("size mismatch")
    ex,ne=groups(Nte,B)
    name=s["id"].split("/")[-1]
    res={"dataset":s["id"],"parquet_revision":s["rev"]["parquet_branch_sha"],"file_sha256":hashes,"n_near":int(near.sum()),"bert_n_near":s["bert"][0]["n_near"],"n_twins":int(twin.sum()),"test_idx_sha256":sha(te_idx.astype("<i8").tobytes()),"runs":[],"warning":"original BERT per-row predictions and exact original row-order manifest not saved; pinned data, original RNG and near counts used to reconstruct"}
    if res["n_near"]!=res["bert_n_near"]: raise ValueError("BERT overlap count mismatch "+str(res))
    for old in s["bert"]:
        seed=old["seed"]; r=np.random.RandomState(seed)
        f=r.permutation(len(Ntr))[:4000]; q=r.permutation(free)[:4000]
        p=fit(Ntr,ytr,Nte,f);p2=fit(Ntr,ytr,Nte,q)
        z=score(yte,p,p2,near)
        z.update(seed=seed,train_n=4000,test_n=2000,full_unique=len(set(Ntr[i] for i in f)),free_unique=len(set(Ntr[i] for i in q)),full_idx_sha256=sha(f.astype("<i8").tobytes()),free_idx_sha256=sha(q.astype("<i8").tobytes()),bert_f1_all=old["f1_all"],bert_f1_without=old["f1_without_near"],bert_f1_fixed=old["f1_fixed_test_train_without_twins"])
        z["exact_cluster"]=cluster_boot(yte,p,p2,near,ex);z["near_cluster"]=cluster_boot(yte,p,p2,near,ne)
        np.savez_compressed(OUT/f"{name}_matched_{seed}.npz",test_idx=te_idx,train_full_idx=f,train_free_idx=q,y=yte,p=p,p2=p2,near=near,exact_group=ex,near_group=ne)
        res["runs"].append(z);save(name+"_matched",res)
        print("MATCH",name,seed,json.dumps({k:z[k] for k in ("f1_all","delta_fixed","delta_removal","full_unique","free_unique","bert_f1_all","bert_f1_fixed")}),flush=True)
    return res
def full(s,data,hashes):
    Ntr,Nte,ytr,yte,te_idx=prep(s,data)
    near,twin,B=detector(Ntr,Nte)
    if len(Ntr)!=s["ntr"] or len(Nte)!=s["nte"]:raise ValueError("full size mismatch")
    ex,ne=groups(Nte,B)
    p=fit(Ntr,ytr,Nte,np.arange(len(Ntr))); p2=fit(Ntr,ytr,Nte,np.where(~twin)[0])
    z=score(yte,p,p2,near)
    name=s["id"].split("/")[-1]
    z.update(dataset=s["id"],parquet_revision=s["rev"]["parquet_branch_sha"],file_sha256=hashes,ntr=len(Ntr),nte=len(Nte),n_near=int(near.sum()),n_twins=int(twin.sum()),old_f1=s["old_f1"],old_fixed=s["old_fixed"],old_near=s["old_near"],old_twins=s["old_twins"],old_removal_ci=s["old_removal"],old_fixed_ci=s["old_fixed_ci"])
    z["reproduction_check"]=dict(near_equal=z["n_near"]==s["old_near"],twins_equal=z["n_twins"]==s["old_twins"],f1_all_absdiff=abs(z["f1_all"]-s["old_f1"]),f1_fixed_absdiff=abs(z["f1_fixed"]-s["old_fixed"]))
    z["exact_cluster"]=cluster_boot(yte,p,p2,near,ex);z["near_cluster"]=cluster_boot(yte,p,p2,near,ne)
    np.savez_compressed(OUT/f"{name}_full.npz",y=yte,p=p,p2=p2,near=near,exact_group=ex,near_group=ne)
    save(name+"_full",z); print("FULL",name,json.dumps({k:z[k] for k in ("f1_all","delta_fixed","delta_removal","reproduction_check","exact_cluster","near_cluster")}),flush=True)
if __name__=="__main__":
    print("VERSIONS",np.__version__,pd.__version__,sklearn.__version__,pyarrow.__version__,flush=True)
    errors=[]
    with threadpool_limits(limits=2):
        for s in SPECS:
            if len(sys.argv)>1 and not any(x.lower() in s["id"].lower() for x in sys.argv[1:]):continue
            print("DATA",s["id"],flush=True)
            try:
                data,hashes=load(s)
                if s["bert"]: matched(s,data,hashes)
                full(s,data,hashes)
            except Exception as e:
                import traceback; traceback.print_exc();errors.append({"dataset":s["id"],"error":str(e)})
                save("errors",errors)
    print("FINISHED",json.dumps(errors),flush=True)
