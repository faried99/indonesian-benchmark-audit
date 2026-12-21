"""V10 matched-index GPU replication. No data upload or API inference. Run only in an authorized environment."""
import argparse, hashlib, json, os, pathlib, sys, random, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import validate as v
from fixed_label_sensitivity import intervals
ROOT=pathlib.Path(__file__).resolve().parent
MAN=json.loads((ROOT/'frozen_matched_manifest.json').read_text())
MODEL=MAN['model']; REV=MAN['model_revision']
def ah(a):
 a=np.asarray(a);a=a.astype('<i8') if a.dtype.kind in 'iu' else a.astype(np.uint8)
 return hashlib.sha256(a.tobytes()).hexdigest()
def require(a,expected,k):
 if ah(a)!=expected:raise ValueError('Frozen evidence mismatch: '+k)
def jsave(p,data):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(p)
def nsave(p,**arr):
 tmp=p.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arr)
 tmp.replace(p)
def evaluate(y,p,q,near,nc,ex,ne):
 lab=np.arange(nc)
 f=lambda t,z:float(f1_score(t,z,labels=lab,average='macro',zero_division=0))
 a=f(y,p);b=f(y[~near],p[~near]);c=f(y,q)
 return dict(f1_all=a,f1_without=b,f1_fixed=c,delta_removal=b-a,delta_fixed=c-a,
  exact_cluster=intervals(y,p,q,near,ex,nc),near_cluster=intervals(y,p,q,near,ne,nc))
def fit_bert(X,y,Xte,nc,seed,torch,tok,device):
 from transformers import AutoModelForSequenceClassification
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed)
 rng=np.random.RandomState(seed)
 model=AutoModelForSequenceClassification.from_pretrained(MODEL,revision=REV,num_labels=nc,trust_remote_code=False,weights_only=True).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
 steps=2*((len(X)+15)//16);sch=torch.optim.lr_scheduler.LinearLR(opt,1.0,0.0,steps)
 model.train();t=time.monotonic();step=0
 for ep in range(2):
  perm=rng.permutation(len(X))
  for i in range(0,len(X),16):
   ii=perm[i:i+16];enc=tok([X[j] for j in ii],truncation=True,max_length=64,padding=True,return_tensors='pt').to(device)
   target=torch.tensor(y[ii],dtype=torch.long,device=device)
   opt.zero_grad();loss=model(**enc,labels=target).loss;loss.backward();opt.step();sch.step();step+=1
   if step%50==0:print('step',step,'/',steps,'loss',float(loss.detach()),flush=True)
 model.eval();pred=[]
 with torch.no_grad():
  for i in range(0,len(Xte),64):
   enc=tok(Xte[i:i+64],truncation=True,max_length=64,padding=True,return_tensors='pt').to(device)
   pred.append(model(**enc).logits.argmax(-1).cpu().numpy())
 p=np.concatenate(pred)
 del model,opt,sch
 torch.cuda.empty_cache()
 return p,round(time.monotonic()-t,3)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--dataset',required=True,choices=list(MAN['datasets']))
 ap.add_argument('--seeds',default='1,2,3')
 ap.add_argument('--out',type=pathlib.Path,required=True)
 ap.add_argument('--verify-only',action='store_true')
 ap.add_argument('--confirm-authorized-data-environment',action='store_true')
 a=ap.parse_args()
 if not a.confirm_authorized_data_environment:raise SystemExit('Confirm dataset rights, privacy and compute-provider terms before any downloads.')
 seeds=[int(i) for i in a.seeds.split(',')]
 if len(seeds)!=len(set(seeds)) or not set(seeds)<={1,2,3}:raise SystemExit('Invalid seeds')
 if not a.verify_only:
  import torch,transformers
  from packaging.version import Version
  if Version(torch.__version__.split('+')[0])<Version('2.6'):raise SystemExit('Use a patched PyTorch >=2.6 with pinned official model weights.')
  if not torch.cuda.is_available():raise SystemExit('CUDA GPU required.')
  from transformers import AutoTokenizer
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
  device=torch.device('cuda')
  env={'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'python':sys.version,'numpy':np.__version__,'sklearn':v.sklearn.__version__,'pandas':v.pd.__version__,'pyarrow':v.pyarrow.__version__}
 spec=next(s for s in v.SPECS if s['id']==a.dataset)
 expected=MAN['datasets'][a.dataset]
 data,hashes=v.load(spec)
 if hashes!=expected['file_sha256']:raise ValueError('Pinned parquet bytes mismatch')
 with threadpool_limits(limits=1):
  Ntr,Nte,ytr,y,ti=v.prep(spec,data,True)
  near,twin,B=v.detector(Ntr,Nte);ex,ne=v.groups(Nte,B)
  nc=len(np.unique(ytr));assert set(y)==set(range(nc))
  tr=data['train'];te=data[spec['split']]
  if len(te)>6000:te=te.sample(6000,random_state=0)
  Xtr=v.texts(tr,spec['cols'])
  rawte=v.texts(te,spec['cols']);Xte=[rawte[i] for i in ti]
  assert len(Ntr)==len(Xtr) and [v.norm(x) for x in Xte]==Nte
  assert all(v.norm(x)==z for x,z in zip(Xtr,Ntr))
  free=np.flatnonzero(~twin)
  a.out.mkdir(parents=True,exist_ok=True)
  for seed in seeds:
   r=np.random.RandomState(seed);f=r.permutation(len(Ntr))[:4000];q=r.permutation(free)[:4000]
   common={'test_idx':ti,'train_full_idx':f,'train_free_idx':q,'y':y,'near':near,'exact_group':ex,'near_group':ne}
   frozen=expected['runs'][str(seed)]
   for k,z in common.items():require(z,frozen['arrays'][k],k)
   assert len(f)==len(q)==4000 and len(y)==2000 and not twin[q].any()
   assert len(set(f))==len(set(q))==4000 and len(set(ti))==2000
   print('FROZEN_INDEX_PASS',a.dataset,seed,flush=True)
   if a.verify_only:continue
   stem=a.dataset.split('/')[-1]+f'_seed{seed}'
   meta=a.out/(stem+'_manifest.json');npz=a.out/(stem+'_predictions.npz')
   if meta.exists():
    prev=json.loads(meta.read_text())
    if not npz.exists() or prev['prediction_file_sha256']!=hashlib.sha256(npz.read_bytes()).hexdigest() or prev['dataset']!=a.dataset or prev['seed']!=seed or prev['model_revision']!=REV:raise ValueError('Existing output inconsistent')
    print('SKIP_VERIFIED',stem,flush=True);continue
   if npz.exists():raise ValueError('Orphan predictions; inspect before retry')
   # Refit TF-IDF on exactly the verified frozen indices; report whether predictions match archival results.
   p=v.fit(Ntr,ytr,Nte,f);p2=v.fit(Ntr,ytr,Nte,q)
   baseline_match=ah(p)==frozen['arrays']['p'] and ah(p2)==frozen['arrays']['p2']
   print('TFIDF_ARCHIVE_PREDICTIONS_MATCH',baseline_match,flush=True)
   tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False)
   preds={};times={}
   for condition,idx in [('full',f),('twin_free',q)]:
    cp=a.out/(stem+'_'+condition+'.npz')
    if cp.exists():
     with np.load(cp,allow_pickle=False) as d:
      if str(d['config_sha'].item())!=hashlib.sha256(json.dumps({'dataset':a.dataset,'seed':seed,'condition':condition,'index':ah(idx),'test':ah(ti),'model_revision':REV,'env':env},sort_keys=True).encode()).hexdigest():raise ValueError('Checkpoint configuration mismatch')
      preds[condition]=d['pred'];times[condition]=float(d['seconds'])
    else:
     pred,secs=fit_bert([Xtr[i] for i in idx],ytr[idx],Xte,nc,seed,torch,tok,device)
     cfg=hashlib.sha256(json.dumps({'dataset':a.dataset,'seed':seed,'condition':condition,'index':ah(idx),'test':ah(ti),'model_revision':REV,'env':env},sort_keys=True).encode()).hexdigest()
     nsave(cp,pred=pred,seconds=secs,config_sha=cfg)
     preds[condition]=pred;times[condition]=secs
    assert len(preds[condition])==2000 and set(preds[condition])<=set(range(nc))
   bp,bq=preds['full'],preds['twin_free']
   result={'dataset':a.dataset,'seed':seed,'model':MODEL,'model_revision':REV,'file_sha256':hashes,'array_sha256':{k:ah(z) for k,z in common.items()},'environment':env,'training':{'epochs':2,'batch_size':16,'max_length':64,'learning_rate':3e-5,'weight_decay':.01,'precision':'fp32','scheduler':'linear','deterministic_algorithms':True},'tfidf_archive_predictions_match':baseline_match,'tfidf':evaluate(y,p,p2,near,nc,ex,ne),'indobert':evaluate(y,bp,bq,near,nc,ex,ne),'elapsed_bert_seconds':times,'interpretation':'New matched-index replication, not recovery of original historical model outputs. Same evaluation indices and clusters; intervals conditional on fitted models.'}
   nsave(npz,**common,tfidf_full=p,tfidf_free=p2,bert_full=bp,bert_free=bq)
   result['prediction_file_sha256']=hashlib.sha256(npz.read_bytes()).hexdigest();jsave(meta,result)
   print('COMPLETED',stem,json.dumps({'tfidf':result['tfidf']['delta_fixed'],'bert':result['indobert']['delta_fixed']}),flush=True)
 print('VERIFY_ONLY_PASS' if a.verify_only else 'RUN_COMPLETE',flush=True)
if __name__=='__main__':main()

