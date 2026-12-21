"""Post-hoc fixed-label sensitivity on archived TF-IDF predictions only."""
import csv, json, hashlib, argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

EXPECTED={"google-play-review":2,"indonesian-financial-topic-classification-dataset":20,
          "indonews":5,"twitter-sentiment-analysis":3,"tydiqaid-nli":2}
def macro(conf, fixed):
    tp=np.diagonal(conf,axis1=-2,axis2=-1)
    denom=conf.sum(-2)+conf.sum(-1)
    v=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0)
    return v.mean(-1) if fixed else v.sum(-1)/np.maximum(1,(denom!=0).sum(-1))
def intervals(y,p,q,near,group,nc,seed=20261213,nb=2000):
    _,group=np.unique(group,return_inverse=True);g=int(group.max()+1)
    mats=[]
    for pred,keep in [(p,np.ones(len(y),bool)),(p,~near),(q,np.ones(len(y),bool))]:
        a=np.zeros((g,nc*nc),dtype=float)
        np.add.at(a,(group[keep],y[keep]*nc+pred[keep]),1)
        mats.append(a)
    rng=np.random.RandomState(seed); vals={k:[] for k in ['dynamic_test','dynamic_train','fixed_test','fixed_train']}
    for i in range(0,nb,64):
        w=rng.multinomial(g,np.full(g,1/g),size=min(64,nb-i)).astype(float)
        c=[(w@m).reshape(-1,nc,nc) for m in mats]
        ok=c[1].sum((1,2))>0
        for k,fix in [('dynamic',False),('fixed',True)]:
            x=[macro(m,fix) for m in c]
            vals[k+'_test'].extend((x[1]-x[0])[ok]);vals[k+'_train'].extend(x[2]-x[0])
    return {k:[float(x) for x in np.percentile(v,[2.5,97.5])] for k,v in vals.items()}
def main():
    a=argparse.ArgumentParser();a.add_argument('--results',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    rows=[]
    with threadpool_limits(limits=1):
        for name,nc in EXPECTED.items():
            path=args.results/(name+'_full.npz')
            with np.load(path,allow_pickle=False) as d:
                y,p,q,near=[d[k] for k in ['y','p','p2','near']]
                assert len(y)==len(p)==len(q)==len(near) and (~near).any()
                labels=np.arange(nc)
                assert set(np.unique(y))==set(labels),name
                assert set(np.unique(np.r_[p,q]))<=set(labels),name
                old=json.loads((args.results/(name+'_full.json')).read_text())
                row={'dataset':name,'n_eval':len(y),'n_retained':int((~near).sum()),'n_classes':nc,
                     'retained_truth_classes':len(np.unique(y[~near])),'retained_union_classes':len(np.unique(np.r_[y[~near],p[~near]])),
                     'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                for key,lab in [('dynamic',None),('fixed',labels)]:
                    full=f1_score(y,p,average='macro',labels=lab,zero_division=0)
                    test=f1_score(y[~near],p[~near],average='macro',labels=lab,zero_division=0)
                    train=f1_score(y,q,average='macro',labels=lab,zero_division=0)
                    row.update({key+'_full':full,key+'_test_delta':test-full,key+'_train_delta':train-full})
                assert abs(row['dynamic_full']-old['f1_all'])<1e-12
                assert abs(row['dynamic_test_delta']-old['delta_removal'])<1e-12
                assert abs(row['dynamic_train_delta']-old['delta_fixed'])<1e-12
                for group,arch in [('near_group','near_cluster'),('exact_group','exact_cluster')]:
                    ci=intervals(y,p,q,near,d[group],nc)
                    for k in ['test','train']:
                        old_ci=old[arch]['removal' if k=='test' else 'fixed']['ci']
                        assert np.allclose(ci['dynamic_'+k],old_ci,atol=1e-12,rtol=0), (name,group,k)
                        for typ in ['dynamic','fixed']:
                            row[group+'_'+typ+'_'+k+'_lo'],row[group+'_'+typ+'_'+k+'_hi']=ci[typ+'_'+k]
                rows.append(row)
                print(name, 'retained classes',row['retained_truth_classes'],row['retained_union_classes'],'of',nc,'test',round(row['fixed_test_delta'],6),'train',round(row['fixed_train_delta'],6),'near fixed CIs',[(round(row['near_group_fixed_'+k+'_lo'],6),round(row['near_group_fixed_'+k+'_hi'],6)) for k in ['test','train']],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('PASS: archived point estimates and original exact/near group intervals reproduced; fixed-label sensitivity complete.')
if __name__=='__main__': main()

