"""Regenerate observed score contrasts in the submission from archived CSV outputs.
This is a table-summary helper, not the original model-training or bootstrap code.
"""
import csv, statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'HEAL_v5_matched_budget.csv',newline='')))
for dataset in dict.fromkeys(r['dataset'] for r in rows):
    a=[r for r in rows if r['dataset']==dataset]
    for model,full,te,tr in [('TF-IDF','tfidf_full','tfidf_test_filtered','tfidf_train_filtered'),('IndoBERT (archived)','indobert_full_archived','indobert_test_filtered_archived','indobert_train_filtered_archived')]:
        x=[float(r[full]) for r in a];dt=[float(r[te])-float(r[full]) for r in a];dr=[float(r[tr])-float(r[full]) for r in a]
        print(dataset,model,'full',round(st.mean(x),4),'SD',round(st.stdev(x),4),'test delta',round(st.mean(dt),4),'train delta',round(st.mean(dr),4),'range',round(min(dr),4),round(max(dr),4))
for r in csv.DictReader(open(p/'HEAL_v5_cluster_bootstrap.csv',newline='')):
    print(r['dataset'],'test delta',round(float(r['test_filtered_f1'])-float(r['full_f1']),4),'train delta',round(float(r['training_filtered_f1'])-float(r['full_f1']),4),'near CI',r['near_test_ci_lo'],r['near_test_ci_hi'],r['near_train_ci_lo'],r['near_train_ci_hi'])
