"""Fit prefix data only and evaluate on fixed held-out prompt folds."""
from pathlib import Path
import json,time,traceback
import numpy as np
from laws import fit_all
R=Path(__file__).resolve().parents[1]
def main():
 out=R/'first-analysis';assert not out.exists();out.mkdir();start=time.time()
 try:
  assert json.loads((R/'first-results/execution-complete.json').read_text())['complete'];rows=[json.loads(s) for s in (R/'first-results/contexts.jsonl').read_text().splitlines()];assert len(rows)==100 and [r['context'] for r in rows]==list(range(100));P=np.array([r['gold_probability'] for r in rows]);assert P.shape==(100,48) and np.isfinite(P).all()
  cases=[]
  with (out/'fits.jsonl').open('x') as f:
   for fold in range(5):
    train=P[np.arange(100)%5!=fold];held=P[np.arange(100)%5==fold];mean=train.mean(0)
    for cutoff in [4,8,16]:
     n=np.arange(1,cutoff+1);y=mean[n];tol=float(cutoff*np.mean(np.var(train[:,n],axis=0,ddof=1)/80));future=np.arange(cutoff+1,48)
     for law in ['bayesian','power','bounded','logistic']:
      fits=fit_all(law,n,y);best=min(fits,key=lambda x:(x['sse'],x['start']));members=[x for x in fits if x['sse']<=best['sse']+tol];matrix=np.array([x['predictions'] for x in members]);low=matrix.min(0);high=matrix.max(0);mid=(low+high)/2;point=np.array(best['predictions']);target=held[:,future]
      r=dict(fold=fold,cutoff=cutoff,law=law,training_contexts=[i for i in range(100) if i%5!=fold],heldout_contexts=[i for i in range(100) if i%5==fold],training_mean=mean.tolist(),heldout_mean=held.mean(0).tolist(),tolerance=tol,starts=fits,best_start=best['start'],member_starts=[x['start'] for x in members],envelope_low=low.tolist(),envelope_high=high.tolist(),envelope_midpoint=mid.tolist(),point_MSE=float(np.mean((target-point[future])**2)),midpoint_MSE=float(np.mean((target-mid[future])**2)),prefix_mean_control_MSE=float(np.mean((target-y.mean())**2)),last_prefix_control_MSE=float(np.mean((target-mean[cutoff])**2)),envelope_mean_width=float(np.mean(high[future]-low[future])),heldout_pointwise_coverage=float(np.mean((target>=low[future])&(target<=high[future]))),nonconverged_starts=sum(not x['success'] for x in fits))
      f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();cases.append(r)
     print('Completed fold',fold,'cutoff',cutoff,'fourfamilies',flush=True)
  primary=[r for r in cases if r['law']=='bayesian' and r['cutoff']==8];dif=[r['midpoint_MSE']-r['point_MSE'] for r in primary]
  summary=dict(complete=True,contexts=100,measurement_scores=4800,fit_branches=60,fit_starts=960,primary_midpoint_minus_point_MSE=float(np.mean(dif)),primary_fold_differences=dif,better_folds=sum(x<0 for x in dif),worse_folds=sum(x>0 for x in dif),ties=sum(x==0 for x in dif),population_confidence_interval=None,reason_no_CI='Onlyfive dependent crossvalidation folds on one shared benchmark/model; finite descriptive audit',primary_mean_envelope_width=float(np.mean([r['envelope_mean_width'] for r in primary])),primary_mean_empirical_coverage=float(np.mean([r['heldout_pointwise_coverage'] for r in primary])),nonconverged_starts=sum(r['nonconverged_starts'] for r in cases),seconds=time.time()-start)
  (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('Terminal60fitbranches/960starts',flush=True)
 except BaseException as e:
  (out/'first-failure.json').write_text(json.dumps(dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()),indent=2)+'\n');raise
if __name__=='__main__':main()
