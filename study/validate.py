"""Independent score arithmetic, formula and split/envelope checks; no fitting imports."""
from pathlib import Path
import json,math
import numpy as np
R=Path(__file__).resolve().parents[1]
def logistic(x):
 if x>=0:return 1/(1+math.exp(-x))
 z=math.exp(x);return z/(1+z)
def equation(kind,t,n):
 if kind=='bayesian':
  lo=logistic(t[0]);hi=lo+(1-lo)*logistic(t[1]);return lo+(hi-lo)*logistic(t[2]+math.exp(t[3])*n)
 C,a,K=map(math.exp,t[:3]);x=max(1,n)
 if kind=='power':v=C*x**(-a)+K
 elif kind=='bounded':v=C*(1+x/math.exp(t[3]))**(-a)+K
 elif kind=='logistic':v=K+C*logistic(-a*(math.log(x)-t[3]))
 else:raise ValueError(kind)
 return math.exp(-v)
def main():
 saved=[json.loads(s) for s in (R/'first-results/contexts.jsonl').read_text().splitlines()];prompts=[json.loads(s) for s in (R/'PROMPT_INPUTS.jsonl').read_text().splitlines()];assert len(saved)==len(prompts)==100
 for r,p in zip(saved,prompts):
  assert r['context']==p['context'] and r['fold']==p['fold'] and r['token_count']==p['token_count'];assert len(p['examples'])==len(p['label_positions'])==len(set(x['ex_id'] for x in p['examples']))==48
  for j,(label,pos) in enumerate(zip(p['examples'],p['label_positions'])):
   which=0 if label['label']=='true' else 1;assert p['input_ids'][pos]==[830,895][which] and 0<pos<len(p['input_ids'])
   lp=r['label_logits'][j][which]-r['log_normalizer'][j];assert math.isclose(lp,r['gold_logp'][j],abs_tol=2e-5);assert math.isclose(math.exp(lp),r['gold_probability'][j],abs_tol=3e-7,rel_tol=3e-5)
 P=np.array([r['gold_probability'] for r in saved]);cases=[json.loads(s) for s in (R/'first-analysis/fits.jsonl').read_text().splitlines()];assert len(cases)==60;primary=[];nonconverged=0
 for r in cases:
  fold=r['fold'];cut=r['cutoff'];train=[i for i in range(100) if i%5!=fold];test=[i for i in range(100) if i%5==fold];assert r['training_contexts']==train and r['heldout_contexts']==test and not set(train)&set(test);n=list(range(1,cut+1));future=list(range(cut+1,48));mean=P[train].mean(0);np.testing.assert_allclose(mean,r['training_mean'],atol=1e-12);np.testing.assert_allclose(P[test].mean(0),r['heldout_mean'],atol=1e-12)
  tol=sum(float(np.var(P[train,j],ddof=1))/80 for j in n);assert math.isclose(tol,r['tolerance'],rel_tol=1e-12)
  assert len(r['starts'])==16
  for fit in r['starts']:
   pred=[equation(r['law'],fit['theta'],j) for j in range(48)];np.testing.assert_allclose(pred,fit['predictions'],atol=2e-9,rtol=2e-8);sse=math.fsum((pred[j]-mean[j])**2 for j in n);assert math.isclose(sse,fit['sse'],abs_tol=1e-10,rel_tol=1e-7)
  best=min(r['starts'],key=lambda a:(a['sse'],a['start']));assert best['start']==r['best_start'];members=[a for a in r['starts'] if a['sse']<=best['sse']+tol];assert [a['start'] for a in members]==r['member_starts'];low=np.min([a['predictions'] for a in members],axis=0);high=np.max([a['predictions'] for a in members],axis=0);mid=(low+high)/2
  for k,v in [('envelope_low',low),('envelope_high',high),('envelope_midpoint',mid)]:np.testing.assert_allclose(v,r[k],atol=1e-12)
  target=P[np.ix_(test,future)];point=np.array(best['predictions']);pm=math.fsum((P[i,j]-point[j])**2 for i in test for j in future)/len(test)/len(future);mm=math.fsum((P[i,j]-mid[j])**2 for i in test for j in future)/len(test)/len(future)
  assert math.isclose(pm,r['point_MSE'],rel_tol=1e-12) and math.isclose(mm,r['midpoint_MSE'],rel_tol=1e-12)
  for field,val in [('prefix_mean_control_MSE',float(np.mean((target-mean[n].mean())**2))),('last_prefix_control_MSE',float(np.mean((target-mean[cut])**2))),('envelope_mean_width',float(np.mean(high[future]-low[future]))),('heldout_pointwise_coverage',float(np.mean((target>=low[future])&(target<=high[future]))))]:assert math.isclose(val,r[field],rel_tol=1e-12,abs_tol=1e-12)
  nonconverged+=sum(not f['success'] for f in r['starts'])
  if r['law']=='bayesian' and cut==8:primary.append(mm-pm)
 a=json.loads((R/'first-analysis/summary.json').read_text());np.testing.assert_allclose(primary,a['primary_fold_differences'],atol=1e-12);assert math.isclose(math.fsum(primary)/5,a['primary_midpoint_minus_point_MSE'],abs_tol=1e-12);assert nonconverged==a['nonconverged_starts'] and a['population_confidence_interval'] is None
 out=R/'qa/independent-validation.json';assert not out.exists();out.write_text(json.dumps(dict(passed=True,scores=4800,contexts=100,branches=60,starts=960,scope='Independent arithmetic/formulas/splits/envelopes/metrics from saved outputs; only one context had a separate full-model equivalence call',primary_difference=a['primary_midpoint_minus_point_MSE']),indent=2)+'\n');print('Independent4800score/960fit/60branch auditpassed')
if __name__=='__main__':main()
