"""Project first measurements and fits; never rerun model or optimization."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;D=R/'site/data';D.mkdir(parents=True,exist_ok=True)
for p,h in json.loads((R/'SCIENTIFIC_SEAL.json').read_text())['sha256'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
M={}
def write(name,value):
 b=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode();(D/name).write_bytes(b);M[name]=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
cases=[json.loads(s) for s in (R/'first-analysis/fits.jsonl').read_text().splitlines()];contexts=[json.loads(s) for s in (R/'first-results/contexts.jsonl').read_text().splitlines()]
for r in cases:write(f"{r['fold']}-{r['cutoff']}-{r['law']}.json",r)
write('overview.json',dict(provenance=dict(model='Qwen/Qwen2.5-0.5B-Instruct',model_revision='7ae557604adf67be50417f59c2c2f167def9a775',task='CREAK development raw gold-label token probability',scientific_sha256=json.loads((R/'SCIENTIFIC_SEAL.json').read_text())['sha256']),summary=json.loads((R/'first-analysis/summary.json').read_text()),contexts=[dict(context=r['context'],fold=r['fold'],probabilities=r['gold_probability']) for r in contexts],cases=[{k:r[k] for k in ['fold','cutoff','law','point_MSE','midpoint_MSE','prefix_mean_control_MSE','last_prefix_control_MSE','envelope_mean_width','heldout_pointwise_coverage','member_starts','nonconverged_starts']} for r in cases]))
b=(json.dumps(M,sort_keys=True,separators=(',',':'))+'\n').encode();(D/'manifest.json').write_bytes(b);(R/'site/integrity.js').write_text("export const manifestHash='"+hashlib.sha256(b).hexdigest()+"';\n");print('Projected60branches/960starts/100contextcurves')
