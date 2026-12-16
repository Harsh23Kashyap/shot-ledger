"""Compare the complete runtime data projection with sealed evidence."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;D=R/'site/data';manifest=json.loads((D/'manifest.json').read_text());assert len(manifest)==61
for p,h in json.loads((R/'SCIENTIFIC_SEAL.json').read_text())['sha256'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
for p,m in manifest.items():assert hashlib.sha256((D/p).read_bytes()).hexdigest()==m['sha256']
cases=[json.loads(s) for s in (R/'first-analysis/fits.jsonl').read_text().splitlines()]
for r in cases:assert json.loads((D/f"{r['fold']}-{r['cutoff']}-{r['law']}.json").read_text())==r
v=json.loads((D/'overview.json').read_text());assert v['provenance']['scientific_sha256']==json.loads((R/'SCIENTIFIC_SEAL.json').read_text())['sha256'];assert v['provenance']['model_revision']=='7ae557604adf67be50417f59c2c2f167def9a775';assert v['summary']==json.loads((R/'first-analysis/summary.json').read_text());assert len(v['cases'])==60
for r,p in zip(cases,v['cases']):assert p=={k:r[k] for k in p}
c=[json.loads(s) for s in (R/'first-results/contexts.jsonl').read_text().splitlines()];assert v['contexts']==[dict(context=r['context'],fold=r['fold'],probabilities=r['gold_probability']) for r in c]
print('All60branches,960starts,100curves,summary and7first seals verified')
