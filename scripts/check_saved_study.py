"""Check sealed first outputs and run the arithmetic oracle in a temporary copy."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,tempfile
R=Path(__file__).resolve().parents[1]
for seal in ['SCIENTIFIC_SEAL.json','STUDY_FREEZE.json']:
 for p,h in json.loads((R/seal).read_text())['sha256'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
with tempfile.TemporaryDirectory() as d:
 t=Path(d)
 for name in ['study','first-results','first-analysis']:shutil.copytree(R/name,t/name,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(R/'PROMPT_INPUTS.jsonl',t/'PROMPT_INPUTS.jsonl');(t/'qa').mkdir()
 subprocess.run([sys.executable,'study/validate.py'],cwd=t,check=True)
 assert json.loads((t/'qa/independent-validation.json').read_text())==json.loads((R/'qa/independent-validation.json').read_text())
print('First hashes and independent saved-score/fit arithmetic passed; no model or optimizer run')
