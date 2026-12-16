"""Freeze prompt tokens without loading or calling the language model."""
from pathlib import Path
import json,hashlib
import numpy as np
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1]
SNAPSHOT='7ae557604adf67be50417f59c2c2f167def9a775'
def model_path():return Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots'/SNAPSHOT

def main():
 rows=[json.loads(x) for x in (R/'sources/creak-dev.jsonl').read_text().splitlines()];assert len(rows)==1371 and len({r['ex_id'] for r in rows})==1371 and {r['label'] for r in rows}=={'true','false'}
 tok=AutoTokenizer.from_pretrained(model_path(),local_files_only=True,trust_remote_code=False);label_ids={s:tok.encode(' '+s,add_special_tokens=False) for s in ['true','false']};assert label_ids=={'true':[830],'false':[895]}
 out=[]
 for context in range(100):
  ids=[];text='Decide whether each claim is true or false.\n\n';ids+=tok.encode(text,add_special_tokens=False);positions=[];selected=[]
  rng=np.random.default_rng(2026121603+context)
  for j in rng.choice(len(rows),48,replace=False):
   r=rows[int(j)];part='Claim: '+r['sentence']+'\nAnswer:';ids+=tok.encode(part,add_special_tokens=False);positions.append(len(ids));ids+=label_ids[r['label']];ids+=tok.encode('\n\n',add_special_tokens=False);text+=part+' '+r['label']+'\n\n';selected.append(dict(ex_id=r['ex_id'],label=r['label']))
  assert ids==tok.encode(text,add_special_tokens=False) and len(ids)<=8192
  out.append(dict(context=context,fold=context%5,seed=2026121603+context,input_ids=ids,label_positions=positions,examples=selected,token_count=len(ids)))
 p=R/'PROMPT_INPUTS.jsonl';assert not p.exists();p.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in out))
 (R/'qa/tokenization-preflight.json').write_text(json.dumps(dict(passed=True,contexts=100,labels=4800,total_tokens=sum(x['token_count'] for x in out),max_tokens=max(x['token_count'] for x in out),tokenization_matches_whole_prompt=True,model_forward_calls=0,sha256=hashlib.sha256(p.read_bytes()).hexdigest()),indent=2)+'\n');print('100contexts frozen,4800labelpositions; no inference')
if __name__=='__main__':main()
