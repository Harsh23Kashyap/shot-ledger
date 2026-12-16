"""Measure fixed benign prompts once, with an in-process frozen-byte gate."""
from pathlib import Path
import json,hashlib,subprocess,time,datetime as dt,traceback
import torch
from transformers import AutoModelForCausalLM
from prepare import model_path
R=Path(__file__).resolve().parents[1]

def main():
 out=R/'first-results';assert not out.exists(),'Never overwrite first measurements'
 freeze=json.loads((R/'STUDY_FREEZE.json').read_text())
 for name,h in freeze['sha256'].items():
  assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
  assert hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+name],cwd=R)).hexdigest()==h,name
 model_files=json.loads((R/'qa/model-files.json').read_text())['files']
 for name,m in model_files.items():assert hashlib.sha256((model_path()/name).read_bytes()).hexdigest()==m['sha256'],name
 prompts=[json.loads(x) for x in (R/'PROMPT_INPUTS.jsonl').read_text().splitlines()];assert len(prompts)==100 and torch.backends.mps.is_available()
 out.mkdir();start=time.time();meta=dict(started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),device='mps',dtype='float32',expected_contexts=100,expected_scores=4800)
 (out/'execution-start.json').write_text(json.dumps(meta,indent=2)+'\n');torch.set_num_threads(1);torch.manual_seed(2026121603)
 try:
  model=AutoModelForCausalLM.from_pretrained(model_path(),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True).to('mps').eval();first_scores=None
  with (out/'contexts.jsonl').open('x') as f,torch.inference_mode():
   for p in prompts:
    ids=torch.tensor([p['input_ids']],device='mps');positions=torch.tensor([i-1 for i in p['label_positions']],device='mps');hidden=model.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,positions];logits=model.lm_head(hidden).float();normalizer=logits.logsumexp(-1);chosen=logits[:,[830,895]];labels=torch.tensor([0 if x['label']=='true' else 1 for x in p['examples']],device='mps');gold_logp=chosen[torch.arange(48,device='mps'),labels]-normalizer
    r=dict(context=p['context'],fold=p['fold'],token_count=p['token_count'],label_logits=chosen.cpu().tolist(),log_normalizer=normalizer.cpu().tolist(),gold_logp=gold_logp.cpu().tolist(),gold_probability=gold_logp.exp().cpu().tolist())
    assert all(0<=x<=1 for x in r['gold_probability']);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
    if p['context']==0:first_scores=r['gold_logp']
    del ids,positions,hidden,logits,normalizer,chosen,labels,gold_logp
    torch.mps.synchronize();print('Completed context',p['context']+1,'/100',flush=True)
  with torch.inference_mode():
   p=prompts[0];ids=torch.tensor([p['input_ids']],device='mps');logits=model(input_ids=ids,use_cache=False,return_dict=True).logits[0];idx=torch.tensor([x-1 for x in p['label_positions']],device='mps');gold=torch.tensor([p['input_ids'][x] for x in p['label_positions']],device='mps');ref=(logits[idx,gold]-logits[idx].logsumexp(-1)).cpu();expected=torch.tensor(first_scores);torch.testing.assert_close(ref,expected,atol=2e-4,rtol=2e-5)
   (out/'full-model-equivalence.json').write_text(json.dumps(dict(passed=True,context=0,scores_checked=48,max_abs_logp_difference=float((ref-expected).abs().max()),scope='One full-model equivalence forward; not an independent100-context rerun'),indent=2)+'\n')
  (out/'execution-complete.json').write_text(json.dumps(dict(complete=True,contexts=100,scores=4800,backbone_forwards=100,full_equivalence_forwards=1,seconds=time.time()-start),indent=2)+'\n');print('Terminal100contexts/4800scores; equivalence passed',flush=True)
 except BaseException as e:
  (out/'first-failure.json').write_text(json.dumps(dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()),indent=2)+'\n');raise
if __name__=='__main__':main()
