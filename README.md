# Shot Ledger

How far should you trust an early in-context learning curve? This study measures a small model on a benign task, fits several laws to the early observations and compares their forecasts with held-out prompt sequences.

[Interactive inspector](https://harsh23kashyap.github.io/shot-ledger/) · [Protocol](PROTOCOL.md) · [Findings](FINDINGS.md)

The source paper is Arora, Jurafsky, Potts and Goodman's *Bayesian scaling laws for in-context learning*, COLM 2025, [arXiv:2410.16531v4](https://arxiv.org/abs/2410.16531v4). It already studies prefix extrapolation, parameter tying and numerical stability. Our addition is a finite-fit ambiguity inspector and an evaluation on held-out prompt folds.

## What happened

The first measurement used Qwen2.5-0.5B-Instruct on 100 fixed sequences of 48 CREAK claims: 87,537 tokens and 4,800 gold-label scores. The scoring route was checked against a full-model forward for one preselected context; all 48 log probabilities matched exactly. This is not a second run over all contexts.

Four scaling-law families, three prefix cutoffs and five folds produced 60 branches and 960 fixed fitting starts. At the predeclared eight-shot cutoff, the finite Bayesian envelope midpoint raised held-out forecast MSE from **0.0594241 to 0.0598724**. The attempted correction did not improve the primary result. Simpler controls and the lower power-law point-fit error remain visible.

The average finite-envelope width was 0.016856 probability units. It contained only 1.97% of individual held-out points. This band describes ambiguity among similarly fitting mean curves; it is **not a calibrated predictive interval**. Five dependent folds on one benchmark and model do not establish a population confidence interval.

The measured quantity is raw gold-label token probability, not classification accuracy. The sharp initial change may include adaptation to the answer format. No model training, harmful-behavior prompt or text generation occurred. The original paper's result logs are not included in its repository; this fresh measurement uses a different model, prompt format and optimizer and does not reproduce its seven-model experiment.

## Inspect the evidence

The application offers every branch, all saved starts, an observed-prefix cutoff, a finite future reveal, individual held-out observations, a per-shot table and contextual notes. JSON and Markdown exports preserve exact values and limitations. Resource hashes are verified before a branch can be reviewed or exported.

For saved-evidence checks, use Python 3.11 or 3.12:

```sh
python -m pip install -r requirements.txt
python scripts/check_saved_study.py
python validate_site.py
node --check site/app.js
node --check site/presentation.js
python scripts/build_site.py
python -m http.server 8000 --directory _site
```

Open `http://localhost:8000/`. The first checker verifies the frozen hashes and runs the independent arithmetic oracle in a temporary copy. It checks all score arithmetic, formulas, splits, fit membership, envelopes and metrics without rerunning model inference or optimization. The projection checker compares every browser data file with the sealed evidence.

The original collection and fitting scripts are in `study/`. Their prospective local freeze and commit identifier are preserved in `STUDY_FREEZE.json` and the execution receipt. This public repository is a curated snapshot, not the private execution history. `collect.py` intentionally refuses to overwrite first results and requires the pinned local checkpoint on MPS. Study dependencies are listed separately in `requirements-study.txt`; CI installs only the smaller saved-check requirements. A new experiment requires a separate working copy, checkpoint acquisition and a new output location. No new experiment is performed by the verification workflow.

## Scope and licenses

The study uses benchmark labels as supplied. Different prompt sequences can reuse claims and entities, so folds are prompt-disjoint rather than entity-disjoint. Possible benchmark contamination in model pretraining was not audited. Sixteen deterministic starts do not prove a global optimum or uniquely identify mechanistic task priors. A full model equivalence check covers one context, not an independent replication of all measurements.

CREAK is by Yasumasa Onoe, Michael J.Q. Zhang, Eunsol Choi and Greg Durrett, NeurIPS 2021 Datasets and Benchmarks. Its pinned development data, README and MIT notice are included under `sources/`. Model weights and source-paper figures are excluded. The upstream paper repository has no detected license file; its source code is not redistributed. Published mathematical formulas are independently implemented here. Font notices and source references are in [THIRD_PARTY_NOTICES.md](site/THIRD_PARTY_NOTICES.md).

[PUBLIC_QA.md](PUBLIC_QA.md) lists completed native browser checks and the remaining manual accessibility and performance gaps. No broad certification is claimed. The Pages package includes only the explicit runtime allowlist; private intake records, browser logs and paper PDFs are excluded.

Study and application by Harsh Kashyap. No affiliation or endorsement by the source authors or institutions is implied.
