# Shot Ledger — first findings

A fresh measurement collected 100 fixed benign CREAK prompt sequences with Qwen2.5-0.5B-Instruct: 4,800 gold-label scores over 87,537 tokens. All planned contexts completed in 27.03 seconds on the study machine. The preselected full-model check reproduced all 48 context-0 log probabilities exactly. This is one equivalence check, not a second inference run over every context.

The prefix-only audit completed all 60 branches and 960 deterministic fitting starts. Every start converged. An independent checker verified all saved score arithmetic, formulas, held-out splits, prefix objectives, envelope membership, predictions and aggregate metrics. The source paper's logs were unavailable; these are new measurements on a different small model and prompt format, not a reproduction of its seven-model results.

## Primary result

At the predeclared eight-shot cutoff, the finite Bayesian fit-envelope midpoint **increased** held-out forecast mean squared probability error by **0.0004482974** relative to the best single prefix fit. The five fold differences were +0.0006509896, +0.0012115032, +0.0003789936, +0.0000000004364 and −0.0000000000154. Counting exact signs yields four worse folds and one better fold; the last two differences are numerically tiny. There is no population confidence interval: only five dependent cross-validation folds from one shared benchmark and model were observed.

The average future envelope width was 0.016856 probability units, or about 1.69 percentage points. It contained only 1.97% of individual held-out gold-label probabilities. This envelope describes ambiguity among a finite set of similarly fitting mean curves; it omits most prompt-to-prompt uncertainty and is **not** a calibrated predictive interval. Its midpoint did not improve this primary comparison. No parameter, cutoff, optimizer or membership threshold was changed after seeing outcomes.

## What the application adds

The useful outcome is an evidence inspector for demonstration-budget extrapolation: reveal the training prefix, inspect all predeclared fit starts and their future curves, then compare with independent held-out prompt observations. It should show where a mean-curve fit is being mistaken for certainty about an individual prompt. It does not certify a demonstration count, identify a model's internal task prior or propose a new scaling law.

The original paper already studies prefix extrapolation, parameter tying and numerical stability. Our finite-fit envelope and prompt-fold audit are an application-level diagnostic. A descriptive application remains useful even when the attempted midpoint correction loses.

## Limits

The study uses only one cached 0.5B instruction-tuned checkpoint, one English benchmark, a plain text prompt rather than the source chat template, and a two-task single-curve reparameterization rather than joint multi-task prior fitting. No retraining, SFT, DPO, harmful-behavior data or text generation occurred. The paper's theorem assumes identical observations from a one-hot source; real CREAK examples do not meet that assumption, so the fitted law is an empirical approximation here.

Each prompt has distinct claims, but different prompts can reuse claims and entities. Folds are disjoint prompt sequences, not entity-disjoint populations. The benchmark's labels were used as supplied; pretraining overlap or label errors were not independently audited. Teacher forcing supplies each correct label only after scoring its causal position, and that label becomes a demonstration for later positions.

The independent arithmetic checker does not rerun all model calls or establish global optimality of the fits. Sixteen fixed starts are a finite search. Same-prefix fits alone cannot calibrate future outcomes; there is no safety, admissions or funding claim. The lab's application/contact instructions remain separate from this research artifact, and no outreach has been sent.


## Controls and interpretation

At cutoff8, average held-out point forecast MSE was0.0594241 forBayesian,0.0585946 forpower,0.0589862 forboundedpower and0.0593577 forlog-logistic. The prefix-mean control was0.0614098 andlast-prefix control0.0598631. The Bayesian primary remains fixed; the lower power-law error is retained rather than promoting it after results. These are probabilities squared, not percentage-point accuracy.

The measured quantity is raw probability assigned to the benchmark gold-label token. It is not classification accuracy, model confidence calibration or proof of semantic learning. In the default fold, training-mean gold probability rose from0.01795 atshot0 to0.51939 atshot1; rapid adaptation to the answer format could contribute, especially with this plain-text prompt on an instruction-tuned model. Shot0 was not used in any fit, as declared in advance.
