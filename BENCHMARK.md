# Release evaluation

**Decision — local, supervised pilot only.** General entailment performance drops on scientific abstracts. The combined system frequently withholds answers. The tests below evaluate different tasks. Combining them into one accuracy number would hide those differences.

## Verifier

Both benchmarks ran the Python audit function with ask=false. Thresholds were fixed before the reported runs. The public pretrained model may have seen similar material during training. No independent domain certification is implied.

| Evaluation | Examples | Accuracy | Support precision | Support recall | Contradiction recall |
|---|---:|---:|---:|---:|---:|
| SNLI labeled test | 9,824 | 89.47% | 96.19% | 82.45% | 92.74% |
| SciFact dev, cited document pairs | 340 | 52.65% | 94.74% | 26.09% | 23.94% |

[SNLI](https://huggingface.co/datasets/stanfordnlp/snli) provides the premise. No corpus retrieval is needed. The full test split excludes 176 examples without a consensus label. Macro F1 was 89.59%. Among 2,887 approvals, 93 neutral and 17 contradictory hypotheses were incorrectly approved. Of 3,237 contradictions, 218 were marked unknown and 17 supported.

[SciFact](https://github.com/allenai/scifact) includes 300 development claims mapped to 340 cited documents. Each input used a whole cited abstract without gold sentence hints. An unannotated cited pair maps to Unknown. This is a custom pair-level evaluation, separate from official corpus retrieval scoring. Only 38 pairs were approved, including two contradictions. High precision here comes with low recall and a small denominator.

Rows are gold support, unknown and contradiction. Columns are predicted support, unknown, contradiction and conflict. Errors and conflicts count against accuracy. For hypotheses split into multiple fragments, unanimous labels are retained, otherwise contradiction takes precedence and other mixtures map to unknown.

| Gold | Support | Unknown | Contradiction | Conflict |
|---|---:|---:|---:|---:|
| SNLI support | 2777 | 563 | 28 | 0 |
| SNLI unknown | 93 | 3011 | 115 | 0 |
| SNLI contradiction | 17 | 218 | 3002 | 0 |
| SciFact support | 36 | 90 | 6 | 6 |
| SciFact unknown | 0 | 126 | 5 | 0 |
| SciFact contradiction | 2 | 52 | 17 | 0 |

## Live QA

[SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) development set, 30 question IDs sampled with Python random seed 42 and repeated for both models. Each HTTP request includes the provided paragraph and question. Scores use the final machine short_answer after verification, before human approval. Normalized exact match and maximum token F1 across reference answers include withheld answers and errors as zero. This small diagnostic sample informed model choice. It cannot establish full SQuAD accuracy, unanswerable-question behavior or production reliability.

| Model | Returned | Withheld | Exact match | Token F1 | Mean time |
|---|---:|---:|---:|---:|---:|
| Qwen 2.5 0.5B | 15/30 | 15/30 | 36.67% | 45.44% | 2.61s |
| Qwen 2.5 3B | 0/30 | 30/30 | 0.00% | 0.00% | 8.22s |

The 3B integration passed the simple Apollo smoke case but yielded no eligible short answers on this sample. A diagnostic replay returned a number with an empty claim, which fails verification. The saved QA results do not distinguish every cause of abstention. The 0.5B model is the default for this reason. It got 11 of 15 returned answers exactly right.

CPU only, Ollama 0.5.7, temperature 0, seed 42, context 4096, three generation threads. Timings include competing work, cold starts and queueing. They are not capacity estimates. Model manifest digests from the local server

* qwen2.5:0.5b — a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67
* qwen2.5:3b — 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b

## Operation and reproduction

14 automated tests passed with NLI enabled. Both live browser tests generated 1969 for the Apollo question, opened evidence, recorded approval, exported JSON and checked a 375px viewport. A burst of 24 local manual requests from eight workers returned two successful responses and 22 busy responses (HTTP 503). Health returned 200 afterwards. Two audit slots are intentional. No sustained load or public deployment test was conducted.

After README setup, install evaluation dependencies. Use a fresh terminal in the project directory with the same virtual environment and service port. Scripts write new predictions into the working directory. Original outputs remain in results/.

```sh
python -m pip install -r requirements-eval.txt
python -m playwright install chromium
python benchmark.py
python scientific.py
python smoke_browser.py
python qa.py
```

Repeat the last two commands after restarting the server with the other OLLAMA_MODEL. Save qa_results.json between runs. Compare datasets only with the pinned hashes. Review false positives with domain experts, measure performance on a larger independent target-domain set, and validate access control and capacity before any wider rollout.
