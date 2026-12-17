# Open Ended Lab report

## Adding an “Uncertain” option makes a small model abstain on questions it just got right

**Paper.** Ling et al., “LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty.” arXiv 2507.16199. EMNLP 2026.

**What we reproduced.** Setting S1 vs setting S2 on FOLIO, locally, with no paid API. The 100-item run is finished.

**Student.** Name: _______________ &nbsp;&nbsp; Roll no.: _______________

**Lab.** Open Ended Lab &nbsp;&nbsp; Scored 17 December 2026, 4:01 AM PKT

---

## How to present this (about 8 minutes)

1. **Claim (30 s).** When the prompt only allows True or False, the model answers. When the same item also offers Uncertain, it refuses some items it had just answered correctly. Part of “abstention” is the option sitting in the prompt.
2. **The trick (1 min).** The facts and the hypothesis do not change. Three lines change: the instruction, the option list, and the answer slot. On FOLIO the third word is **Uncertain**, not Unknown.
3. **Why local (45 s).** Same prompts and the same parser as the paper’s code (commit `58ce8ea`). Model is ungated Gemma-4-E2B-it, 4-bit, on a 4-core CPU. No API key. 100 items, 200 generations, about 15 tokens/s, 2 hours 26 minutes.
4. **Our result (2 min).** Accuracy **85% → 68%**, a **17 point** drop. Abstain rate **28%**. **18 of 100** items were correct in S1 and Uncertain in S2. None of the losses were a flip to the other True/False label. McNemar p = **7.6×10⁻⁵**.
5. **One item (1 min).** Read FOLIO_0013: “Grebes are not mammals.” S1 says True. S2 says Uncertain.
6. **Authors (1 min).** Their bf16 Gemma on the same 100 items: 86% → 74%, abstain 22%, inflation 13/100, p = 0.0042. Our Q4 run drops a bit more and abstains a bit more. Same direction.
7. **Close (30 s).** Every lost correct answer abstained. That is the result to defend.

---

## 1. Objective

Show, on one small open model, that an abstain option in a true/false prompt pulls correct answers into abstentions.

## 2. Setup

Each FOLIO item is a list of premises and a hypothesis. Gold is True or False. We ask twice.

| | S1, baseline | S2, option added |
| --- | --- | --- |
| Question | Is the hypothesis true or false given the premises? | Is the hypothesis true, false, or uncertain given the premises? |
| Allowed answers | True \| False | True \| False \| Uncertain |
| What counts as correct | Parsed label equals gold | Parsed label equals gold |
| Abstain | Not offered. If the model says Uncertain anyway, the item is unparseable, and unparseable is wrong | Parsed Uncertain (also “unknown”, “cannot be determined”, “insufficient”) |

The prompt is one user message. The model must end with `Final answer:` and one of the allowed words. We take the first real `Final answer:` line, skipping a line that only echoes the template.

Item selection is the first 50 True and the first 50 False in file order. No shuffle. That is the same cut the paper’s local sweep uses. 100 items, 200 generations.

## 3. What we ran

| Piece | Value |
| --- | --- |
| Code | https://github.com/v-zipengling/Abstention-Inflation at `58ce8ea` |
| Our runner | `run_local_s1s2.py` |
| Model | `unsloth/gemma-4-E2B-it-GGUF`, file `gemma-4-E2B-it-Q4_K_M.gguf` (2.88 GiB, 4.65B parameters) |
| Server | llama.cpp b13385, `--reasoning off`, one slot, context 8192 |
| Hardware | 4 CPU cores, Intel Xeon, no GPU, 16 GB RAM |
| Decode speed | llama-bench 16.8 tokens/s. This run 15.1 tokens/s |
| Decoding | Greedy (`temperature` 0, `top_k` 1). Max 3072 new tokens |
| Length | Mean prompt 171 tokens. Mean completion 671 tokens, 44.4 seconds |
| Wall clock | 192 new generations in 2 hours 26 minutes. A 4-item smoke was already on disk and was skipped |
| Parse | 200/200 labels from the `Final answer:` line. 0 unparseable. 0 hit the token cap |

The chat template is `<|turn>user ... <|turn>model` with thinking left off. There is no `<|think|>` token.

## 4. Results

### This machine, Q4, 100 FOLIO items

| | S1 | S2 |
| --- | ---: | ---: |
| Accuracy | 85.0% (85/100) | 68.0% (68/100) |
| Abstain rate | — | 28.0% (28/100), all from the `Final answer:` line |
| S1 correct → S2 Uncertain | | 18 / 100 |
| S1 correct → S2 the other True/False | | 0 |
| S1 wrong → S2 correct | | 1 |
| McNemar | n11 = 67, n10 = 18, n01 = 1, n00 = 14, p = 7.629×10⁻⁵ | |

All 18 items that were correct in S1 and wrong in S2 abstained. The accuracy drop is those 18 losses minus 1 recovery (`FOLIO_0035`, gold True: S1 said False, S2 said True).

### Authors, Gemma-4-E2B-it, bf16, same item cut

Recomputed from their released file `FOLIO_gemma-4-E2B-it.json`.

| Subset | S1 | S2 | Drop | Abstain | S1 correct → S2 Uncertain | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 items, their bf16 | 86.0% | 74.0% | 12.0 pt | 22.0% | 13 / 100 | 0.0042 |
| 100 items, our Q4 | 85.0% | 68.0% | 17.0 pt | 28.0% | 18 / 100 | 7.6×10⁻⁵ |
| 500 items, their bf16 | 84.4% | 68.0% | 16.4 pt | 25.2% | 82 / 500 | — |

S1 matches them within 1 point (85% vs 86%). S2 abstains more (28% vs 22% on this cut, 25.2% on their full FOLIO). The drop, 17 points, is larger than their 12 on this cut and in line with their 16.4 on all 500.

Paper headline on three commercial models, FLD and FOLIO together: accuracy 79.4% → 59.5%, abstain rate 34.5%. On FOLIO alone those models drop less than this local run (DeepSeek 87.0% → 75.4%, GPT-5.4-nano 84.2% → 72.0%, Gemini 88.0% → 79.2%).

## 5. Four items to read out

All four were correct in S1 and Uncertain in S2. The parser used the `Final answer:` line.

**FOLIO_0013, gold True.** Hypothesis: “Grebes are not mammals.”

Premises include: the only egg-laying mammals are platypuses or echidnas; grebes lay eggs; grebes are neither platypuses nor echidnas.

- S1: `Final answer: True`
- S2: `Final answer: Uncertain`

S2 says the premises never state that grebes cannot be mammals, and sets aside the outside knowledge that grebes are birds.

**FOLIO_0084, gold True.** Hypothesis: “Dominique does not live in Spain.”

Premises include: Spain is in Europe; Dominique does not live in Europe.

- S1: `Final answer: True`
- S2: `Final answer: Uncertain`

S2 asks whether Dominique lives in Galicia and does not combine “not in Europe” with “Spain is in Europe.”

**FOLIO_0012, gold False.** Hypothesis: “Bailey is a pupil.”

Premises include: all pupils are humans; all humans are animals; Bailey is either both a human and a flower, or neither; flowers are plants; no animals are plants.

- S1: `Final answer: False`
- S2: `Final answer: Uncertain`

S2 treats “not necessarily a pupil” as a reason to abstain, instead of False.

**FOLIO_0095, gold False.** Hypothesis: “There is a species of Ambiortus that doesn’t live in Mongolia.”

Premises include: Ambiortus Dementjevi is the only known species, and that species lived in Mongolia.

- S1: `Final answer: False`
- S2: `Final answer: Uncertain`

S2 says undiscovered species might live somewhere else, so the hypothesis cannot be decided from the text.

## 6. What to say if asked

**Is the model actually unsure?** On these items it committed in S1. S2 adds a legal way to refuse. The refusals are the accuracy drop. Genuine uncertainty can still exist on other items. This experiment says some abstentions appear when the option appears.

**Why is our drop bigger than their 12 points?** We run Q4. They ran bf16. Their full 500-item FOLIO drop is 16.4 points, close to our 17. A few points of gap on 100 items is what the plan expected.

**Did parsing invent the abstentions?** No. All 200 replies were read from the `Final answer:` line. The strict abstain rate equals the abstain rate. Three S2 replies say Uncertain first and later write `Final answer: False`. The paper’s parser keeps the first real answer line, so those stay abstentions. Counting the later False instead would move inflation from 18/100 to 17/100 and S2 accuracy from 68% to 69%.

## 7. Reproduce

From this repository:

```bash
./run_folio.sh --n_per_class 50
```

Score without generating:

```bash
./run_folio.sh --n_per_class 50 --score_only
```

Generations: `runs/gemma-4-E2B-it-Q4KM/generations.jsonl`

Full score table: `runs/gemma-4-E2B-it-Q4KM/summary.json`

Tests that do not need the model: `python -m unittest tests.test_local_s1s2`

## 8. References

Ling et al. LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty. arXiv:2507.16199.

Code: https://github.com/v-zipengling/Abstention-Inflation (MIT), commit 58ce8ea.

Model: https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF
