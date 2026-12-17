# Local abstention-inflation run (FOLIO)

Reproduction of the S1 vs S2 contrast from
[LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty](https://arxiv.org/abs/2507.16199)
(arXiv 2507.16199). No paid API.

**Finished FOLIO headline:** Acc S1 85.0%, Acc S2 68.0%, drop 17.0 points, Abs Rate 28.0%, inflation 18/100, McNemar p=7.629e-5, 100 items, Q4_K_M, 15.1 tok/s.

The lab write-up of that run is [docs/oel-report.md](docs/oel-report.md).

This repository is the local runner only. It does not include the paper code,
the model weights, or llama.cpp. Add those beside the runner before generating.

## Setup

Clone this repository. Inside it, clone the paper code and check out the
commit the runner imports:

```bash
git clone https://github.com/v-zipengling/Abstention-Inflation.git abstention-repo
git -C abstention-repo checkout 58ce8ea
```

Download the GGUF yourself. From
[unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF),
save `gemma-4-E2B-it-Q4_K_M.gguf` at
`models/gguf/gemma-4-E2B-it-Q4_K_M.gguf`.

Install llama.cpp and put its `llama-server` binary at
`llama-bin/llama-b13385/llama-server`. This run used llama.cpp b13385.
The weights, the binary, and `abstention-repo/` are gitignored.

Python packages for the llama.cpp path (torch is not required):

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-local.txt
```

S1 asks for True or False. S2 adds one abstain option. On FOLIO that word is
**Uncertain**. On FLD it is **Unknown**. The runner imports the paper repo's
prompt builders, the first-N-per-class item selection, and the local parser.

## One command

From this directory, after the setup above:

```bash
./run_folio.sh --n_per_class 50
```

That starts `llama-server` on `127.0.0.1:8080` if it is not already running
(`--reasoning off`, `-np 1`, `-c 8192`, dummy key) and writes

- `runs/gemma-4-E2B-it-Q4KM/generations.jsonl`
- `runs/gemma-4-E2B-it-Q4KM/summary.json`

The same command again resumes. Score a partial file without generating:

```bash
./run_folio.sh --n_per_class 50 --score_only
```

Smoke subset (2 true + 2 false):

```bash
./run_folio.sh --n_per_class 2
```

`serve_gemma.sh` only starts the server in the foreground.

## Tests

The tests need the `abstention-repo/` checkout above. They do not load a model
and they do not start a server.

```bash
. .venv/bin/activate
python -m unittest tests.test_local_s1s2
```

## If llama.cpp will not run

Install CPU torch and transformers, download `google/gemma-4-E2B-it`, then:

```bash
python run_local_s1s2.py --repo abstention-repo --backend transformers \
  --model models/gemma-4-E2B-it --tag gemma-4-E2B-it-bf16 \
  --datasets FOLIO --n_per_class 50
```
