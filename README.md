# Residual Trajectory Distillation for Generative Retrieval

This repository contains the source code for **ResTD**, proposed in
**Residual Trajectory Distillation for Generative Retrieval**.
This release provides complete end-to-end pipelines for both benchmarks:

- **Generative Retrieval:** ESCI-US, ESCI-ES, and ESCI-JP (`restd/train_calir_opt.py`)
- **Generative Recommendation:** Beauty, Instruments, and Yelp (`restd/rec/`)

## Installation

Use Linux x86_64, Python 3.12, and NVIDIA A100 GPUs. Install a CUDA-enabled PyTorch
wheel compatible with your driver, then install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0
python -m pip install -r requirements.lock.txt
```

Run commands from the repository root. Set `PYTHON=/path/to/python` to select
another interpreter for the shell entry points, and `CUDA_VISIBLE_DEVICES` to
select GPUs.

---

## Generative Retrieval (ESCI-US / ESCI-ES / ESCI-JP)

The retrieval pipeline has three stages: **data preparation → tokenization → single-stage ResTD GR training**.

```bash
# 1. Download public ESCI and ESCI-S inputs and prepare all three locales.
bash scripts/01_prepare_data.sh

# 2. Encode items with BERT, train the 4-level RQ-VAE, resolve SID collisions,
#    and export residual trajectories along the final stored SIDs.
bash scripts/02_tokenize.sh us

# 3. Single-stage from-scratch ResTD training and evaluation.
#    Reference multi-GPU settings: 4xA100 for US (global batch 1024),
#    2xA100 for ES/JP (global batch 512).
NPROC_PER_NODE=4 bash scripts/03_gr.sh us
NPROC_PER_NODE=2 bash scripts/03_gr.sh es
NPROC_PER_NODE=2 bash scripts/03_gr.sh jp
```

On fewer GPUs (including a single GPU), `bash scripts/03_gr.sh <locale>` automatically
computes `--grad-accum` to preserve the exact effective global batch size (`1024` for US,
`512` for ES/JP). To adjust per-GPU batch size on smaller GPUs, pass `--batch-size 128`
(or `64`); gradient accumulation scales automatically.

For step 1, `esci.json.zst` is originally distributed by [shuttie/esci-s](https://github.com/shuttie/esci-s).
If the upstream S3 download link is unavailable, download `esci.json.zst` from our
[Google Drive mirror](https://drive.google.com/file/d/1v5gqQkec-LhF89rj5Tg6ZNKqqm50gHY9/view?usp=drivesdk)
and pass it via `bash scripts/01_prepare_data.sh --esci-s-json-zst /path/to/esci.json.zst`
(or place it at `raw/esci.json.zst`).

If you have a verified pre-built artifact bundle, install data and tokenization caches directly:

```bash
bash scripts/01_prepare_data.sh --bundle /path/to/ResTD-artifacts --locale es
bash scripts/02_tokenize.sh es --bundle /path/to/ResTD-artifacts
NPROC_PER_NODE=2 bash scripts/03_gr.sh es
```

Step 3 writes the inference checkpoint (with training-only ResTD heads discarded)
and evaluation results (`metrics.json`, `test_summary.json`) under
`outputs/<locale>/seed<seed>/`.

All three commands accept `--data-root`; steps 2 and 3 also accept `--output-root`.
Local model snapshots can be supplied via `--embedding-model` in step 2 and
`--base-model` in step 3.

### Retrieval configuration (`configs/us.json`, `configs/es.json`, `configs/jp.json`)

Each locale config stores the single-stage training hyperparameters under `gr`:

- **Item encoder:** BERT-base-uncased for US; multilingual BERT-base-cased for ES/JP.
- **Indexer:** four 256-entry codebooks, residual dimension 32, frozen during GR training.
- **Retriever:** T5-base for US; mT5-base for ES/JP (tied embeddings), three latent category states.
- **ResTD objective:** $H=4$ multi-horizon residual trajectory distillation (`tau_teacher=tau_student=0.05`,
  `epsilon_floor=0.1`, `target_margin=0.001`, uncapped `cap=0.0`, `rho=0.90/0.85/0.35` for US/ES/JP).
- **Training recipe (zero inference overhead):** false-negative-free multi-positive prefix SID CE (`eta=0.85`),
  in-split `"I"` hard-negative SID and category margins, ESCI grade weights (`1.25,0.95,0.65`),
  training-only 4-view catalog item-to-SID indexing (`0.35 -> 0.10`), 2B-fused R-Drop, and EMA.

### Retrieval evaluation

The default evaluation protocol uses guided category-trie beam search (`--decoding guided`,
`beam=100`, `category_width=3`, prefix-constraint weights `2/2/6` for US/ES/JP,
`lexical_weight=0.25`, at most two lexical constraints, NFKC normalization, and
measurement constraints). E/S/C items are treated as positives for Recall, with
graded gains **3/2/1** for NDCG (pass `--relevance binary` for binary relevance).

To re-run evaluation on any saved checkpoint:

```bash
python -m restd.evaluate --locale es \
  --checkpoint outputs/es/seed42/checkpoint --data-root data \
  --decoding guided --relevance graded \
  --output outputs/es/seed42/eval_guided_graded.json
```

---

## Generative Recommendation (Beauty / Instruments / Yelp)

The recommendation pipeline follows the same three-stage structure:
**data preparation → 3-level RQ-VAE tokenizer & residual export → TIGER + ResTD GR training**.

```bash
# 1. Download and verify processed splits and 4096-d LLaMA item embeddings
#    from Hugging Face (junchenfu/diger-processed-data) into data/rec/<dataset>/.
bash scripts/04_rec_prepare_data.sh

# 2. Train the 3-level RQ-VAE from item embeddings, apply full-catalog Sinkhorn +
#    4th collision-disambiguation suffix, and export item_codes.npy + teacher.pt
#    into data/rec_tokenizers/<dataset>/.
bash scripts/05_rec_tokenize.sh beauty
bash scripts/05_rec_tokenize.sh instruments
bash scripts/05_rec_tokenize.sh yelp

#    To reuse the released RQ-VAE checkpoints without re-training for 10,000 epochs,
#    pass --use-released-rqvae (downloads and SHA-256 verifies junchenfu/diger-rqvae-<dataset>)
#    or pass a local --rq-checkpoint <path>:
# bash scripts/05_rec_tokenize.sh beauty --use-released-rqvae
# bash scripts/05_rec_tokenize.sh instruments --use-released-rqvae
# bash scripts/05_rec_tokenize.sh yelp --use-released-rqvae

# 3. Train TIGER + ResTD (exact preset hyperparameters loaded from configs/rec/<dataset>.json),
#    select the checkpoint by full-validation NDCG@10, and evaluate once on test.
bash scripts/06_rec_gr.sh beauty
bash scripts/06_rec_gr.sh instruments
bash scripts/06_rec_gr.sh yelp
```

### Recommendation configuration (`configs/rec/{beauty,instruments,yelp}.json`)

Each dataset config bundles both the Stage 1 RQ-VAE hyperparameters (`rq`) and the
Stage 2 TIGER + ResTD GR hyperparameters:

- **Tokenizer (`restd/rec/rqvae.py`, `restd/rec/tokenize.py`):** 3-level RQ-VAE
  (`layers=[2048, 1024, 512]`, `e_dim=256`, `num_emb_list=[256, 256, 256]`,
  `sk_epsilons=[0.003, 0.003, 0.003]`, `sk_iters=50`), full-catalog Sinkhorn quantization
  (`seed=2020`), 4th disambiguation suffix token, and exact final-path residual replay
  saved to `data/rec_tokenizers/<dataset>/{item_codes.npy, teacher.pt, manifest.json}`.
- **Recommender (`restd/rec/train_fast_restd.py`):** 6+6 T5 encoder-decoder (`d_model=128`,
  `d_ff=512`, `num_heads=4`, `d_kv=64`, `vocab_size=1025`), Triton-fused FP32 squared-distance
  KL over the 3 semantic RQ levels ($H=L=3$, suffix excluded), catalog-entropy temperature
  calibration, collision-aware teacher correction, and GPU-vectorized exact full-catalog trie
  beam search (`beam=20/20/80`) with seen-history filtering retaining repeated targets.

Custom directories can be passed with `--data-root` and `--tokenizer-root` (or via
`--manifest <path.json>` in step 3). Outputs (`best.pt`, `history.jsonl`,
`per_user_test.npz`, `test_summary.json`) are saved to `outputs/rec/<dataset>/seed<seed>/`.

---

## Layout

```text
configs/                       ESCI locale configs (us/es/jp) and configs/rec/ presets
scripts/                       Entry points: 01..03 for ESCI, 04..06 for recommendation
restd/prepare*.py              ESCI and category preparation
restd/embeddings.py            Item text encoding for ESCI
restd/rq/                      ESCI 4-level RQ-VAE and final-SID residual export
restd/triton_restd.py          Shared ResTD calibration, collision correction, and Triton KL kernel
restd/esci_data.py             ESCI dataset loader, GPU catalog trie, and metric computation
restd/train_calir_opt.py       Single-stage ESCI ResTD trainer
restd/evaluate.py              ESCI evaluator (guided decoding by default)
restd/constraints.py           Product constraints used by guided decoding
restd/decoding.py              Prefix score adjustment for guided decoding
restd/train.py                 Step 3 ESCI entry point delegating to train_calir_opt
restd/modeling.py              T5/mT5 retrieval and ResTD model definitions
restd/rec/prepare_data.py      Recommendation dataset download and SHA-256 verification
restd/rec/rqvae.py             Recommendation 3-level RQ-VAE model and trainer
restd/rec/tokenize.py          Recommendation RQ-VAE training/loading and SID + teacher export
restd/rec/train_fast_restd.py  TIGER + ResTD accelerated trainer and trie evaluator
```

## Data and acknowledgments

The ESCI preprocessing and latent-reasoning backbone build on CaLIR / ReGEN, and the
recommendation pipeline builds on TIGER and the DIGER processed datasets and RQ-VAE
benchmarks. ESCI data come from Amazon ESCI, the tasksource ESCI export, and ESCI-S.
Model implementations use Hugging Face Transformers.
