# Janus-Pro 7B fine-tuning

![visitors](https://api.visitorbadge.io/api/visitors?path=github.com%2Fzihuige%2Fjanus_pro_fine_tuning&label=visitors&countColor=%23263759)

Can a general image model learn to draw two familiar office characters, put them on the right sides of a desk and still draw a convincing pelican?

**[Read the illustrated experiment →](https://zihuige.github.io/janus_pro_fine_tuning/)** · [Article source](docs/index.md)

I used one NVIDIA L4 for supervised fine-tuning (SFT) with LoRA, then tried one pass of direct preference optimization (DPO). This is a compact implementation of the training and sampling methods. **Bring your own prepared inputs.** The repository contains no dataset, data preparation scripts, weights, prediction logs or voting records. The finished strips, comparisons and loss chart are illustrations for the article.

## Results at a glance

I saved checkpoints during one 32-epoch run with 411 panels. Lower held-out loss means the model assigned higher probability to the actual image tokens. The human comparison used 24 fresh cases, with split credit for ties and five cases where I rejected every drawing.

| Adapter | Held-out loss in nats per image token | Human preference points |
|---|---:|---:|
| Epoch 4 | 4.1432 | 6 |
| Epoch 4 + DPO | 4.1428 | 3.5 |
| Epoch 8 | 3.9595 | 9.5 |

Epoch 8 led on comics. Epoch 4 better preserved the base model’s visual style in a small separate review of general prompts. I used epoch 4 for *Fewer Meetings*. The article explains the image tokenizer bug, the split limitations and why the preference result is inconclusive.

## Layout

| File | Purpose |
|---|---|
| [`janus_lora/model.py`](janus_lora/model.py) | Pinned checkpoint, normalized float32 code lookup, LoRA targets and image-token loss |
| [`janus_lora/train.py`](janus_lora/train.py) | Supervised training and optional held-out evaluation |
| [`janus_lora/sample.py`](janus_lora/sample.py) | Sample with the base model or one adapter |
| [`janus_lora/dpo.py`](janus_lora/dpo.py) | One preference pass with a fixed reference and equal weight per prompt within an update |
| [`tests/`](tests/) | Offline checks using synthetic tensors and a tiny random Janus model |
| [`docs/`](docs/) | GitHub Pages article and layout |

## Run it

Use Python 3.11 or 3.12. For the 7B model, use a CUDA GPU with bfloat16 support. I used a 24 GB L4, one panel per forward pass and gradient checkpointing. Install a matching [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) for your driver before installing the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on CPU without a download. The first model command downloads the [Transformers version of Janus-Pro 7B](https://huggingface.co/deepseek-community/Janus-Pro-7B) at the revision in `model.py`. Check the [original model terms](https://huggingface.co/deepseek-ai/Janus-Pro-7B) and use material you have permission to use.

### Supervised fine-tuning

Supply UTF-8 JSON Lines files with an `image` path to a ready-to-use 384 × 384 RGB image and a nonempty `prompt` string on each line. Relative paths start at the manifest’s directory. Keep related images together when splitting by source. The trainer calculates the image-token labels in memory and requires a new output directory.

```bash
python -m janus_lora.train "$TRAIN" "$RUN" --heldout "$HELDOUT"
python -m janus_lora.train --help
```

Set `TRAIN` and `HELDOUT` to your manifest paths and `RUN` to the destination. Omit `--heldout` to skip validation. Defaults follow the supervised sweep. The 32-epoch schedule saves `epoch1`, `epoch2`, `epoch4`, `epoch8`, `epoch16` and `epoch32`. Reducing `--epochs` changes the learning-rate schedule. The original experiment used private inputs, so the reported numbers are specific to that run.

### Sample and compare

Set `PROMPT` to your scene description. Hold the seed, temperature and classifier-free guidance (CFG) constant across models. Choose new output paths for each run.

```bash
python -m janus_lora.sample "$PROMPT" base.png --cfg 8 --seed 0
python -m janus_lora.sample "$PROMPT" adapted.png --adapter "$RUN/epoch4" --cfg 8 --seed 0
```

### Optional preference pass

Start with an SFT adapter and your own prepared preferences. Set `PAIRS` to a JSON Lines file. Each row needs the original `prompt` string and two arrays, `chosen` and `rejected`, each holding 576 integer IDs in the range 0–16383 sampled under that prompt. The sampler’s optional `--tokens` flag writes the original IDs to a JSON file. Re-encoding a PNG can change the sequence.

```bash
python -m janus_lora.dpo "$RUN/epoch4" "$PAIRS" "$RUN/preferred"
python -m janus_lora.sample "$PROMPT" preferred.png --adapter "$RUN/preferred" --cfg 8 --seed 0
```

DPO caches two reference scores per pair before the first update. It sums conditional log probabilities over the image tokens, with dropout disabled. The resulting adapter includes the supervised weights and loads directly onto the base model. Reserve separate prompts for judging it.

Zihui Ge · [@zihuige](https://github.com/zihuige)
