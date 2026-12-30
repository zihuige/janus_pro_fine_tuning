"""Supervised LoRA on prepared, paired images and captions."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import image_ids, image_nll, inputs, load_base, make_adapter, training_mode


def lr_factor(step, total):
    warmup = max(1, int(0.05 * total))
    cosine = (1 + math.cos(math.pi * min(step, total) / total)) / 2
    return min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * cosine)


def read_pairs(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        item = json.loads(line)
        image = (path.parent / item["image"]).resolve()
        prompt = item["prompt"]
        if not image.is_file() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Check the image and prompt on line {number} of {path}")
        rows.append((image, prompt))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def encode(model, processor, rows):
    """Compute the fixed training targets once, in memory."""
    pairs = []
    for path, prompt in rows:
        with Image.open(path) as im:
            if im.size != (384, 384):
                raise ValueError(f"Expected a prepared 384 x 384 image: {path}")
            pixels = torch.from_numpy(np.array(im.convert("RGB")))
        pixels = pixels.permute(2, 0, 1)[None].float() / 127.5 - 1
        target = image_ids(model, pixels.to(model.device))
        ids = inputs(processor, prompt)["input_ids"]
        if ids[0, -1].item() != model.generation_config.generation_kwargs["boi_token_id"]:
            raise ValueError("Missing begin-of-image token")
        pairs.append((ids.to(model.device), target))
    return pairs


def drop_caption(ids, config):
    keep = (ids == config.bos_token_id) | (ids == config.generation_kwargs["boi_token_id"])
    return ids.masked_fill(~keep, config.pad_token_id)


@torch.no_grad()
def evaluate(model, pairs):
    model.eval()
    return sum(image_nll(model, p, y).mean().item() for p, y in pairs) / len(pairs)


def run(args):
    rows = read_pairs(args.train)
    held = read_pairs(args.heldout) if args.heldout else []
    if {p for p, _ in rows} & {p for p, _ in held}:
        raise ValueError("An image path is shared between training and evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor, model = load_base()
    model.model.vqmodel.encoder.float()
    model.model.vqmodel.quant_conv.float()
    pairs = encode(model, processor, rows)
    validation = encode(model, processor, held)
    if validation:
        print(json.dumps(dict(epoch=0, heldout=evaluate(model, validation))), flush=True)

    adapter = make_adapter(model, args.rank)
    params = training_mode(adapter)
    adapter.print_trainable_parameters()
    total = args.epochs * math.ceil(len(rows) / args.accum)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, total))
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        order = list(range(len(pairs)))
        random.shuffle(order)
        order.reverse()
        cumulative = 0.0
        for start in range(0, len(order), args.accum):
            batch = order[start:start + args.accum]
            opt.zero_grad(set_to_none=True)
            for i in batch:
                prompt, target = pairs[i]
                if random.random() < args.drop:
                    prompt = drop_caption(prompt, model.generation_config)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = image_nll(model, prompt, target).mean()
                (loss / len(batch)).backward()
                cumulative += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
        record = dict(epoch=epoch, train=cumulative / len(pairs))
        # Powers of two and the last epoch share one continuous schedule.
        if epoch & (epoch - 1) == 0 or epoch == args.epochs:
            adapter.save_pretrained(args.output / f"epoch{epoch}", save_embedding_layers=False)
            if validation:
                record["heldout"] = evaluate(model, validation)
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path, help="New directory for adapters")
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--accum", type=int, default=32)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--drop", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.accum, args.rank) <= 0 or not args.lr > 0 or not 0 <= args.drop <= 1:
        parser.error("Check epochs, accumulation, rank, learning rate and dropout")
    run(args)


if __name__ == "__main__":
    main()
