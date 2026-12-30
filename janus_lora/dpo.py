"""One pass of direct preference optimization on prepared image-token pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from .model import CODES, VOCAB, image_nll, inputs, load_adapter, load_base, training_mode


def read_pairs(path):
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        prompt = row["prompt"]
        pair = [row["chosen"], row["rejected"]]
        for ids in pair:
            if not isinstance(ids, list) or len(ids) != CODES or any(
                type(t) is not int or not 0 <= t < VOCAB for t in ids
            ):
                raise ValueError(f"Invalid image tokens on line {n}")
        if not isinstance(prompt, str) or not prompt.strip() or pair[0] == pair[1]:
            raise ValueError(f"Check the prompt and preference on line {n}")
        rows.append((prompt, pair))
    if not rows:
        raise ValueError("No preferences")
    return rows


def batches(prompts, size, seed):
    """Give each prompt in an update equal weight regardless of its vote count."""
    groups = defaultdict(list)
    for i, prompt in enumerate(prompts):
        groups[prompt].append(i)
    repeated = [group for group in groups.values() if len(group) > 1]
    singles = [group for group in groups.values() if len(group) == 1]
    rng = random.Random(seed)
    rng.shuffle(repeated)
    rng.shuffle(singles)
    # Spread frequently rated prompts across the updates.
    blocks = [[] for _ in range((len(groups) + size - 1) // size)]
    for i, group in enumerate(repeated):
        blocks[i % len(blocks)].append(group)
    for block in blocks:
        while singles and len(block) < size:
            block.append(singles.pop())
        rng.shuffle(block)
    rng.shuffle(blocks)
    for block in blocks:
        yield [(i, 1 / (len(block) * len(group))) for group in block for i in group]


def dpo_loss(scores, reference, beta):
    # Each row contains the chosen and rejected sequence log probabilities.
    change = scores - reference
    return -F.logsigmoid(beta * (change[..., 0] - change[..., 1]))


def run(args):
    rows = read_pairs(args.pairs)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    processor, model = load_base()
    adapter = load_adapter(model, args.adapter, trainable=True)
    params = training_mode(adapter)
    for module in adapter.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    examples = [
        (inputs(processor, prompt)["input_ids"].to(model.device).repeat(2, 1),
         torch.tensor(pair, device=model.device))
        for prompt, pair in rows
    ]

    def score(i):
        return -image_nll(model, *examples[i]).sum(dim=-1)

    # A fixed reference needs only two cached scores per pair, no second model.
    with torch.no_grad():
        reference = torch.stack([score(i) for i in range(len(rows))])
        if not torch.isfinite(reference).all():
            raise RuntimeError("Non-finite reference score")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    schedule = batches([prompt for prompt, _ in rows], args.prompts, args.seed)
    for step, block in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for i, weight in block:
            loss = weight * dpo_loss(score(i), reference[i], args.beta)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps(dict(step=step, loss=total)), flush=True)
    adapter.save_pretrained(args.output, save_embedding_layers=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="Starting supervised adapter")
    parser.add_argument("pairs", type=Path, help="Prepared preference JSONL")
    parser.add_argument("output", type=Path, help="New directory for the updated adapter")
    parser.add_argument("--prompts", type=int, default=4, help="Distinct prompts per update")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=411)
    args = parser.parse_args()
    if args.prompts <= 0 or not args.beta > 0 or not args.lr > 0:
        parser.error("Prompts per update, beta and learning rate must be positive")
    run(args)


if __name__ == "__main__":
    main()
