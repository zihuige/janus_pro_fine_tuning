"""Draw one image with the base model or one local adapter."""
import argparse
import json
from pathlib import Path

import torch

from .model import CODES, inputs, load_adapter, load_base


@torch.inference_mode()
def draw(model, processor, prompt, seed, cfg, temperature):
    features = inputs(processor, prompt).to(model.device)
    torch.manual_seed(seed)
    codes = model.generate(
        **features, generation_mode="image", do_sample=True, use_cache=True,
        guidance_scale=float(cfg), temperature=temperature,
    )
    if codes.shape != (1, CODES):
        raise RuntimeError(f"Unexpected image token shape {codes.shape}")
    pixels = model.decode_image_tokens(codes)
    decoded = processor.postprocess(list(pixels.float().cpu()), return_tensors="PIL.Image.Image")
    return decoded["pixel_values"][0], codes[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cfg", type=float, default=8.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tokens", type=Path, help="Optionally save the sampled IDs as a JSON array")
    args = parser.parse_args()
    if not args.prompt.strip() or not args.temperature > 0 or not args.cfg > 1:
        parser.error("Supply a prompt, positive temperature and guidance above 1")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png output path")
    if args.tokens and (args.tokens.exists() or args.tokens.suffix.lower() != ".json"):
        parser.error("Choose a new .json token path")
    processor, model = load_base()
    if args.adapter:
        model = load_adapter(model, args.adapter).merge_and_unload().eval()
    image, ids = draw(model, processor, args.prompt, args.seed, args.cfg, args.temperature)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        image.save(f, format="PNG")
    if args.tokens:
        args.tokens.parent.mkdir(parents=True, exist_ok=True)
        with args.tokens.open("x", encoding="utf-8") as f:
            json.dump(ids, f)


if __name__ == "__main__":
    main()
