"""Model loading, adapters and the two sides of teacher forcing."""
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import JanusForConditionalGeneration, JanusProcessor

MODEL = "deepseek-community/Janus-Pro-7B"
REVISION = "8f23139ed8d37346501091b3690291cb7b16f9fc"
CODES = 576
VOCAB = 16384


def load_base():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA device with bfloat16 support.")
    processor = JanusProcessor.from_pretrained(MODEL, revision=REVISION)
    model = JanusForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).cuda().eval()
    return processor, model


def inputs(processor, prompt):
    chat = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(chat, add_generation_prompt=True)
    return processor(text=text, generation_mode="image", return_tensors="pt")


def make_adapter(model, rank):
    model.requires_grad_(False)
    config = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    )
    return get_peft_model(model, config)


def load_adapter(model, directory, trainable=False):
    directory = Path(directory)
    if not (directory / "adapter_model.safetensors").is_file():
        raise ValueError(f"Expected a local PEFT adapter in {directory}")
    return PeftModel.from_pretrained(model, str(directory), is_trainable=trainable)


def training_mode(adapter):
    # The Janus object contains the LoRA layers installed by PEFT.
    adapter.train()
    lm = adapter.get_base_model().model.language_model
    lm.config.use_cache = False
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [(k, v) for k, v in adapter.named_parameters() if v.requires_grad]
    if not trainable or any("language_model" not in k or "lora_" not in k
                            or v.dtype != torch.float32 for k, v in trainable):
        raise RuntimeError("Expected only float32 language-model LoRA weights to be trainable")
    return [v for _, v in trainable]


@torch.no_grad()
def normalized_ids(latents, codebook):
    """Find the nearest unit vector for each patch, in raster order."""
    with torch.autocast(device_type=latents.device.type, enabled=False):
        z = latents.permute(0, 2, 3, 1).flatten(1, 2).float()
        z = F.normalize(z, dim=-1)
        codes = F.normalize(codebook.float(), dim=-1)
        return (z @ codes.T).argmax(dim=-1)


@torch.no_grad()
def image_ids(model, pixels):
    vq = model.model.vqmodel
    z = vq.quant_conv(vq.encoder(pixels))
    ids = normalized_ids(z, vq.quantize.embedding.weight)
    if ids.shape != (pixels.shape[0], CODES):
        raise ValueError("Expected a 24 by 24 code grid")
    return ids


def image_logits(model, prompt, target):
    """Predict every image token, beginning at the final prompt position."""
    text = model.get_input_embeddings()(prompt)
    visual = model.prepare_embeddings_for_image_generation(target[:, :-1].contiguous())
    x = torch.cat((text, visual.to(text.dtype)), dim=1)
    mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
    h = model.model.language_model(
        inputs_embeds=x, attention_mask=mask, use_cache=False
    ).last_hidden_state
    return model.model.generation_head(h[:, prompt.size(1) - 1:]).float()


def image_nll(model, prompt, target):
    logits = image_logits(model, prompt, target)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none").view_as(target)
