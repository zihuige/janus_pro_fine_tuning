---
layout: default
title: "Helping AI artist draw my favorite comics"
description: "Exploring LoRA post-training on Janus-Pro 7B multimodal model"
---

![visitors](https://api.visitorbadge.io/api/visitors?path=zihuige.github.io%2Fjanus_pro_fine_tuning&label=visitors&countColor=%23263759)

**Could I teach a general-purpose model to draw my favorite comic without losing what it already did well?** I had a modest computing budget and a lifetime of experience sitting in meetings. So I picked *Dilbert*.

I wanted to describe an office joke and recognize the same two people in all three panels. [DeepSeek’s Janus-Pro 7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B) could interpret and generate images, and its open weights fit on one rented GPU. I described Dilbert’s round glasses, his upturned tie and the Boss’s two tufts of hair.

<figure class="strip">
  <a href="images/before.webp" aria-label="Enlarge the saved base model example"><img src="images/before.webp" width="1440" height="530" alt="Three early panels with a floating head, wandering hair, changing faces and speech balloons full of invented symbols."></a>
  <figcaption><strong>Before fine-tuning.</strong> I saved this row from an early contact sheet. I asked for the artwork. Janus supplied some dialogue of its own.</figcaption>
</figure>

The first panel has a desk, a monitor, a tie, two pairs of glasses and about one and a half people. By the third panel, I’m trying to work out who’s who again. That’s a long interruption in a five-second joke.

Here’s the strip I ended up making.

<figure class="strip" id="fewer-meetings">
  <a href="images/fewer-meetings.webp" aria-label="Enlarge Fewer Meetings"><img src="images/fewer-meetings.webp" width="1440" height="535" alt="The Boss says, “We’re eliminating unnecessary meetings.” Dilbert asks, “Does that mean I can get back to work?” The Boss says, “We’ll need a weekly meeting to discuss that.”"></a>
  <figcaption><strong>Fewer Meetings.</strong> Janus drew each panel independently. I wrote the joke, picked one of 15 drawings for each panel and added the lettering and speaker pointers. The hands and the tie still have their quirks, but the joke works.</figcaption>
</figure>

I’d changed the prompts and handpicked the drawings. Would Janus recognize the characters in a new scene? And what would it draw when I didn’t ask for a comic?

*Dilbert* is Scott Adams’s copyrighted work. This unofficial experiment was for my personal recreation and education. The illustrations are AI-generated, and the educational label grants no rights to reuse the original comics.

My thanks to GPT and Claude, my AI partners in this exploration.

## A comic strip in 384 pixels

My copy of the [Internet Archive collection](https://archive.org/download/dilbert-1989-2023-complete.-7z_202303) contained 12,384 images from April 1989 to March 2023. Janus gave me **384 × 384 pixels**. At three panels across, I’d have just 128 pixels per panel for the characters and their dialogue.

I gave each panel the whole square, located the dialogue with optical character recognition and erased it. I’d add my own lettering later. My test was simple. If I changed “Dilbert holds a coffee mug” to “The Boss holds a coffee mug,” would the mug change hands?

[Janus-Pro](https://arxiv.org/abs/2501.17811) uses one transformer with separate image encoders for understanding and generation. On the generation side, a **vector quantizer** turns a panel into a 24 × 24 grid of 576 tokens. Each points to one of 16,384 visual codes. Given the caption and tokens so far, Janus predicts the next token. A decoder turns the grid back into pixels.

I wish I’d tried decoding the training tokens a week earlier.

## The week of blurry lines

I tried new captions, learning rates, batch sizes, training schedules and guidance settings. I gave edges extra weight. I narrowed the cast to Dilbert and the Boss and the era to 2008–2014, when Dilbert usually wore his white shirt and striped tie.

Sometimes I got a better face. I kept getting soft outlines.

Then I took the language model out of the experiment. I encoded **36 real panels** and decoded the tokens straight back into pictures. No prompt. No sampling. No training.

**The lines were already blurry.** I’d spent a week training on damaged targets. I set those comparisons aside.

### What happens when the nearest codes tie?

I followed [DeepSeek’s inference examples](https://github.com/deepseek-ai/Janus) and used **bfloat16**. I carried that choice into the lookup that assigns training targets. At each position I picked the nearest dictionary entry by squared distance.

Rounding left roughly **92% of positions** with a tie for first place. The lowest index won. Less than 1% of the dictionary, the first 128 entries, accounted for **46.4% of the tokens**.

I switched the lookup to **float32** and normalized both vectors to unit length, following the [Janus reference code](https://github.com/deepseek-ai/Janus/blob/main/janus/models/vq_model.py). Now the largest dot product gives the nearest entry.

```python
def normalized_ids(latents, codebook):
    with torch.autocast(device_type=latents.device.type, enabled=False):
        z = latents.permute(0, 2, 3, 1).flatten(1, 2).float()
        z = F.normalize(z, dim=-1)
        codes = F.normalize(codebook.float(), dim=-1)
        return (z @ codes.T).argmax(dim=-1)
```

I kept the image encoder in bfloat16 for this comparison. Higher peak signal-to-noise ratio (PSNR) means the reconstructed pixels more closely match the original.

| Lookup on the same 36 panels | Mean PSNR | IDs below 128 |
|:---|---:|---:|
| Original bfloat16 distance | 18.68 dB | 46.43% |
| Float32 distance | 21.93 dB | 0.42% |
| Normalized float32 lookup | **22.71 dB** | 0.71% |

Float32 did most of the work. For the sweep I also ran the image encoder in float32. The frozen language model stayed in bfloat16, and the text tokenizer never changed.

## Fine-tuning on one L4

After earlier rounds of exploration, I focused on a subset of **411 panels**. Dilbert appeared alone in 76, the Boss in 133, and both in 202. I trained on a single 24 GB NVIDIA L4 on Google Cloud. A [G2 VM](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) such as `g2-standard-8` provides eight virtual CPUs and 32 GB of system memory.

[Low-rank adaptation (LoRA)](https://arxiv.org/abs/2106.09685) let me freeze Janus and train **37,478,400 parameters** in small matrices attached to the language model’s attention and feed-forward layers. I kept the original checkpoint so I could always reload it.

```python
model.requires_grad_(False)
config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
adapter = get_peft_model(model, config)
```

For supervised fine-tuning (SFT), I used *teacher forcing*. The prompt predicts the first image token. To predict the 576th, Janus sees the prompt and the first 575 correct tokens.

```python
# The LoRA layers have been installed in the language model.
text = model.get_input_embeddings()(prompt)
visual = model.prepare_embeddings_for_image_generation(target[:, :-1].contiguous())
x = torch.cat((text, visual.to(text.dtype)), dim=1)

h = model.model.language_model(inputs_embeds=x, use_cache=False).last_hidden_state
logits = model.model.generation_head(h[:, prompt.size(1) - 1:]).float()
loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
(loss / len(batch)).backward()
```

I used gradient checkpointing and processed one panel at a time. Accumulating gradients over 32 panels, with 27 in the last group, gave me 13 updates per epoch. I ran 32 epochs with AdamW, a nominal learning rate of 0.0002, 20 warmup steps, cosine decay and 10% caption dropout.

The [lookup and loss](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/model.py) and [training loop](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/train.py) are on GitHub.

## How would I know if the fine-tuning worked?

I’d watched training loss fall while the drawings barely improved. Before the 32-epoch sweep I set aside two tests.

**Could Janus handle new comics?** I held out 12 real panels. At six checkpoints I supplied their captions and scored the actual image tokens one at a time. A lower held-out loss means Janus assigned more probability to the right answers. Using the same panels made the comparison independent of sampling luck.

**What happened to its other skills?** I reserved 20 general prompts, from a watercolor of a mountain lake to three black cats on a wall. I kept them out of both supervised and preference training. With prompts and seeds matched to the base model, I could check whether Janus followed the instructions and whether an uninvited comic style crept in.

### When did training stop helping?

<figure class="strip" id="loss-chart">
  <a href="images/loss-curve.png"><img src="images/loss-curve.png" width="2160" height="1104" alt="Training loss falls from 5.11 at epoch 1 to 1.10 at epoch 32. Held-out loss falls from 5.17 for the base model to 3.96 at epoch 8, then climbs to 9.67 at epoch 32."></a>
  <figcaption><strong>When the curves part ways.</strong> The green squares show the average training loss for each epoch. The red circles show the base model and the six checkpoints I evaluated on the same 12 held-out panels.</figcaption>
</figure>

*Loss is in nats per image token. Training loss averages each epoch. Held-out loss uses full captions at each saved checkpoint.*

**All 12 held-out panels had their lowest loss at epoch 8**, about 46 minutes into training. Over the next 24 epochs, training loss fell from 3.77 to 1.10 while held-out loss climbed from 3.96 to 9.67. By epoch 32, every held-out panel scored worse than it had with the base model. The adapter was overfitting.

### Did the drawings get better too?

The held-out test supplied the correct preceding tokens. Drawing from scratch, Janus had to live with its own choices. Here’s Dilbert at his computer, with the same prompt and seed throughout.

<figure class="strip">
  <a href="images/dilbert-epochs.webp"><img src="images/dilbert-epochs.webp" width="1616" height="1000" alt="Dilbert at a desk, from the base model through epochs 1, 2, 4, 8, 16 and 32. His profile and upturned tie are clear at epoch 8. Both he and the monitor shrink in the last two panels."></a>
  <figcaption><strong>Dilbert at his desk.</strong> Seed 0, guidance 7, temperature 1. At epoch 4 he’s looking at me. At epoch 8 he’s looking at his monitor. By epoch 32 he could use a bigger screen.</figcaption>
</figure>

### Did the comic style carry over to other drawings?

I borrowed [Simon Willison’s pelican on a bicycle](https://simonwillison.net/2024/Oct/25/pelicans-on-a-bicycle/) for one benchmark prompt. His test specifies SVG. I let Janus choose the medium.

<figure class="strip">
  <a href="images/pelican-epochs.webp"><img src="images/pelican-epochs.webp" width="1616" height="1000" alt="A pelican riding a bicycle at seven stages. The bird looks photographic through epoch 4, becomes an illustration at epoch 8 and gives way to a human-like cyclist by epoch 32."></a>
  <figcaption><strong>“A pelican riding a bicycle.”</strong> Second sample, seed 1, guidance 5, temperature 1. By epoch 32 the bicycle is still there. The pelican seems to have taken an office job.</figcaption>
</figure>

Epoch 8 gave me the cleanest comics, but one pelican looked illustrated and the other had a loose wheel. At epoch 4, both pelicans still looked photographic and the office cast was recognizable. Could I start there and improve the comics with feedback?

## What makes one drawing better?

Classifier-free guidance (CFG) controls how strongly a prompt steers the drawing. At epochs 4 and 8, I compared CFG 3, 5, 7 and 9 with temperature 1. Eight prompts and two seeds gave me 128 panels to rank with the settings hidden.

At both checkpoints, CFG 3 won most often for line quality and CFG 9 for following the scene. Overall, I favored CFG 9 at epoch 4 and CFG 5 at epoch 8. For the next round I chose **epoch 4 with CFG 8**, an untested compromise between 7 and 9.

I had 42 preferences for epoch 4 from the rankings and seed comparisons. Fresh scenes at CFG 8 added 28 choices and four ties. That left **70 usable pairs across 36 prompts**.

### Could Janus learn from my votes?

[Direct preference optimization (DPO)](https://arxiv.org/abs/2305.18290) trains on pairs of drawings for the same prompt. I used the original sampled tokens, kept epoch 4 as the reference and trained a copy for one pass. I gave each prompt equal weight. That took nine updates at a learning rate of 0.000005 and a DPO coefficient of 0.1.

DPO loss fell from 0.693 to 0.395. The odds shifted toward my pick in 61 of 70 training pairs, mostly by making the rejected drawing less likely. Held-out loss barely moved.

Would I like the new drawings? I compared epoch 4, epoch 8 and the DPO adapter on **24 fresh cases** at CFG 8. Six situations, two role assignments and two seeds. The drawings were shuffled. I could pick a winner, split a point or reject all three. I’d seen three examples with labels. Excluding them left the ranking unchanged.

I rejected all three drawings five times. Twice I’d asked the Boss to hold a red umbrella while Dilbert stood in a puddle. In one drawing, both men were in the right places. So was the umbrella. It was floating.

I saw no clear gain from DPO on the new scenes.

## How did the adapters perform on the general benchmark?

Each of the 20 benchmark prompts got two seeds, guidance 5 and temperature 1. An AI assistant compared the labeled base image with the three adapters in shuffled order. It scored prompt accuracy and changes in visual style separately. The astronaut shows why.

<figure class="strip">
  <a href="images/astronaut-comparison.webp"><img src="images/astronaut-comparison.webp" width="1616" height="536" alt="Four versions of an astronaut on horseback. The base model, epoch 4 and epoch 4 plus DPO resemble photographs. Epoch 8 draws a framed illustration with ink outlines and a huge moon."></a>
  <figcaption><strong>“An astronaut riding a horse on the moon.”</strong> Seed 0, guidance 5, temperature 1. All four versions get the rider and horse into the picture. Only the epoch 8 version looks like a comic panel.</figcaption>
</figure>

All four pictures put an astronaut on horseback. At epoch 8, even the moon looks like it belongs in a comic. A score for following instructions alone would have missed that.

### Which checkpoint would I keep?

| Adapter | Held-out loss | Comic points | Style shifts |
|:---|---:|---:|---:|
| Epoch 4 | 4.1432 | 6 | 0 of 40 |
| Epoch 4 + DPO | 4.1428 | 3.5 | 0 of 40 |
| Epoch 8 | **3.9595** | **9.5** | 9 of 40 |

The reviewer flagged seven clear shifts and two milder ones at epoch 8 across five prompts. Prompt accuracy was closer, with 72 out of 80 for epoch 4 and 69 for each alternative.

Zero style shifts still left counting and placement errors. A cartoon by default also leaves open whether Janus could draw the same scene as a photograph on request. This small test covered image generation only.

**Epoch 8** won the most votes for comics. So why did I use **epoch 4** for [*Fewer Meetings*](#fewer-meetings)?

### One merged model or a choice of adapters?

To generate pictures with an adapter, I [merged it into a copy of Janus](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/sample.py). The same weights handled comics and general prompts. Here’s the [PEFT call with its optional safety check](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora#peft.LoraModel.merge_and_unload).

```python
merged_model = model.merge_and_unload(safe_merge=True)
```

I could reload the original Janus, but I couldn’t switch the adapter off inside that merged copy. For a single model handling both comics and everyday requests, epoch 4 struck the better balance.

For a multi-task service, I’d trade a little inference speed for a [LoRA gateway](https://docs.vllm.ai/en/latest/features/lora/) that selects **epoch 8** for comics and leaves other requests on the base model. A [mixture of experts (MoE)](https://huggingface.co/blog/moe) takes a related idea inside the model, routing tokens to different experts within a layer.

## What I learned beyond drawing comics

An open-weight model comes with skills I already rely on. **I’d design both tests before fine-tuning** and save the base model’s answers for comparison.

If I were teaching an assistant to support a software product, I’d hold out real support questions. I’d also benchmark its everyday programming skills. A better explanation of an API won’t help much if the sample code stops working.

### How much could Janus learn from a close call?

In five of the 16 pairs comparing guidance settings, I liked the rejected drawing’s lines better. In all five, I rated the winner higher for scene accuracy. My vote told Janus which drawing won and left out why.

Would I pick the same one next week? Would another reader agree? I didn’t measure either. DPO used my choices directly. [Group Relative Policy Optimization (GRPO)](https://arxiv.org/abs/2402.03300) compares rewards across outputs for the same prompt. If I based those rewards on the same votes, I’d face the same ambiguity. [Code that passes a test](https://arxiv.org/html/2501.12948v1) offers a clearer signal.

I tried only DPO. After 70 pairs and nine updates, it fit my choices better without a clear gain on fresh scenes. That’s where I stopped. Before another round, I’d vote again on a shuffled sample and ask another reader to do the same. I’d score likeness and action separately. “Which drawing is better?” was a tough call. “Is the Boss holding the umbrella?” was easy.

I wanted Janus to draw a comic when I asked for one. Half the experiment was finding out what it would draw when I didn’t.
