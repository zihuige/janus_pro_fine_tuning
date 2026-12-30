---
layout: default
title: "Helping AI artist draw my favorite comics"
description: "Exploring LoRA post-training on Janus-Pro 7B multimodal model"
---

I wanted to find out firsthand what it takes to teach a large language model a skill in a field I know well. I had a limited budget for computing and a lifetime of experience sitting in meetings.

*Dilbert* has long been one of my favorite comics. I could tell who was about to say something ridiculous before I read the first word. Could I describe an office joke to a general-purpose model and get back three drawings in which I could recognize the same two people?

I picked [DeepSeek’s Janus-Pro 7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B). It has open weights, understands images, generates them, and fit on a single GPU I could rent by the hour. I started by describing the glasses, the striped tie and the two points of the Boss’s hair.

<figure class="strip">
  <a href="images/before.webp" aria-label="Enlarge the saved base model example"><img src="images/before.webp" width="1440" height="530" alt="Three early panels with a floating head, wandering hair, changing faces and speech balloons full of invented symbols."></a>
  <figcaption><strong>Before fine-tuning.</strong> I saved this row from an early contact sheet. I asked for the artwork. Janus supplied some dialogue of its own.</figcaption>
</figure>

The first panel has a desk, a monitor, a tie, two pairs of glasses and about one and a half people. By the third panel, I’m trying to work out who’s who again. That’s a long interruption in a five-second joke.

Here’s the strip I ended up making.

<figure class="strip" id="fewer-meetings">
  <a href="images/fewer-meetings.webp" aria-label="Enlarge Fewer Meetings"><img src="images/fewer-meetings.webp" width="1440" height="535" alt="The Boss says, “We’re eliminating unnecessary meetings.” Dilbert asks, “Does that mean I can get back to work?” The Boss says, “We’ll need a weekly meeting to discuss that.”"></a>
  <figcaption><strong>Fewer Meetings.</strong> Janus drew the panels independently. I wrote the joke, chose one drawing from 15 for each panel, cleaned up stray speech marks and added the lettering and pointers. The last line belongs to the Boss.</figcaption>
</figure>

I changed the prompts along the way. The two strips show where I started and what I could make by the end. I’ll come back to what happened when I gave both models exactly the same instructions.

*Dilbert* is Scott Adams’s copyrighted work. This is an unofficial experiment for my personal recreation and education. The illustrations are AI-generated, and the educational label grants no rights to reuse the original comics. I’m grateful to GPT and Claude, my AI collaborators in the exploration.

## A comic strip in 384 pixels

My copy of the [Internet Archive collection](https://archive.org/download/dilbert-1989-2023-complete.-7z_202303) contained 12,384 image files, from April 1989 to March 2023. Before I could decide how many strips to use, I had to answer a smaller question. How much of one strip could Janus actually draw?

At the model’s **384 × 384** output resolution, three side-by-side panels would get about 128 pixels of width apiece. The dialogue has to share that space with two faces and whatever they’re holding. I decided to give the whole square to one panel and do the lettering myself.

I separated the panels, located the lettering with optical character recognition and erased the text. I concentrated on the 2008–2014 period, when I could usually count on Dilbert wearing a white shirt and a striped tie. I narrowed the cast to Dilbert and the Boss. I wanted to see whether a change in a caption would move a coffee mug from one man’s hand to the other.

### What the model learns

[Janus-Pro](https://arxiv.org/abs/2501.17811) uses a shared autoregressive transformer with different ways of representing images for understanding and generation. For understanding, a visual encoder extracts features that help the model answer questions about a picture. For generation, a **vector quantizer** turns a picture into a sequence of numbers.

In the [7B checkpoint I used](https://huggingface.co/deepseek-community/Janus-Pro-7B), a picture becomes a 24 × 24 grid of 576 image tokens. Each one is an index into a dictionary of 16,384 visual codes. The transformer predicts the next code given the caption and the codes so far. A decoder turns the completed grid back into pixels.

That gave me a way to test the whole premise for the cost of a few seconds of computation. I wish I’d thought of it a week earlier.

## The week of blurry lines

I spent about a week trying to sharpen the drawings. I changed the captions, the mix of characters, the era of the strip, the learning rate, the batch size and the number of training steps. I tried giving more weight to edges, training the image generation head and turning up guidance at sampling time. Sometimes I got a better face. I kept getting soft outlines.

Eventually I took the language model out of the experiment. I passed **36 real panels** through the image tokenizer and decoded the resulting tokens straight back into pictures. No prompt. No sampling. No training.

The lines were already blurry.

I’d been asking the model to predict damaged answers. I set aside the rankings from those early experiments and looked at the piece of code that chose the answers.

### A lot of ways to come in first

My image tokenizer measured the squared distance from each image vector to each dictionary entry in **bfloat16**. At that precision many distances rounded to the same value. When I replayed the lookup, roughly 92% of positions had a tie for the smallest distance. The first matching index won. The first 128 entries in a dictionary of 16,384 accounted for 46.4% of the saved tokens.

Two details mattered. I needed more precision for the comparison, and the [Janus reference implementation](https://github.com/deepseek-ai/Janus/blob/main/janus/models/vq_model.py) normalizes both vectors to unit length. Once they’re normalized, finding the nearest entry is equivalent to finding the largest dot product.

```python
with torch.autocast(device_type=latents.device.type, enabled=False):
    z = latents.permute(0, 2, 3, 1).flatten(1, 2).float()
    z = F.normalize(z, dim=-1)
    codes = F.normalize(codebook.float(), dim=-1)
    return (z @ codes.T).argmax(dim=-1)
```

I kept the image encoder in bfloat16 for this comparison and changed only the lookup. A higher peak signal-to-noise ratio (PSNR) means the reconstructed pixels are closer to the original.

| Lookup on the same 36 panels | Mean PSNR | IDs below 128 |
|:---|---:|---:|
| Original bfloat16 distance | 18.68 dB | 46.43% |
| Float32 distance | 21.93 dB | 0.42% |
| Normalized float32 lookup | **22.71 dB** | 0.71% |

This was a problem with assigning **image** tokens. The text tokenizer stayed the same. I kept the frozen language model in bfloat16 throughout. For the later sweep I also moved the image encoder to float32 while computing the training targets.

### A sharp drawing can still be wrong

I reran a 433-panel experiment with the corrected lookup, holding the base model, seed and training settings fixed. In 30 blind comparisons, I preferred the corrected version’s lines 28 times and called two ties. For accuracy of the scene it won just four times, lost eight and tied 18.

Why would Janus draw a beautifully crisp Boss in the wrong chair?

I checked the 210 captions with both characters. Every cast list named them. **Zero** of the sentences describing the action used either name. A description of a man seated behind a desk and another standing beside him had left the most important choice to Janus.

I rewrote the descriptions to say who sat, who stood and on which side. Then I could swap just the names and check whether the drawing changed. On scene accuracy the new version won 21 comparisons, lost five and tied four. I’d also removed three panels, changing the training order and update count. I took the result as encouragement to keep the names, with some uncertainty about how much credit they deserved.

After a final review I had **411 panels**. Dilbert appeared alone in 76, the Boss alone in 133, and both appeared in 202. All the experiments that follow used the corrected lookup.

## Fine-tuning on one L4

I rented a Google Cloud Compute Engine VM with one NVIDIA L4 and 24 GB of GPU memory. A matching [G2 configuration](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) is `g2-standard-8`, with eight virtual CPUs and 32 GB of system memory. A practical starting point is a PyTorch Deep Learning VM with the NVIDIA driver, a 150 GB boot disk for the environment and checkpoints, and a quick `nvidia-smi` check before downloading the model. I cached the weights on disk and set the VM to shut down 30 minutes after work finished.

[Low-rank adaptation (LoRA)](https://arxiv.org/abs/2106.09685) let me freeze the 7B model and train a pair of small matrices alongside each selected linear projection. I used the four attention projections and three feed-forward projections in each language-model layer. That left **37,478,400 trainable parameters**. I kept the image tokenizer, decoder and output head fixed.

```python
model.requires_grad_(False)
config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
adapter = get_peft_model(model, config)
```

The core of supervised fine-tuning (SFT) was ordinary next-token prediction. During training I supplied the correct preceding image codes, a technique called *teacher forcing*. The last position of the prompt predicts the first code. Code 575 predicts code 576.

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

I processed one panel at a time. Gradient checkpointing traded some extra computation for memory. I accumulated gradients over 32 panels before an optimizer step, with 27 in the last group of each epoch. That gave me 13 updates per pass through the 411 panels.

| Setting | Supervised sweep |
|:---|:---|
| LoRA | Rank 16, alpha 32, dropout 0.05 |
| Optimizer | AdamW, zero weight decay, gradient norm clipped at 1 |
| Learning rate | Nominal 0.0002, 20-update warmup multiplied by cosine decay toward 0.00002 |
| Conditioning | Hide 10% of captions, no guidance during training |
| Schedule | Seed 0, 32 epochs, 416 updates in one continuous run |

The [lookup and loss](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/model.py) and [training loop](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/train.py) are on GitHub.

## When should I have stopped?

In my earlier runs I’d watched training loss drop without seeing better drawings. I wanted to know whether the tokenizer fix had taken care of that problem too.

I saved adapters at six points in one run. At each stop I measured how well Janus could predict the image tokens of 12 panels I’d set aside. Lower loss means the model assigned more probability to the right answer.

<div id="loss-chart"></div>

| Epoch | Updates | Minutes | Train | Held out |
|:---|---:|---:|---:|---:|
| Base | 0 | 0 | — | 5.173 |
| 1 | 13 | 5.6 | 5.111 | 4.964 |
| 2 | 26 | 11.3 | 4.808 | 4.586 |
| 4 | 52 | 22.8 | 4.301 | 4.143 |
| **8** | **104** | **45.9** | **3.770** | **3.960** |
| 16 | 208 | 92.0 | 2.648 | 4.650 |
| 32 | 416 | 184.3 | 1.097 | 9.674 |

*Loss is in nats per image token. Training averages the epoch, including hidden captions. Held-out loss uses the saved checkpoint and complete captions. Minutes cover training only.*

At epoch 16, seeing training loss reach 2.65 felt like progress. In earlier experiments I had struggled to get it below four. By then I’d already passed the best checkpoint I measured.

**Every one of the 12 held-out panels scored best at epoch 8.** By epoch 32 every one scored worse than it had with the base model. Training loss was still falling. Fixing the tokenizer had improved the lines, but I could still overfit.

The drawings told a similar story. An AI assistant reviewed four comic prompts with checkpoint labels hidden, using one seed and guidance 7. At epoch 2 the solo characters were recognizable, but they traded places in the paired scenes. By epoch 4 they stood on the requested sides. At epoch 8 the profiles looked particularly clean. Later, the figures shrank toward the bottom of the panel and it became hard to tell where a tie ended and a coffee mug began.

Eight of the 12 test panels shared a strip date with a training panel. The other four also favored epoch 8, but four examples don’t tell me much about unfamiliar scenes. Next time I’d hold out whole strips before selecting panels.

## What happened to the pelican?

I’d borrowed a question from [Simon Willison’s pelican-on-a-bicycle test](https://simonwillison.net/2024/Oct/25/pelicans-on-a-bicycle/). His test asks for SVG. I just wanted to see what happened when I asked my newly trained office cartoonist for a picture of a pelican riding a bicycle.

With the same two seeds and guidance 5, both epoch 4 pelicans still looked photographic. At epoch 8 one looked illustrated and the other had a detached wheel. By epoch 32 one bird was turning into a human commuter.

That gave me a reason to keep epoch 4. Could I improve the comics with a little feedback while keeping more of the base model’s range?

### What makes one drawing better?

Classifier-free guidance (CFG) changes how strongly the prompt steers sampling. I drew 128 panels using eight new prompts, two seeds, two checkpoints and four guidance scales. I ranked the four settings side by side with labels hidden. Temperature stayed at 1.

At both checkpoints, CFG 3 earned the most first-place credit for line quality and CFG 9 for following the scene. My overall favorite depended on the checkpoint. CFG 9 won eight of 16 sets at epoch 4. CFG 5 won eight of 16 at epoch 8. I chose **epoch 4 with CFG 8** for the next round, a compromise between 7 and 9. I hadn’t tested 8 in that sweep.

The ballots also gave me 42 usable preferences for epoch 4. On fresh scenes at CFG 8 I compared two seeds at a time, picked a favorite 28 times and called four ties. I now had 70 choices across 36 prompts.

### Could Janus learn from my votes?

With [direct preference optimization (DPO)](https://arxiv.org/abs/2305.18290), I could use each choice to increase the relative odds of my preferred drawing under the same prompt. I kept the original 576 sampled codes for each drawing. I scored them with the epoch 4 adapter, saved those scores as a fixed reference and trained a copy of the adapter.

I gave each prompt equal weight so the first eight prompts wouldn’t dominate. One pass took nine updates, four prompts per update, with a learning rate of 0.000005 and a DPO coefficient of 0.1.

The loss dropped from 0.693 to 0.395. The odds moved in the direction of my vote for 61 of 70 training pairs, mostly because the rejected drawings became less probable. Held-out image-token loss barely moved, from 4.1432 to 4.1428.

Then I judged 24 fresh three-way comparisons at CFG 8. Six situations, two ways of assigning the characters, two seeds. The order was shuffled. I could split a point between tied favorites or reject the whole set.

| Adapter | Outright wins | Shared wins | Points |
|:---|---:|---:|---:|
| Epoch 4 | 6 | 0 | 6 |
| Epoch 4 + DPO | 2 | 3 | 3.5 |
| Epoch 8 | 8 | 3 | **9.5** |

I’d previously seen three examples with labels. Removing them costs each adapter one point. The most revealing number for me was **five**. That’s how often I rejected all three drawings.

Two of those rejections came when I asked the Boss to hold an open red umbrella while Dilbert stood in a puddle. In one drawing, both men were in the right places. So was the umbrella. It was floating.

I saw no clear gain from this round of DPO. Some of my training votes were close calls. Others traded a better face for a worse hand. I’d told the model which image I preferred and thrown away the reason. Next time I’d record confidence and ask separate questions about likeness and action. “Is the Boss holding the umbrella?” is a much easier question to answer consistently.

## Back to the meeting

Epoch 8 was my favorite for the new comics. For a separate check an AI assistant compared 20 general prompts at two seeds apiece, with the base image visible and the adapters shuffled. It saw seven clear shifts in visual style and two milder ones at epoch 8, and none at epoch 4 or after DPO. That small check, which included the two familiar pelicans, persuaded me to use the **epoch 4 supervised adapter** for the strip.

I put the Boss on the left and Dilbert on the right against a pale green wall. I tried seating them at a large conference table, too. The table got plenty of room. Their expressions got harder to read. I went back to the standing version.

For a fairer check I gave the base model and the adapter the same three standing prompts, seed 0, CFG 8 and temperature 1. I looked at the first drawing for each panel, before lettering or selection. In the first one I’d asked the Boss to raise a finger. The base model gave me the pointing arm and left out its owner. With the adapter I could follow the conversation across the three panels.

For [the finished strip](#fewer-meetings) I chose seeds 4, 9 and 14. There are still problems with the hands and the tie. And I had to make sure the last speech line pointed to the Boss. Getting that little curve wrong gives the punch line to the wrong man.

I started out trying to get the Boss’s head back on his shoulders. I ended up deciding how far apart he ought to spread his hands when he announced the weekly meeting.
