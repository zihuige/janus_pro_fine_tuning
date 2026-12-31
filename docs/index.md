---
layout: default
title: "Helping AI artist draw my favorite comics"
description: "Exploring LoRA post-training on Janus-Pro 7B multimodal model"
---

![visitors](https://api.visitorbadge.io/api/visitors?path=zihuige.github.io%2Fjanus_pro_fine_tuning&label=visitors&countColor=%23263759)

I wanted to find out firsthand what it takes to teach a general-purpose model a skill specific to one domain. **How much could I teach it without losing what it already did well?**

I had a modest computing budget and a lifetime of experience sitting in meetings. So I picked office comics.

*Dilbert* has long been one of my favorite comics. I could tell who was about to say something ridiculous before I read the first word. Could I describe an office joke to a model and get back three panels in which I could recognize the same two people?

I picked [DeepSeek’s Janus-Pro 7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B), an open-weight multimodal model that can both interpret and generate images. It fit on a single GPU I could rent by the hour. I started by describing Dilbert’s round glasses, his upturned striped tie and the two tufts of hair on the Boss’s head.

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

I was happy with the strip, but I’d rewritten the prompts and picked my favorites from 45 drawings. That left two questions open. Could Janus draw Dilbert in a scene it hadn’t seen during fine-tuning? And if I asked it for something completely unrelated tomorrow, would I still get a comic panel?

*Dilbert* is Scott Adams’s copyrighted work. This unofficial experiment was for my personal recreation and education. The illustrations are AI-generated, and the educational label grants no rights to reuse the original comics.

My thanks to GPT and Claude, my AI partners in this exploration.

## A comic strip in 384 pixels

My copy of the [Internet Archive collection](https://archive.org/download/dilbert-1989-2023-complete.-7z_202303) contained 12,384 image files spanning April 1989 to March 2023. Before I could decide how many strips to use, I had to work out how much of a single strip Janus could draw.

Janus generates a **384 × 384** image. If I squeezed three panels side by side into that square, each would get about 128 pixels of width. The dialogue would have to share that space with two faces and whatever the characters were holding. I decided to give each panel the whole square and add the lettering separately.

I split the strips into panels, used optical character recognition to locate the dialogue and erased the text. I wanted Janus to capture the look of the strip and follow a simple direction. If I changed “Dilbert holds a coffee mug” to “The Boss holds a coffee mug,” would the mug change hands?

### What the model learns

[Janus-Pro](https://arxiv.org/abs/2501.17811) uses one transformer for two jobs. When I ask a question about a picture, a visual encoder extracts features that help the model answer. When I want to teach it to draw, a different encoder and a **vector quantizer** turn each training picture into a sequence of numbers.

In the [7B checkpoint I used](https://huggingface.co/deepseek-community/Janus-Pro-7B), that sequence represents a 24 × 24 grid of 576 image tokens. Each token points to one of 16,384 entries in a visual dictionary. Given a caption and the tokens so far, the transformer predicts the next token. A decoder turns the completed grid back into pixels.

That last step gave me a cheap way to check what I was asking the model to learn. I wish I’d thought of it a week earlier.

## The week of blurry lines

I spent about a week trying to sharpen the drawings. I changed the captions, the learning rate, the batch size and the number of training steps. I tried giving more weight to edges, training the image generation head and turning up guidance when sampling.

I also wondered whether I was asking Janus to learn too many variations at once. I narrowed the cast from the whole office to five regulars, then to just Dilbert and the Boss. I settled on strips from 2008 through 2014, when I could usually count on Dilbert wearing a white shirt and a striped tie that curled up at the end.

Sometimes I got a better face. I kept getting soft outlines.

Eventually I took the language model out of the experiment. I ran **36 real panels** through the image tokenizer and decoded the tokens straight back into pictures. No prompt. No sampling. No training.

The lines were already blurry.

The model had been learning from damaged targets. I couldn’t tell which of my week’s experiments had helped, so I set those comparisons aside.

### What happens when the nearest codes tie?

The [checkpoint](https://huggingface.co/deepseek-community/Janus-Pro-7B) stores its weights in **bfloat16**. DeepSeek’s [inference examples](https://github.com/deepseek-ai/Janus) use that precision both to answer questions about images and to generate them. I’d used the same precision to choose the image tokens that would serve as the correct answers during training. That’s where I got into trouble.

For each position in the grid, my tokenizer calculated the squared distance from the image vector to every entry in the dictionary. In bfloat16, many of those distances rounded to the same number. When I replayed the lookup, roughly **92% of positions** had a tie for the shortest distance. The first matching index won.

The first 128 entries made up less than 1% of the dictionary. They accounted for **46.4% of the saved tokens**.

I switched the lookup to **float32**. I also followed the [Janus reference implementation](https://github.com/deepseek-ai/Janus/blob/main/janus/models/vq_model.py) and normalized both the image vectors and the dictionary entries to unit length. With that change, the largest dot product identifies the nearest entry. It’s also the entry with the highest cosine similarity.

```python
def normalized_ids(latents, codebook):
    with torch.autocast(device_type=latents.device.type, enabled=False):
        z = latents.permute(0, 2, 3, 1).flatten(1, 2).float()
        z = F.normalize(z, dim=-1)
        codes = F.normalize(codebook.float(), dim=-1)
        return (z @ codes.T).argmax(dim=-1)
```

To see how much each change helped, I kept the image encoder in bfloat16 and varied only the lookup. I compared each reconstruction with its original using peak signal-to-noise ratio (PSNR). Higher scores mean a closer match.

| Lookup on the same 36 panels | Mean PSNR | IDs below 128 |
|:---|---:|---:|
| Original bfloat16 distance | 18.68 dB | 46.43% |
| Float32 distance | 21.93 dB | 0.42% |
| Normalized float32 lookup | **22.71 dB** | 0.71% |

Most of the improvement came from switching to float32. With both changes in place, the share of tokens assigned to the first 128 entries fell from 46.4% to 0.71%.

The bug was in the **image tokenizer**. I left the text tokenizer alone and kept the frozen language model in bfloat16. For the training run below, I also moved the image encoder to float32 when computing the targets.

## Fine-tuning on one L4

After reviewing the pictures and captions, I had **411 panels**. Dilbert appeared alone in 76, the Boss alone in 133, and both appeared in 202. All the results below use the corrected lookup.

I rented a Google Cloud VM with one NVIDIA L4 and 24 GB of GPU memory. A [G2 instance](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) such as `g2-standard-8` pairs that GPU with eight virtual CPUs and 32 GB of system memory. For a similar setup, I’d start with a PyTorch Deep Learning VM, the NVIDIA driver and a 150 GB boot disk for the environment and checkpoints. I’d check that `nvidia-smi` sees the L4 before downloading the weights.

[Low-rank adaptation (LoRA)](https://arxiv.org/abs/2106.09685) let me freeze the 7B model and train a pair of small matrices alongside each selected linear projection. I used the four attention projections and three feed-forward projections in each language-model layer. That left **37,478,400 trainable parameters**. I kept the image tokenizer, decoder and output head fixed.

Since the original weights stayed intact, I could always switch off the adapter to get the original Janus back. What interested me was whether I’d *need* to. Could I leave the adapter on and let the prompt tell Janus when to draw a comic?

```python
model.requires_grad_(False)
config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
adapter = get_peft_model(model, config)
```

Supervised fine-tuning (SFT) came down to predicting the next image token. During training I supplied the correct preceding tokens, a technique called *teacher forcing*. The model predicts the first image token from the prompt alone. To predict the 576th, it gets the prompt and the first 575 tokens.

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

To fit the run on one L4, I used gradient checkpointing and processed one panel at a time. I accumulated gradients in groups of 32 panels, with 27 in the last group. That gave me 13 optimizer steps per epoch.

| Setting | Supervised sweep |
|:---|:---|
| LoRA | Rank 16, alpha 32, dropout 0.05 |
| Optimizer | AdamW, zero weight decay, gradient norm clipped at 1 |
| Learning rate | Nominal 0.0002, 20-update warmup multiplied by cosine decay toward 0.00002 |
| Conditioning | Hide 10% of captions, no guidance during training |
| Schedule | Seed 0, 32 epochs, 416 updates in one continuous run |

The [lookup and loss](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/model.py) and [training loop](https://github.com/zihuige/janus_pro_fine_tuning/blob/main/janus_lora/train.py) are on GitHub.

## How would I know if the fine-tuning worked?

In my earlier runs, I’d watched training loss fall while the drawings barely improved. A lower loss told me that Janus was getting better at predicting the image tokens of the panels I kept showing it. I cared about the next drawing I’d ask it to make.

Before the 32-epoch sweep, I set aside two kinds of tests. I wanted to measure both what Janus learned about comics and how well it preserved its general drawing skills.

**The held-out test asked how well the new skill carried over to other comics.** I set aside 12 real panels and kept them out of training. For each one, I gave Janus the full caption and asked how much probability it assigned to the actual drawing, one image token at a time. I could score exactly the same answers at every checkpoint, without a lucky draw changing the result.

**The benchmark asked what happened to the model’s other skills.** I’d reserved 20 general image prompts. Some specified a medium, like a watercolor of a mountain lake. Others tested counting or placement, like three black cats on a wall or a green apple to the left of a red one. I kept these prompts out of both supervised and preference training.

I used the original Janus as my baseline. For each visual comparison, I gave the base model and the adapted model the same prompt and random seed. Did they follow the instructions equally well? Had the comic style crept into a scene where I hadn’t asked for it?

### What the held-out test told me about when to stop

I saved six checkpoints during the sweep and measured loss on the same 12 held-out panels at each one. Lower loss means Janus assigned more probability to the correct image tokens. How long would progress on the training panels carry over to the ones I’d set aside?

<figure class="strip" id="loss-chart">
  <a href="images/loss-curve.png"><img src="images/loss-curve.png" width="2160" height="1104" alt="Training loss falls from 5.11 at epoch 1 to 1.10 at epoch 32. Held-out loss falls from 5.17 for the base model to 3.96 at epoch 8, then climbs to 9.67 at epoch 32."></a>
  <figcaption><strong>When the curves part ways.</strong> The green squares show the average training loss for each epoch. The red circles show the base model and the six checkpoints I evaluated on the same 12 held-out panels.</figcaption>
</figure>

| Epoch | Updates | Minutes | Train | Held out |
|:---|---:|---:|---:|---:|
| Base | 0 | 0 | — | 5.173 |
| 1 | 13 | 5.6 | 5.111 | 4.964 |
| 2 | 26 | 11.3 | 4.808 | 4.586 |
| 4 | 52 | 22.8 | 4.301 | 4.143 |
| **8** | **104** | **45.9** | **3.770** | **3.960** |
| 16 | 208 | 92.0 | 2.648 | 4.650 |
| 32 | 416 | 184.3 | 1.097 | 9.674 |

*Loss is in nats per image token. Training loss is the average for the epoch. Held-out loss uses the saved checkpoint and full captions. Times cover training only.*

**All 12 held-out panels had their lowest loss at epoch 8**, about 46 minutes into training. Over the next 24 epochs, training loss fell from 3.77 to 1.10 while held-out loss climbed from 3.96 to 9.67. By epoch 32, every held-out panel scored worse than it had with the base model. The adapter was overfitting.

### Did the drawings get better too?

The held-out test gave Janus the correct preceding tokens at each step. When Janus draws a new panel, it has to live with its own choices. I wanted to see whether the checkpoint with the lowest held-out loss also made the most convincing drawings.

Here’s the same request for Dilbert at his computer at every checkpoint.

<figure class="strip">
  <a href="images/dilbert-epochs.webp"><img src="images/dilbert-epochs.webp" width="1616" height="1000" alt="Dilbert at a desk, from the base model through epochs 1, 2, 4, 8, 16 and 32. His profile and upturned tie are clear at epoch 8. Both he and the monitor shrink in the last two panels."></a>
  <figcaption><strong>Dilbert at his desk.</strong> Seed 0, guidance 7, temperature 1. At epoch 4 he’s looking at me. At epoch 8 he’s looking at his monitor. By epoch 32 he could use a bigger screen.</figcaption>
</figure>

### Did the comic style carry over to other drawings?

One prompt from the benchmark makes the trade-off easy to see. I borrowed [Simon Willison’s pelican on a bicycle](https://simonwillison.net/2024/Oct/25/pelicans-on-a-bicycle/). He asks for SVG. I left the medium unspecified so I could see what kind of picture Janus chose to draw at each checkpoint.

<figure class="strip">
  <a href="images/pelican-epochs.webp"><img src="images/pelican-epochs.webp" width="1616" height="1000" alt="A pelican riding a bicycle at seven stages. The bird looks photographic through epoch 4, becomes an illustration at epoch 8 and gives way to a human-like cyclist by epoch 32."></a>
  <figcaption><strong>“A pelican riding a bicycle.”</strong> Second sample, seed 1, guidance 5, temperature 1. By epoch 32 the bicycle is still there. The pelican seems to have taken an office job.</figcaption>
</figure>

At epoch 4, the pelican looked photographic with both seeds. At epoch 8, the bird above looked like a printed illustration. In the other picture, one wheel had come loose.

I kept both checkpoints. **Epoch 8** gave me the cleanest comic drawings. **Epoch 4** already knew the characters and came closer to the base model’s look on this prompt.

Could I start at epoch 4 and use a little feedback to improve the comics while keeping more of the base model’s range?

## What makes one drawing better?

Before doing any more training, I tried varying classifier-free guidance (CFG), which controls how strongly the prompt steers the drawing. I tested guidance scales of 3, 5, 7 and 9 at epochs 4 and 8, keeping temperature at 1. Eight new prompts and two seeds per prompt gave me 128 panels. I ranked each set of four side by side with the settings hidden.

At both checkpoints, CFG 3 won most often for line quality and CFG 9 for getting the scene right. My overall favorite depended on the checkpoint. CFG 9 won eight of 16 sets at epoch 4. CFG 5 won eight of 16 at epoch 8.

I chose **epoch 4 with CFG 8** for the next round. I wanted the earlier checkpoint and fairly strong guidance. Eight was a compromise between 7 and 9 that I hadn’t tested in the sweep.

The rankings and a separate round of votes comparing seeds gave me 42 usable preferences for epoch 4. On fresh scenes at CFG 8, I compared two seeds at a time, picked a favorite 28 times and called four ties. I now had 70 choices across 36 prompts.

### Could Janus learn from my votes?

[Direct preference optimization (DPO)](https://arxiv.org/abs/2305.18290) gave me a way to teach Janus from those choices. For each pair, the goal was to make the drawing I’d picked more likely relative to the one I’d rejected, given the same prompt.

I kept the 576 tokens Janus had originally sampled for each drawing. That spared me another trip through the image tokenizer. I scored both sequences with the epoch 4 adapter, saved those scores as a fixed reference and trained a copy of the adapter.

To keep the first eight prompts from dominating, I averaged the losses within each prompt and weighted the prompts equally. One pass took nine updates of four prompts each, with a learning rate of 0.000005 and a DPO coefficient of 0.1.

DPO loss dropped from 0.693 to 0.395. On 61 of the 70 training pairs, the odds moved toward my pick. Most of the change came from making the rejected drawing less likely. Held-out image-token loss barely moved, from 4.1432 to 4.1428.

Would I actually prefer the new drawings? I judged 24 fresh three-way comparisons at CFG 8. I used six situations, swapped the characters’ roles in each one and tried two seeds. The order of the three models was shuffled. I could pick a winner, split a point between tied favorites or reject the whole set.

| Adapter | Outright wins | Shared wins | Points |
|:---|---:|---:|---:|
| Epoch 4 | 6 | 0 | 6 |
| Epoch 4 + DPO | 2 | 3 | 3.5 |
| Epoch 8 | 8 | 3 | **9.5** |

I’d already seen three of the comparisons with model labels. Leaving those out takes one point off each adapter and leaves the order unchanged.

The most revealing number for me was **five**. That’s how often I rejected all three drawings.

Two of those rejections came when I asked the Boss to hold an open red umbrella while Dilbert stood in a puddle. In one drawing, both men were in the right places. So was the umbrella. It was floating.

The DPO loss had fallen and the odds had shifted toward my training choices. On fresh scenes, I saw no clear improvement.

## How did the adapters perform on the general benchmark?

I compared all three adapters with the original Janus on the 20 benchmark prompts I’d set aside before the sweep. With two seeds per prompt, guidance 5 and temperature 1, I had 40 side-by-side comparisons.

An AI assistant saw the labeled base image and three drawings in shuffled order, one from each adapter. It judged **how well each drawing followed the prompt** and **whether the visual style had shifted** separately.

The astronaut shows why I wanted both judgments.

<figure class="strip">
  <a href="images/astronaut-comparison.webp"><img src="images/astronaut-comparison.webp" width="1616" height="536" alt="Four versions of an astronaut on horseback. The base model, epoch 4 and epoch 4 plus DPO resemble photographs. Epoch 8 draws a framed illustration with ink outlines and a huge moon."></a>
  <figcaption><strong>“An astronaut riding a horse on the moon.”</strong> Seed 0, guidance 5, temperature 1. All four versions get the rider and horse into the picture. Only the epoch 8 version looks like a comic panel.</figcaption>
</figure>

The epoch 8 picture gets the scene right. If I’d scored only whether there was an astronaut, a horse and a lunar landscape, I’d have missed how a few hundred office cartoons had changed the way Janus drew the moon.

### Which checkpoint would I keep?

Here’s how the same three adapters did on the held-out panels, my votes on fresh comics and the general benchmark.

| Adapter | Held-out loss | Comic points | Style shifts |
|:---|---:|---:|---:|
| Epoch 4 | 4.1432 | 6 | 0 of 40 |
| Epoch 4 + DPO | 4.1428 | 3.5 | 0 of 40 |
| Epoch 8 | **3.9595** | **9.5** | 9 of 40 |

The nine shifts at epoch 8 included seven clear changes and two milder ones, spread across five prompts. The scores for following instructions were much closer. The reviewer gave each drawing up to two points for prompt accuracy. Epoch 4 earned 72 out of 80, and the other two adapters earned 69 each.

The zeros mean the reviewer saw no style shifts in those samples. There were still counting and placement errors. And a change in what Janus draws by default leaves open whether it can still draw the same scene as a photograph if I ask explicitly. This small benchmark covered image generation. It tells me little about Janus’s language skills or image understanding.

For a dedicated comic artist, I’d choose **epoch 8**. It had the lowest held-out loss and won the most points on fresh scenes. For a general-purpose model with a new comic-drawing skill, I’d choose **epoch 4**. It drew recognizable characters while staying closer to the original Janus on the general benchmark. That’s the adapter I used for [*Fewer Meetings*](#fewer-meetings).

## What I learned beyond drawing comics

Part of the appeal of starting with an open-weight model is how much it can already do. That also makes choosing when to stop fine-tuning tricky. Whether I’m adapting a model for illustration, customer support or programming, I want it to pick up a new skill without losing the ones I rely on.

That’s why I’d **design both tests before fine-tuning**. I’d hold out examples that test the domain-specific knowledge or skill I want the model to learn. I’d also run the base model on a benchmark of tasks it already handles well and save its answers for comparison.

Suppose I wanted a general-purpose assistant to answer questions about a software product. I’d reserve real support questions for the held-out test. For the broader benchmark, I’d check whether the assistant could still summarize a memo, write a short program and answer an unrelated question without steering the conversation back to the product.

I’d compare the two sets of results at each checkpoint. If my users were developers, better answers about the product would be worth very little to them if the sample code stopped working.

### How much could Janus learn from a close call?

Sometimes I liked the face in one drawing and the hand in the other. I went back through the 16 DPO pairs where I’d compared different guidance settings. In five of those pairs, I’d ranked the drawing I rejected higher for line quality and the one I picked higher for getting the scene right.

On a close call, would I pick the same drawing a week later? Would another reader agree? I didn’t measure either. Two readers could agree on every detail and still pick different winners because they care about different things. My training pairs recorded which drawing won and left out why.

Would a different training method help? [DPO](https://arxiv.org/abs/2305.18290) learned directly from my pairs. [Group Relative Policy Optimization (GRPO)](https://arxiv.org/abs/2402.03300) compares rewards across several outputs for the same prompt. If I based those rewards on the same subjective votes, I’d face the same ambiguity. With a task like programming, I could instead reward [code that passes a set of tests](https://arxiv.org/html/2501.12948v1).

I tried only DPO. With 70 pairs and nine updates, I couldn’t tell how much the close calls mattered. But Janus was already learning my recorded choices without a clear improvement on fresh scenes. That’s why I stopped after the pilot.

Before training again, I’d reshuffle a sample of the pairs, vote a second time and ask another reader to judge them independently. I’d also keep separate scores for likeness and action. “Which drawing is better?” was often a tough call. “Is the Boss holding the umbrella?” was easy.

I wanted Janus to draw a comic when I asked for one. Half the experiment was finding out what it would draw when I didn’t.
