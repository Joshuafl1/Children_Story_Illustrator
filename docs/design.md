# Design decisions and related work

## How the pipeline fits together

```
story text ──► Qwen3-4B planner ──► review pass ──► StoryPlan (JSON)
                (in-context examples)               characters, looks, pages, objects
                                                         │
                     ┌───────────────────────────────────┘
                     ▼
        FLUX.2 klein: one reference per character ──► one reference per changed look
                                                        (edit vs. fresh, picked by CLIP)
                     │
                     ▼
        FLUX.2 klein: 3 drafts per page, conditioned on the references of the
        characters on that page ──► CLIP ViT-B/32 picks the best draft
                     │
                     ▼
        Pillow typesetting (Andika font, 4 layouts) ──► PDF
                     │
                     ▼
        Evaluation: CLIP ViT-L/14 text match, DINOv2 character match, timing
```

## Design decisions

Each decision below was made after trying the alternative. The evidence is in the repository.

**1. FLUX.2 [klein] multi-reference instead of SDXL + IP-Adapter.**
We built four SDXL variants first (`generate.py`). IP-Adapter injects one image embedding into every cross-attention layer, so with two characters the features mix: Duck became a hedgehog, or Pip turned green. Masking each reference to half of the picture (`ip_multi`) helped, but it forces the layout and still swapped features when characters touched. FLUX.2 klein reads several reference images as extra tokens in the same transformer sequence, so the model itself decides which reference goes where. Evidence: `docs/images/evolution.jpg` and the method comparison in `docs/results/`. Cost: FLUX.2 needs bfloat16, so it needs an L4 or A100 instead of a free T4.

**2. A local open-weight planner (Qwen3-4B-Instruct) instead of a paid API.**
The planner runs on the same GPU, so the product costs nothing per book, works offline and keeps a family's story private. A 4B model makes more planning mistakes than a large API model. We made up for that with a fixed JSON schema, examples in the prompt (in-context learning), a second review pass that re-reads the story and fixes the plan, and code that repairs common mistakes (scenery listed as a character; clothing described instead of naming a look). Only one model is in memory at a time: Qwen is unloaded before FLUX loads.

**3. Structured "looks" instead of free-text appearance notes.**
Our first fix for the hat was a sentence in the prompt ("Pip is not wearing his hat"). It failed because the reference picture shows the hat, and the picture outweighs the text. We then tried a `without` list with an edited reference, and finally named looks (`default`, `no hat`, `pajamas`), each with its own reference picture. The planner only has to choose a look name per page, which a small model does reliably, and the image side gets a picture that matches. Evidence: failure D in the README's error analysis; Pip is hatless on pages 2–4 of the final book.

**4. Best-of-3 with one CLIP model, evaluation with different models.**
Drawing three drafts and keeping the best catches whole-picture failures (two Pips) at 3× the drawing time. The selector scores each draft by how well it matches the page text and how close it is to the character references. If we evaluated with the same CLIP model, best-of-3 would look good by construction, so evaluation uses CLIP ViT-L/14 and DINOv2, which the selector never sees.

**5. Typeset text instead of text drawn by the image model.**
Image models misspell words and render them at random sizes, and children learning to read need correct, clear text. Text is placed with Pillow in Andika, a font made for beginning readers, and full-page layouts put the text in the calmest part of the picture (found with an edge filter).

**6. The author chooses the style; the code keeps it consistent.**
The style is one short phrase added to every prompt and to every reference, so pages and references match. Styles are kept short because the SDXL text encoder (CLIP) truncates prompts at 77 tokens; we hit that limit early on.

## Related work

**Training-free consistency inside the model.** StoryDiffusion replaces self-attention with *Consistent Self-Attention*, which lets each image attend to tokens sampled from the other images in the batch, without training ([Zhou et al., 2024, arXiv:2405.01434](https://arxiv.org/abs/2405.01434)). FLUX.2 klein's multi-reference input works in a similar spirit (reference tokens join the attention sequence), but the references are explicit pictures we draw and check first, so we can change a character's look partway through a story, which batch-shared attention does not support directly.

**Image-prompt adapters.** IP-Adapter adds a separate cross-attention layer for image features next to the text one (*decoupled cross-attention*), so a reference picture can steer a frozen text-to-image model ([Ye et al., 2023, arXiv:2308.06721](https://arxiv.org/abs/2308.06721)). It is our `ip_adapter` and `ip_multi` baselines. Its weakness for stories is that one embedding is applied to the whole image, which explains the feature mixing we saw with two characters.

**Per-character adapters.** CharCom composes one LoRA adapter per character at inference time on a frozen diffusion model ([Wang et al., 2025, arXiv:2510.10135](https://arxiv.org/abs/2510.10135)). It gives strong identity but needs training an adapter for every character; StoryBoard must work on any story the author types in, so we use references drawn on the fly instead.

**Explicit story state.** StoryState keeps an editable state (a character sheet, world and style settings, and per-page scene constraints) maintained by LLM agents, and derives image prompts from it ([Sarkar et al., 2026, arXiv:2602.01305](https://arxiv.org/abs/2602.01305)). Our `StoryPlan` is the same idea at a smaller scale: characters, looks, per-page characters and objects, all produced by a local LLM.

**Detect and repair.** Audit & Repair uses a vision-language model to find inconsistencies across panels (wrong outfit, changed hair) and fixes only those panels with image editing ([Akdemir et al., 2025, arXiv:2506.18900](https://arxiv.org/abs/2506.18900)). Our best-of-3 selector is a cheaper version of the "audit" step; adding a VLM check for object counts and holders is the natural fix for our remaining failures A and B.

**Evaluation.** ViStoryBench evaluates story visualization with automatic metrics for character consistency against references and for alignment with the script, validated with human studies ([Zhuang et al., 2025, arXiv:2505.24862](https://arxiv.org/abs/2505.24862)). We follow the same split (reference-based character match plus text match) with CLIP ([Radford et al., 2021, arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) and DINOv2 ([Oquab et al., 2023, arXiv:2304.07193](https://arxiv.org/abs/2304.07193)). CLIP text match cannot check counts or who holds what; question-answering metrics such as TIFA ([Hu et al., 2023, arXiv:2303.11897](https://arxiv.org/abs/2303.11897)) can, which is why we also read every page ourselves.

**Models we build on.** FLUX.2 [klein] 4B (Black Forest Labs, rectified-flow transformer; [model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)); SDXL ([Podell et al., 2023, arXiv:2307.01952](https://arxiv.org/abs/2307.01952)); Qwen3 ([Qwen Team, 2025, arXiv:2505.09388](https://arxiv.org/abs/2505.09388)).
