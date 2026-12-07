# Attribution

## AI-generated code

This project was developed with substantial help from generative AI, as the course policy allows. We reviewed, ran and tested all code and are responsible for it.

| File | AI tool | What was generated | Our changes |
|---|---|---|---|
| `src/storyboard/schema.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/story_parser.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file, including the LLM system prompt | TODO |
| `src/storyboard/flux_generate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/rerank.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/make_books.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/book.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `notebooks/picture_book.ipynb` | Claude (Anthropic, Claude Opus 5.5) | Whole notebook | TODO |
| `src/storyboard/generate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/evaluate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/compare_methods.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `src/storyboard/app.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | TODO |
| `notebooks/method_comparison.ipynb` | Claude (Anthropic, Claude Opus 5.5) | Whole notebook | TODO |
| `README.md`, `SETUP.md`, `models/README.md`, `docs/*.md`, `docs/images/failures.jpg` (layout only; the pictures are from our runs) | Claude (Anthropic, Claude Opus 5.5) | Drafts, including the video scripts in `docs/` | TODO |

Each source file also notes AI generation in its module docstring. "Our changes" should say what you edited, tested or decided yourselves (e.g. "ran on 4 stories, tuned IP-Adapter scale after seeing results"). Add rows for any further AI help (e.g. Cursor/Copilot edits).

The project idea and design were developed together with Claude over several iterations driven by our test runs: starting with SDXL + IP-Adapter, adding per-character masked references after characters swapped features, switching to FLUX.2 multi-reference after research into newer models, then adding look tracking, object lists, best-of-3 selection and the picture-book layout. Claude also did web research on story-visualization methods, children's book styles, layouts and fonts. TODO: describe your own decisions (e.g. choosing children's picture books as the focus, choosing a local LLM, choosing which fixes to pursue after reviewing results).

## What AI generated, what we changed, and what had to be debugged

The AI wrote first versions quickly, but most of them did not work as intended on real stories or on Colab. Each problem below was found by running the code and looking at the output; the fix was then made (by us or with Claude) and re-tested.

**Running on Colab (infrastructure).**
- *RAM crash:* the first version used CPU offloading (`enable_model_cpu_offload`) to save GPU memory, which exhausted Colab's system RAM and killed the session. We turned offloading off by default (it is now an opt-in `--low-vram` flag) and load only one model at a time (Qwen, then FLUX, then the scorer), freeing GPU memory in between (`unload_local_llm()`, `torch.cuda.empty_cache()`).
- *Qwen very slow on a T4:* the generated code loaded Qwen in bfloat16, which a T4 only emulates. Now it picks float16 on GPUs older than compute capability 8.0.
- *Old code still running:* re-uploading the zip triggered an interactive "replace?" prompt and Colab renamed duplicates to `storyboard-ai (1).zip`, so cells silently ran the previous version. The setup cell now unzips with `-o` into a fixed folder, and we restart the runtime after each upload.

**Character consistency (the main rework).**
- *IP-Adapter copied the reference's layout:* every page became a front-facing portrait. Fixed by lowering the adapter scale to 0.4, using a full-body reference, and a different seed per page.
- *Features leaked between characters:* with one reference for the whole picture, Duck became a hedgehog. We first limited references to the scenes a character is in, then built `ip_multi` (one reference per character, each masked to its half of the picture with IP-Adapter attention masks) and a shorter two-character prompt. Features still swapped when characters touched, which led us to research newer models and switch to FLUX.2 multi-reference (see `docs/images/evolution.jpg`).
- *Prompts cut off:* SDXL's CLIP text encoder keeps only 77 tokens, so long style phrases pushed the characters out of the prompt. We shortened the styles and capped character descriptions.
- *The name drawn as text:* FLUX wrote "Pip" on the reference picture because the name was in its prompt. The reference prompt now leaves the name out.

**Following the story.**
- *The hat that would not come off (three iterations):* (1) a sentence "Pip is not wearing his hat" had no effect, because the reference picture showed the hat; (2) a `without` field plus an automatically edited "no hat" reference, checked with CLIP, worked for that story but not for other kinds of change; (3) we replaced both with named looks (`schema.py`), each with its own reference, chosen between an edited and a freshly drawn candidate by a CLIP score that rewards the new description and penalizes the removed item.
- *Qwen described clothes instead of naming a look* (for the pajamas). Instead of only rewording the prompt, we made the code accept it: a description that repeats the default is treated as the default, and any other description becomes a new look (`scene_look`, `_restates`).
- *Two lanterns, and objects in the wrong hands:* the planner now lists each page's objects and who holds them, and the image prompt states "exactly one ... and X is holding it". TODO: result after re-running.
- *Scenery as characters:* Qwen sometimes listed "the old oak tree" as a character, which then got its own reference. A filter now keeps only characters described with a face or as alive.

**Our own mistakes in generated code** that tests caught: notebook edits that landed in the wrong cell, an edit that replaced two identical placeholders instead of one, and a shell line continuation that broke a Python syntax check. Every change was checked by compiling the code and running the whole pipeline with stand-in models before running it on the GPU.

TODO (each of you): add what you did yourselves, for example which runs you made, which failures you spotted, which fixes you chose or rejected, and anything you rewrote by hand.

## Models

- **Stable Diffusion XL base 1.0**, Stability AI ([`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)), CreativeML Open RAIL++-M License
- **SDXL VAE fp16 fix**, madebyollin ([`madebyollin/sdxl-vae-fp16-fix`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)), MIT. Replaces SDXL's decoder to cut GPU memory.
- **FLUX.2 [klein] 4B**, Black Forest Labs ([`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)), Apache 2.0. Main image model: character references and multi-reference page illustrations.
- **IP-Adapter** (Ye et al., 2023, *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*), [`h94/IP-Adapter`](https://huggingface.co/h94/IP-Adapter), Apache 2.0
- **CLIP ViT-B/32**, OpenAI ([`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)): best-of-N candidate selection.
- **CLIP ViT-L/14**, OpenAI (Radford et al., 2021), [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14)
- **DINOv2-small**, Meta AI (Oquab et al., 2023), [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small), Apache 2.0
- **Qwen3-4B-Instruct-2507**, Qwen team (Alibaba) ([`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)), Apache 2.0. Open-weight LLM that plans the book (page text, characters, looks, objects) and reviews the plan.

CLIPScore metric: Hessel et al., 2021, *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*. Papers we build on or compare with are cited in `docs/design.md`.

## Fonts

- **Andika** (Regular and Bold), SIL International, SIL Open Font License 1.1 (`src/storyboard/fonts/OFL.txt`), via Google Fonts. A typeface designed for beginning readers.

## Libraries

PyTorch, Hugging Face `diffusers`, `transformers`, `accelerate`, `safetensors`; Pillow; Gradio; `anthropic` and `openai` Python SDKs (optional, not installed by default; only if an API LLM is used instead of local Qwen).

## Data

- **Test stories written by Claude for this project:** "Pip and the Red Hat" (`data/stories/pip_and_duck.txt`), "The Lantern Light" (`data/stories/the_lantern_light.txt`) and "The Lighthouse Keeper's Lantern" (`data/stories/lighthouse_keeper.txt`).
- **Example books and figures** in `docs/examples/` and `docs/images/` were generated by this project's code from those stories.
