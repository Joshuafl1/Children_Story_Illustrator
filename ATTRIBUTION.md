# Attribution

## AI-generated code

This project was developed with substantial help from generative AI, as the course policy allows. We reviewed, ran and tested all code and are responsible for it.

| File | AI tool | What was generated | Our changes |
|---|---|---|---|
| `src/storyboard/schema.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Joshua: added the `without`-format fallback for older plans and the `_restates` heuristic that turns a clothing description into a new look; tested look resolution against all four stories. |
| `src/storyboard/story_parser.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file, including the LLM system prompt | Joshua: iterated the system/review prompts against real story outputs; added the scenery filter after Qwen listed "the old oak tree" as a character, and the JSON-extraction retry after malformed replies. |
| `src/storyboard/flux_generate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: tuned reference/look seeds and the `score_look` weighting, and reworded the scene prompt's object/count phrasing ("exactly one ... and X is holding it") after seeing duplicated-object failures. |
| `src/storyboard/rerank.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: chose the CLIP model split (ViT-B/32 for selection vs. ViT-L/14 for evaluation, so the selector isn't graded by itself) and the `W_TEXT`/`W_IDENTITY` weights after comparing selector outputs. |
| `src/storyboard/make_books.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: wired the scoring pass (CLIP text match, DINOv2 character match) and the `books_summary.md` table; ran it across all four stories. |
| `src/storyboard/book.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Joshua: picked the layout cycle, text sizes and font, and adjusted the full-bleed text-panel placement after reviewing output pages. |
| `notebooks/picture_book.ipynb` | Claude (Anthropic, Claude Opus 5.5) | Whole notebook | Both: ran it end to end on all four stories; switched setup from zip upload to a `git clone` cell and added a "Web app" section for Colab. |
| `src/storyboard/generate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: tuned the IP-Adapter scale, built the `ip_multi` two-character masking and short prompt after characters' features leaked into each other. |
| `src/storyboard/evaluate.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: ran the full method comparison, fixed the comparison-grid layout, and interpreted the results for the README's comparison table. |
| `src/storyboard/compare_methods.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: found and fixed a bug where cached plans kept a stale `style` instead of the `--style` flag (matching `make_books.py`'s behavior), and a second where `--style` skipped preset-name resolution; ran the final comparison on a Duke CS cluster RTX A5000. |
| `src/storyboard/app.py` | Claude (Anthropic, Claude Opus 5.5) | Whole file | Mohammed: ran the Gradio app locally and on Colab, confirmed the form and model-swap logic end to end. |
| `notebooks/method_comparison.ipynb` | Claude (Anthropic, Claude Opus 5.5) | Whole notebook | Mohammed: ran it on the Duke CS cluster A5000 GPU for the final comparison numbers in the README. |
| `README.md`, `SETUP.md`, `models/README.md`, `docs/*.md`, `docs/images/failures.jpg` (layout only; the pictures are from our runs) | Claude (Anthropic, Claude Opus 5.5) | Drafts, including the video scripts in `docs/` | Both: filled in the comparison table and analysis from the real run, individual contributions, and fixed stale repo-structure references left over from reorganizing the project. |

Each source file also notes AI generation in its module docstring.

The project idea and design were developed together with Claude over several iterations driven by our test runs: starting with SDXL + IP-Adapter, adding per-character masked references after characters swapped features, switching to FLUX.2 multi-reference after research into newer models, then adding look tracking, object lists, best-of-3 selection and the picture-book layout. Claude also did web research on story-visualization methods, children's book styles, layouts and fonts. We chose children's picture books as the focus because consistent-character illustration is a concrete, checkable failure mode of off-the-shelf text-to-image models; we chose a local open-weight LLM (Qwen3-4B) over an API model to keep the whole pipeline open-weight and runnable without API keys; and after each round of test runs, we chose to pursue fixes that were systematic (planner-level look/object tracking) over one-off prompt tweaks, since those generalized across stories instead of fixing a single failure.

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
- *Two lanterns, and objects in the wrong hands:* the planner now lists each page's objects and who holds them, and the image prompt states "exactly one ... and X is holding it". Result after re-running: the duplicate lantern dropped from 2 of 6 pages to 1 of 6 (the hall-closet discovery scene) — improved, not eliminated; the swapped-holders case wasn't re-exercised since that moment wasn't one of the illustrated pages in the new run.
- *Scenery as characters:* Qwen sometimes listed "the old oak tree" as a character, which then got its own reference. A filter now keeps only characters described with a face or as alive.

**Our own mistakes in generated code** that tests caught: notebook edits that landed in the wrong cell, an edit that replaced two identical placeholders instead of one, and a shell line continuation that broke a Python syntax check. Every change was checked by compiling the code and running the whole pipeline with stand-in models before running it on the GPU.

Mohammed ran the final method comparison on a Duke CS cluster RTX A5000 (across all four stories) after finding and fixing the two `compare_methods.py` bugs described above, and filled in the README's comparison table and analysis from those real results. TODO (each of you): add anything else you did yourselves beyond this — which failures you personally spotted, which fixes you chose or rejected, and anything you rewrote by hand.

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
