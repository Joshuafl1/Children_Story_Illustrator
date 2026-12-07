# Models

No weights are stored in this repository: everything is open-weight and downloaded from Hugging Face the first time the code runs. Where each model is loaded:

## Used by the picture-book product

| Role | Model | Loaded in |
|---|---|---|
| Plans the book (page text, characters, looks, objects) and reviews the plan | `Qwen/Qwen3-4B-Instruct-2507` (bf16 on L4/A100) | `src/storyboard/story_parser.py` |
| Draws character references and pages (multi-reference) | `black-forest-labs/FLUX.2-klein-4B` (bf16, 4 steps, guidance 1.0, 1024×1024) | `src/storyboard/flux_generate.py` |
| Picks the best of 3 drafts per page; checks edited looks | `openai/clip-vit-base-patch32` | `src/storyboard/rerank.py` |
| Automatic checks: text match / character match | `openai/clip-vit-large-patch14`, `facebook/dinov2-small` | `src/storyboard/evaluate.py`, `make_books.py` |

Default settings: seed 42 (page *n* uses seed 42 + *n*; drafts add 100, 200), 3 drafts per page, up to 5 characters with references and 3 references per page.

## Earlier approaches (kept for comparison)

| Role | Model | Loaded in |
|---|---|---|
| Text-to-image | `stabilityai/stable-diffusion-xl-base-1.0` (fp16) | `src/storyboard/generate.py` |
| Lower-memory decoder | `madebyollin/sdxl-vae-fp16-fix` | `src/storyboard/generate.py` |
| Image references | `h94/IP-Adapter`, `sdxl_models/ip-adapter_sdxl.bin` | `src/storyboard/generate.py` |
