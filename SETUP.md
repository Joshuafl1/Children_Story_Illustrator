# Setup

StoryBoard needs an NVIDIA GPU with **bfloat16 support and ~24 GB of memory** (Colab **L4** or **A100**). The models run one after another, so a single L4 is enough. A T4 is not recommended: it lacks native bfloat16, so FLUX.2 is very slow there. The first run downloads the models from Hugging Face (Qwen3-4B, FLUX.2 [klein] 4B, CLIP and DINOv2: several GB, a few minutes on Colab).

No API keys are needed: every model is open-weight and runs locally. (`story_parser.py` can optionally plan with an API model instead: `pip install anthropic` or `openai` and set `LLM_PROVIDER` plus `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The product does not use this.)

## Option A: Google Colab (recommended for graders)

1. Open `notebooks/picture_book.ipynb` in Colab (File → Upload notebook, or open it directly from GitHub: File → Open notebook → GitHub → paste the repo URL).
2. Runtime → Change runtime type → **L4 GPU** (or A100). If no L4 is free, wait a minute and reconnect.
3. Run the cells in order:
   - **Setup** clones the repo and installs packages; its last line should print a number ≥ 1.
   - **1. The story**: paste any children's story (a sample is filled in).
   - **2. The author's choices**: style, words, layout, text size, number of pages.
   - **3. Plan and draw**: prints the page plan, then draws the pages (best of 3 per page).
   - **4. Make the book**: shows the pages; the next cell downloads the PDF.

To change only the layout or text size, re-run section 4; the pictures are reused.

**Prefer a form over code?** Run the setup cell, then run the cell under **"6. Web app"** instead of sections 1–4. It launches a public Gradio link (`https://xxxx.gradio.live`) with a form: paste or upload a story, pick a style, click a button, download the PDF.

## Option B: Command line (any Linux machine with a suitable GPU)

```bash
git clone https://github.com/Joshuafl1/Children_Story_Illustrator.git
cd Children_Story_Illustrator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -U diffusers        # FLUX.2 klein needs a recent diffusers (Flux2KleinPipeline)
```

Run from the repository root with `PYTHONPATH=src`:

| Task | Command |
|---|---|
| Books from story files | `PYTHONPATH=src python -m storyboard.make_books data/stories/*.txt` |
| ...with a style and options | `... --style "Gouache" --text-mode simple --layout below --text-size large --pages 8` |
| ...plus automatic checks | `... --score` (writes `outputs/books/books_summary.md`) |
| Web app | `PYTHONPATH=src python -m storyboard.app --share` |
| Re-typeset an existing book | `PYTHONPATH=src python -m storyboard.book --plan data/plans/<story>.json --images outputs/books/<story>/flux_best --layout vignette` |

Options:
- `--style`: `Watercolor & ink` (default), `Gouache`, `Colored pencil`, `Cut-paper collage`, `Vintage pencil`, or any description in quotes.
- `--text-mode`: `original` (the story's own words) or `simple` (retold for ages 3–6).
- `--layout`: `mix` (default), `full`, `below`, `vignette`.
- `--replan`: plans are cached in `data/plans/`; use this after changing `--text-mode` or editing a story.

Story files are plain text; the first line can be the title. Sample stories are in `data/stories/`.

## Outputs

```
data/plans/<story>.json                          page plan from Qwen (cached)
outputs/books/<story>/reference_flux_*.png       character reference pictures (and changed looks)
outputs/books/<story>/flux_best/scene_XX.png     chosen picture for each page
outputs/books/<story>/flux_best/candidates/      all drafts (the kept one is marked _best)
outputs/books/<story>/flux_best/metadata.json    prompts, seeds, references and scores used
outputs/books/<story>/book/<Title>.pdf           the picture book
outputs/books/books_summary.md                   automatic checks (with --score)
```

## Earlier approaches (optional)

The SDXL-based methods we tried before FLUX.2 (`baseline`, `charsheet`, `ip_adapter`, `ip_multi`) are still in `src/storyboard/generate.py` and are compared against FLUX.2 with one command, `PYTHONPATH=src python -m storyboard.compare_methods data/stories/*.txt`, or by running `notebooks/method_comparison.ipynb` (about an hour on an L4 for three stories; the FLUX methods need the L4). Results go to `outputs/comparison/` and the notebook copies the tables and grids into `docs/results/`.

## Troubleshooting

- **`Flux2KleinPipeline` import error:** `pip install -U diffusers`, then restart the runtime.
- **Old results after pushing new code:** Runtime → Restart session (Python keeps old code in memory), then re-run the setup cell so `git pull` fetches the latest commit.
- **CUDA out of memory:** make sure no other notebook is using the GPU; the code loads one model at a time.
- **A page shows a wrong outfit or object:** check the printed plan (looks / objects); edit the story wording or re-run with `--replan`.
