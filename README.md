# StoryBoard: Turn a Children's Story into a Picture Book

StoryBoard takes any children's story and turns it into an illustrated picture book (PDF), with the characters looking the same on every page. The author chooses the art style, whether to keep the story's own words or simplify them, the page layout and the text size.

![Pages from "Pip and the Red Hat"](docs/images/pip_book_pages.jpg)

## What it Does

AI image generators redraw a character from scratch every time, so "a hedgehog in a red knitted hat" looks like a different animal on every page, and a hat that blows away in the story stays on his head in the pictures. StoryBoard solves this in three steps. First, a local language model (Qwen3-4B) reads the story and plans the book: the words for each page, a visual description of every main character, how a character's look changes along the story (Pip *without* his hat after the wind takes it, the children in pajamas at the end), and which objects are on each page and who holds them; a second pass re-reads the story to fix planning mistakes. Second, FLUX.2 [klein] 4B draws a reference picture of each character (and of each changed look), then paints every page with those references as visual guides, draws three versions of each page and keeps the one that best matches the story text and the characters (scored with CLIP). Third, the pages are typeset like a real picture book, using a mix of full-page, picture-above-text and soft-edged layouts and Andika (a font designed for beginning readers), and exported as a PDF. The words are added in code instead of being drawn by the image model, which would misspell them. Everything is open-weight and runs on a single Colab L4 GPU, either from a notebook, a web app or one command that turns a folder of stories into books. The reasons behind each choice, and how StoryBoard relates to published work on story visualization, are in [docs/design.md](docs/design.md).

Example books: [Pip and the Red Hat](docs/examples/Pip%20and%20the%20Red%20Hat.pdf) · [The Lantern Light](docs/examples/The%20Lantern%20Light.pdf)

![Pages from "The Lantern Light"](docs/images/lantern_book_pages.jpg)

## Quick Start

**Google Colab (recommended):** open [`notebooks/picture_book.ipynb`](notebooks/picture_book.ipynb) in Colab, choose an **L4 GPU** (Runtime → Change runtime type), then just run the cells in order — the first cell clones this repo, no upload needed. Paste a story, set the author's choices and run the rest. The last cell downloads the PDF.

**Web app, also on Colab (easiest way to try it without writing any code):** open the same notebook, run the setup cell, then run the last cell under "6. Web app" (`!PYTHONPATH=src python -m storyboard.app --share`). It prints a public `https://xxxx.gradio.live` link — open that in any browser for a form where you paste or upload a story, pick a style, and download the finished book. Stop the cell when done to free the GPU.

**Several books at once** (any machine with an L4/A100-class GPU; setup in [SETUP.md](SETUP.md)):

```bash
pip install -r requirements.txt && pip install -U diffusers
PYTHONPATH=src python -m storyboard.make_books data/stories/*.txt --style "Watercolor & ink" --score
# PDFs in outputs/books/<story>/book/
```

Art styles: Watercolor & ink, Gouache, Colored pencil, Cut-paper collage, Vintage pencil, or any description you type. Words: the story's own (`original`) or retold for ages 3–6 (`simple`). Layouts: `mix`, `full`, `below`, `vignette`. Text size: `small`, `medium`, `large`.

## Video Links

- **Demo (3–5 min):** [videos/demo.mp4](videos/demo.mp4) <!-- TODO: add video -->
- **Technical walkthrough (5–10 min):** [videos/technical_walkthrough.mp4](videos/technical_walkthrough.mp4) <!-- TODO: add video -->

## Evaluation

We tested StoryBoard on stories that stress different things: two animals and a lost-and-found item (*Pip and the Red Hat*), and two children plus a cat with objects passed between them and a change into pajamas (*The Lantern Light*).

**How we got here.** The same story moment drawn by each approach we built. Plain SDXL with an image reference merged the characters; giving it only the main character's reference leaked his look onto others; per-character references with attention masks still swapped features. Switching to FLUX.2 multi-reference with per-character (and per-look) references fixed this.

![Four approaches, same moment](docs/images/evolution.jpg)

**What works (observed in our runs):**
- **Consistent characters across pages:** Pip and Duck, and Mina, Leo and Biscuit, keep their faces, colors and clothes on every page, including in scenes where characters touch.
- **Changes that follow the story:** Pip is drawn without his hat on the three pages after the wind takes it and with it again once he gets it back. This uses an automatically edited "without hat" reference that is checked with CLIP.
- **Best-of-3 catches bad drafts:** on one *Pip* page, two of the three drafts showed two Pips; the selector kept the draft with one.
- **Readable, correctly spelled text** in every page, because it is typeset rather than generated.

**Automatic checks** (`make_books --score`): *text match* is the CLIP score between each picture and its page text; *character match* is the DINOv2 similarity between each picture and the reference pictures of the characters on that page.

<!-- TODO: paste outputs/books/books_summary.md here after running make_books with --score -->
| Book | Pages | Characters | Text match (CLIP) ↑ | Character match (DINOv2) ↑ | Seconds per page | Minutes per book |
|---|---|---|---|---|---|---|
| Pip and the Red Hat | 6 | 2 | TODO | TODO | TODO | TODO |
| The Lantern Light | 6 | 3 | TODO | TODO | TODO | TODO |
| The Lighthouse Keeper's Lantern | 6 | TODO | TODO | TODO | TODO | TODO |

Time is measured on a Colab L4 and covers drawing the references and three drafts per page; planning the book with Qwen is not included.

**Comparison of approaches.** We ran all six image methods on the same three stories, plans and seeds (`notebooks/method_comparison.ipynb`, or `python -m storyboard.compare_methods`). The three SDXL+IP-Adapter variants are what we built first; `baseline` (plain SDXL, text only) is the reference point. To avoid grading the selector with its own model, best-of-3 picks drafts with CLIP ViT-B/32 while evaluation uses CLIP ViT-L/14 and DINOv2. *DINOv2 / CLIP consistency* is the mean pairwise similarity of pages that share a character. Full tables and side-by-side grids: [docs/results/](docs/results/).

<!-- TODO: paste docs/results/results_summary.md here after running method_comparison.ipynb -->
| Method | What it adds | CLIP text-image ↑ | DINOv2 consistency ↑ | CLIP consistency ↑ | Seconds per page |
|---|---|---|---|---|---|
| `baseline` | SDXL, text prompt only | TODO | TODO | TODO | TODO |
| `charsheet` | + the same written character sheet in every prompt | TODO | TODO | TODO | TODO |
| `ip_adapter` | + main character's reference image (IP-Adapter) | TODO | TODO | TODO | TODO |
| `ip_multi` | + one reference per character, masked to its half of the picture | TODO | TODO | TODO | TODO |
| `flux_multiref` | FLUX.2 klein with every character's (and look's) reference | TODO | TODO | TODO | TODO |
| `flux_best` (product) | + best of 3 drafts, picked by CLIP | TODO | TODO | TODO | TODO |

<!-- TODO: one or two sentences on what the numbers show, e.g. which step gave the biggest consistency gain and what best-of-3 costs in time. Also fill docs/results/human_ratings_template.csv (each of you rates every page 1-5) and report the mean here. -->

**Error analysis.** We read every page of every run and grouped the failures. The four kinds we saw most, all from real runs:

![Four failure types](docs/images/failures.jpg)

| Failure | Example | Why it happens | What we changed | Status |
|---|---|---|---|---|
| A. Duplicate object | Mina holds two lanterns although the story has one | The prompt said "Mina holds the lantern" and the lantern also appeared in the scene description; the model has no notion of count, so two mentions became two objects | The planner lists each page's objects and their holder; the prompt says "there is exactly one lantern, and Mina is holding it" | TODO after re-run |
| B. Swapped holders, extra character | Text: Leo carries the lantern, Mina the hatbox; picture: the reverse, and the cat shown as two kittens in a box | Attribute binding: with two people and two objects in one prompt, the model often attaches each object to the wrong person (a known weakness of text-to-image models). Biscuit, without his reference in that scene, was redrawn from the word "cat" | Same object list with explicit holders; every character on the page gets a reference | TODO after re-run |
| C. Duplicate character | A second, smaller Pip flies off with the hat | "The wind blew Pip's hat away" puts Pip's name next to the flying object, so the model draws Pip twice | "Each character appears exactly once" in every prompt, and best-of-3: here the selector rejected two drafts with two Pips | Fixed in the final book |
| D. Missed look change | The hat hangs in the tree but Pip still wears it | The reference picture shows Pip in his hat, and the reference outweighs a text note saying the hat is gone | Named looks: the planner marks which look each page needs, and a separate "without hat" reference is drawn and checked with CLIP | Fixed in the final book |

The pattern: failures C and D were about *what the reference shows*, and fixing the references fixed them. A and B are about *counting and binding objects* that have no reference, which prompting only partly solves; drawing references for important objects too, or checking each page with a vision-language model as in Audit & Repair (see [docs/design.md](docs/design.md)), are the next steps.

**Limitations:**
- **Objects are the weakest point.** In our first *Lantern Light* run, Mina held two lanterns on two pages, and Leo and Mina swapped the lantern and the hatbox on one page. We added per-page object lists ("exactly one lantern, Leo is holding it"); <!-- TODO: update after re-running --> results after this fix: TODO.
- **Look changes depend on the planner.** Qwen3-4B sometimes describes clothes instead of naming a look (it did for the pajamas); the code now turns such descriptions into new looks, but a missed change still means a wrong outfit.
- At most 3 characters per page get a reference picture (FLUX.2 klein takes up to 4 images), and up to 5 main characters per book.
- Long stories are condensed into the chosen number of pages.
- The automatic checks measure similarity, not correctness: they can't tell whether the right character holds the lantern, so we also read every book ourselves.

## Individual Contributions

<!-- TODO: edit to match what each of you actually did -->
- **NAME (Partner A):** story planning with Qwen (`story_parser.py`, `schema.py`), page layout and PDF books (`book.py`), web app (`app.py`), demo video.
- **NAME (Partner B):** image generation and character consistency (`generate.py`, `flux_generate.py`, `rerank.py`), testing and evaluation (`evaluate.py`, `make_books.py`), technical walkthrough video.
- **Both:** testing stories, reviewing every book, documentation.
