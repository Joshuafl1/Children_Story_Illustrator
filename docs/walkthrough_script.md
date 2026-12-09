# Technical walkthrough script (5–10 minutes, for a fellow ML engineer)

Read the lines in `>` blockquotes **word for word**. Everything else is a stage direction — what file or window to have open on screen while you say it. Have each file already open in tabs beforehand so you're just switching, not searching.

---

### 1. Problem and constraints — 0:00–0:40
**Open:** talking head, or a plain title slide.

> "This is StoryBoard. The task is story visualization: turning text into a sequence of images that stay consistent — the same characters, the same identities — while still following the narrative, including real state changes, like a lost hat or a change into pajamas. We set ourselves real constraints: open-weight models only, everything running on a single Colab L4 with 24 gigabytes of memory, no training, and a final output that's an actual print-style PDF, not just a folder of images."

### 2. Pipeline overview — 0:40–1:40
**Open:** `docs/design.md`, scrolled to the pipeline description/diagram.

> "Here's the pipeline, from design.md. A story goes in. Qwen3-4B plans the book, then a second pass reviews that plan. That plan is saved as JSON, and it's the single most important design decision in this project: it's the contract between every stage. FLUX.2 draws one reference image per character, then draws every page using those references as multi-reference conditioning. The best of three drafts per page is kept, and the pages get typeset into a PDF. Because all of this needs to fit on one GPU, the models run one at a time and get unloaded in between — Qwen, then FLUX.2, then CLIP and DINOv2 for scoring. That's orchestrated in make_books.py."

### 3. Planning with an LLM — 1:40–2:40
**Open:** `src/storyboard/schema.py` (show the `Look`, `Character`, `Scene` dataclasses), then `src/storyboard/story_parser.py` scrolled to `SYSTEM_PROMPT`.

> "Here's schema.py — the plan format itself. Each character has a default description and a dictionary of named looks — alternate appearances, like Pip 'without hat.' Each scene records which characters are visible, which look each one is in, which objects are in the scene and who's holding them, and the image prompt. All of that gets produced by Qwen3-4B-Instruct from the system prompt in story_parser.py, using in-context examples rather than fine-tuning. Because a 4-billion-parameter model makes mistakes, there's a second LLM pass — the review prompt — that re-reads the story and fixes the plan: a missed look, a look that didn't carry forward to later pages. And there are code-level safety nets too: JSON extraction with one retry if the model's output is malformed, a scenery filter that strips out things like 'the oak tree' unless it's actually described as alive, and logic that turns clothing descriptions written in the wrong field into proper new looks."

### 4. How the image models work — 2:40–4:30
**Open:** a simple denoising-loop diagram or slide, then split-screen (or switch between) `src/storyboard/generate.py` and `src/storyboard/flux_generate.py`.

> "Both image models are latent diffusion models: generation happens in a VAE's compressed latent space, starting from noise, with a network repeatedly predicting how to move that noise toward a clean image. Our first methods use Stable Diffusion XL — a U-Net that predicts the noise, with text entering through cross-attention to a CLIP text encoder, which is exactly where its 77-token limit comes from. It runs 25 steps with classifier-free guidance, meaning every step actually runs the model twice. FLUX.2 klein, the model that's actually in the product, is a rectified-flow transformer: it learns a nearly straight path from noise to image, so this 4-billion-parameter version needs only 4 distilled steps — which is what makes drawing three candidates per page actually affordable.

> There are two different ways we get a reference image to influence generation. With SDXL, that's IP-Adapter: a CLIP embedding of the reference becomes a few extra tokens, added through a second, decoupled cross-attention alongside the text. That's one global signal over the whole image — which is exactly why two characters' features kept bleeding into each other; that's what generate.py's ip_multi method was built to fix, by masking each reference to its own half of the picture. FLUX.2 multi-reference, in flux_generate.py, works completely differently: each reference image is VAE-encoded into latent tokens and appended directly into the same token sequence as the image being generated and the prompt. Self-attention can then pull details from the correct reference to the correct place — in-context conditioning, no adapter module needed at all. That's the single biggest reason FLUX.2 stopped mixing up characters."

### 5. What was hard: identity consistency — 4:30–5:45
**Open:** `docs/images/evolution.jpg`, one panel at a time, then `README.md` scrolled to the method-comparison table.

> "This figure is the real story of the project — the same moment, drawn by each method we tried, in order. Plain SDXL with one IP-Adapter reference: the reference dominates the whole layout, so you get a portrait every time, and it leaks onto other characters — here's our hedgehog turning into a duck. Restricting that reference to only the scenes the main character is actually in helps a little. Per-character references with attention masks, splitting the image left and right, gets identities closer — but the text prompt itself still isn't masked, so attributes keep swapping between characters. FLUX.2 multi-reference is the point where identity mixing mostly just disappears, for the in-context reason I just described. These aren't guesses — we diagnosed each failure from real output images and changed the method in response, and that progression is really the core engineering contribution here. The numbers back it up: here's the comparison table, generated by compare_methods.py and evaluate.py, run on the same stories, plans and seeds for every method."

### 6. Following the story: looks, objects, selection — 5:45–7:15
**Open:** `src/storyboard/flux_generate.py` scrolled to `score_look()` and `flux_scene_prompt()`, then `src/storyboard/rerank.py`.

> "Two more pieces make the product actually follow the story. First, looks: whenever a character needs a non-default look, we generate two candidates — one edited from the default reference, like 'remove the red knitted hat,' and one drawn fresh from the look's description — and CLIP picks between them with this score: two times similarity to the look's description, minus two times similarity to the removed item, plus a half-weight similarity back to the original reference, so transformations can still win when they need to. The removed item gets scored as a positive phrase with a negative weight, because CLIP is bad at understanding 'without X' directly. Second, the scene prompt itself gets very explicit: it says things like 'reference image one shows Pip, who is not wearing the red knitted hat here,' 'each character appears exactly once,' and 'there is exactly one brass lantern, and Leo is holding it' — trying to head off duplication and object mix-ups before they happen. Third, best-of-three: three different seeds draw three candidate pages, and rerank.py scores each one as two times its CLIP similarity to the story text plus zero-point-seven-five times its average CLIP similarity to the characters' references — and keeps the best. We have a real example where two of three drafts drew Pip twice, and the selector correctly kept the one with a single Pip."

### 7. Typesetting — 7:15–7:45
**Open:** `src/storyboard/book.py`, showing `LAYOUT_FUNCS` and the `page_full` / `page_below` / `page_vignette` functions.

> "None of the text in these books was drawn by the image model — it misspells words constantly — so it's typeset in code instead, using Andika, a font designed specifically for beginning readers. The three layouts here follow real picture-book conventions: full-bleed art with the text dropped into whichever part of the image has the least visual detail, picture-above-text, and a soft vignette with blurred edges. The product cycles through all three for page-to-page rhythm."

### 8. Evaluation, errors and limitations — 7:45–8:45
**Open:** `docs/images/failures.jpg`, then `README.md`'s Limitations section.

> "On evaluation: every page gets a CLIP ViT-L/14 text-image score and a DINOv2 similarity to its characters' references — and selection during generation uses a different, smaller CLIP model, ViT-B/32, specifically so the selector isn't just grading itself. For error analysis, we read every page of every run and grouped the failures into four types. The two tied to references — a duplicate character, a missed look change — got fixed once we fixed the references themselves. The two tied to objects — a duplicated lantern, swapped holders between two characters — are still the weakest point, because nothing in this pipeline gives the model an actual reference image or a hard count for an object the way it does for characters. The natural next step, discussed in the related-work section of design.md, is a vision-language model that audits each generated page and flags exactly this kind of mistake."

### 9. Where to look in the repo — 8:45–9:00
**Open:** the `src/storyboard/` file tree in your editor's sidebar.

> "If you want to dig into the code yourself: story_parser.py is planning, flux_generate.py and rerank.py are generation and selection, book.py is layout, make_books.py wires the whole thing end to end, generate.py has the earlier SDXL methods we started with, and compare_methods.py plus evaluate.py produced every number in this video. The full reasoning behind each design choice, and how this connects to published story-visualization work, is in docs/design.md."

---

## Recording tips
- Open every file/tab you'll need *before* you hit record, in the order the script uses them — don't search for files on camera.
- The verbatim text above runs ~1,250 words; at a natural ~140–150 words/minute that's about 8.5–9 minutes, so you have a little room but not much — don't pad it.
- Export as MP4, save as `videos/technical_walkthrough.mp4`, and link it in the README.
