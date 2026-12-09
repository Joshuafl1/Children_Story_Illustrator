# StoryBoard: self-assessment draft

Copy these into the course's Self-Assessment Template (docx). Match each claim to the **exact item name in the rubric** (the names below are short forms), and check every evidence location after the final runs. Lines marked TODO depend on results you still have to produce.

Repository: TODO (GitHub link) · Team: TODO (names)

## Machine learning claims (15, total 76 points before the cap)

| # | Rubric item (short form) | Pts | What we did | Evidence |
|---|---|---|---|---|
| 1 | Vision-language / multimodal system with a custom pipeline | 10 | Text story → structured plan → images conditioned on both text and reference images (FLUX.2 multi-reference), selected and evaluated with CLIP, a vision-language model | `src/storyboard/flux_generate.py` (`FluxStoryIllustrator`, `flux_scene_prompt`), `rerank.py` (`CandidateSelector`); README "What it Does" |
| 2 | Deployed web application | 10 | Gradio app: paste or upload a story, choose style, words, layout, text size and pages, download the PDF; loads one model at a time to fit one GPU | `src/storyboard/app.py` (`build`, `run`); README "Quick Start"; demo video TODO timestamp |
| 3 | Multi-stage ML pipeline | 7 | LLM planning → review pass → reference generation → look references → best-of-3 page generation → CLIP selection → typesetting → PDF, with models loaded and unloaded in sequence | `src/storyboard/make_books.py`; diagram in `docs/design.md`; walkthrough section 2 |
| 4 | Quantitative comparison of multiple approaches | 7 | Six methods (4 SDXL variants, 2 FLUX.2 variants) run on the same 3 stories, plans and seeds, scored with the same metrics | `src/storyboard/compare_methods.py`, `notebooks/method_comparison.ipynb`, README "Comparison of approaches", `docs/results/` (TODO after run) |
| 5 | Error analysis | 7 | Four failure types from real runs, with examples, cause, fix and status; pattern: reference-driven failures fixed, object counting/binding remains | README "Error analysis", `docs/images/failures.jpg` |
| 6 | Documented iterations / ablation of design choices | 5 | Four approaches drawn on the same story moment; three iterations of the hat fix; each change motivated by an observed failure | `docs/images/evolution.jpg`, `ATTRIBUTION.md` "What AI generated, what we changed, and what had to be debugged", `docs/design.md` |
| 7 | Conditioning a diffusion model (adapters / attention) | 5 | IP-Adapter decoupled cross-attention with per-character attention masks (`IPAdapterMaskProcessor`, `ip_adapter_masks`); FLUX.2 in-context multi-reference conditioning | `src/storyboard/generate.py` (`StoryIllustrator`, `ip_multi` branch), `flux_generate.py`; walkthrough section 4 |
| 8 | Using a pretrained diffusion / generative model | 5 | SDXL and FLUX.2 [klein] 4B (distilled rectified-flow transformer, 4 steps) through `diffusers`, plus image editing of references | `generate.py`, `flux_generate.py`; `models/README.md` |
| 9 | Vision transformer (DINOv2) features | 5 | DINOv2 ViT embeddings to measure character consistency against the references and between pages | `src/storyboard/evaluate.py` (`Scorer`), `make_books.py --score` |
| 10 | In-context learning / prompt engineering with an LLM | 5 | Qwen3-4B produces a structured plan from a JSON schema and worked examples in the prompt (no fine-tuning), then a second review prompt corrects it; code repairs common mistakes | `src/storyboard/story_parser.py` (`SYSTEM_PROMPT`, `REVIEW_PROMPT`, `parse_story`, `review_plan`, `drop_scenery_characters`), `schema.py` (`scene_look`) |
| 11 | Qualitative and quantitative evaluation | 5 | Example books and figures read page by page, plus CLIP and DINOv2 scores per book and per method; TODO: human 1–5 ratings | README "Evaluation", `docs/examples/`, `docs/results/human_ratings_template.csv` |
| 12 | Baseline comparison | 3 | Plain SDXL with text only (`baseline`) in the comparison table | `generate.py` (`baseline_prompt`), README comparison table |
| 13 | At least three evaluation metrics | 3 | CLIP ViT-L/14 text–image score, DINOv2 consistency, CLIP image–image consistency (plus time per page) | `evaluate.py`, README tables |
| 14 | Inference time / efficiency measured | 3 | Seconds per page and minutes per book on an L4, per method and per book | `flux_generate.py` and `generate.py` metadata (`seconds_per_page`), `make_books.py` summary, README tables (TODO numbers) |
| 15 | Justified design decision | 3 | Six decisions with the alternative we tried and the evidence (e.g. separate models for selection and evaluation so best-of-3 is not graded by its own scorer) | `docs/design.md` "Design decisions" |

Backup claims if any of the above is rejected: research paper connections (`docs/design.md` "Related work", 6 papers); best-of-N reranking with a learned scorer (`rerank.py`); structured output from an LLM with a schema (`schema.py`).

## Following directions

- [ ] Public GitHub repo; link submitted on Gradescope.
- [ ] Private Ed post about the late submission (needed for the Dec 8 deadline).
- [ ] Top level has `README.md`, `SETUP.md`, `ATTRIBUTION.md`, `requirements.txt`; folders `src/`, `data/`, `models/`, `notebooks/`, `videos/`, `docs/`.
- [ ] README sections in order: title + short description, What it Does, Quick Start, Video Links, Evaluation, Individual Contributions.
- [ ] Both videos in `videos/` and linked from the README (demo 3–5 min, no code; walkthrough 5–10 min).
- [ ] AI attribution in `ATTRIBUTION.md` and in each file's docstring.
- [ ] All TODOs in README and ATTRIBUTION filled (`grep -rn TODO README.md ATTRIBUTION.md`).

## Project cohesion

StoryBoard solves one clear problem: turning any children's story into a picture book whose characters stay the same from page to page and change only when the story says so. Every component serves that goal: the planner decides who is on each page and how they look, the references and multi-reference generation keep identities, best-of-3 removes bad drafts, typesetting makes it readable for children, and the evaluation measures exactly those properties (text match, character match, time).

## Reflection draft (edit into your own words)

**What we built and what we learned.** We set out to illustrate children's stories with consistent characters. The hardest part was not generating good single pictures but keeping several characters distinct and following the story's changes. We learned how image conditioning works in practice: IP-Adapter applies one reference to the whole picture, which mixed our characters, while FLUX.2 reads references as tokens in the same attention sequence, which kept them apart. We also learned that a reference picture outweighs text: no sentence could take Pip's hat off while the reference showed it, but a separate "no hat" reference did.

**How we worked.** We used AI (Claude) heavily, as allowed, to write first versions and research methods. The valuable part of our work was running each version, reading every page, spotting failures and deciding which fix to pursue. Several AI-generated versions failed on Colab (RAM crash, slow bfloat16 on a T4, stale code after re-uploading), and we had to debug them.

**What we would do next.** Object counting and holders are still the weakest point. We would draw references for important objects too and add a vision-language model that checks each page against the plan (as in Audit & Repair), redrawing only failing pages.

TODO (each partner): one or two sentences on what you personally found hardest or most interesting, and what you would do differently.
