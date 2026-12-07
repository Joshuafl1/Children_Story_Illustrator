"""Stories in, picture books out: the whole product in one command.

For every story file:
  1. Qwen plans the pages: page text, characters and their looks, objects, picture prompts
     (plus a second review pass). Plans are cached in data/plans/<story>.json.
  2. FLUX.2 klein draws every page with the characters' reference pictures, best of 3
     candidates per page (method "flux_best").
  3. The pages are typeset into a picture-book PDF (book.py).
  4. Optional (--score): automatic checks for the Evaluation section:
       - text match: CLIP score between each picture and its page text
       - character match: DINOv2 similarity between each picture and the reference pictures
         of the characters on that page (higher = characters look like themselves)
     written to <out>/books_summary.md and books_scores.csv.

The models are used one after another (Qwen -> FLUX -> scorer) so they fit on one L4 GPU.

Usage:
    PYTHONPATH=src python -m storyboard.make_books data/stories/*.txt
    PYTHONPATH=src python -m storyboard.make_books data/stories/pip_and_duck.txt \\
        --style "Gouache" --text-mode simple --layout below --score

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

from .book import LAYOUTS, TEXT_SIZES, make_book
from .schema import StoryPlan
from .story_parser import PAGE_TEXT_RULES, STYLE_PRESETS, parse_story, unload_local_llm

METHOD_DIR = "flux_best"


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def resolve_style(style: str) -> str:
    """A preset name ("Gouache") or a free-text style description."""
    for name, prompt in STYLE_PRESETS.items():
        if style.strip().lower() == name.lower():
            return prompt
    return style.strip()


def plan_stories(stories: list[Path], args, style: str) -> list[StoryPlan]:
    plans = []
    for story in stories:
        cache = args.plans_dir / f"{story.stem}.json"
        if cache.exists() and not args.replan:
            plan = StoryPlan.load(cache)
            plan.style = style  # the style only affects prompts, so a cached plan can switch style
            print(f"[plan] {story.stem}: using cached plan (pass --replan to re-plan)")
        else:
            plan = parse_story(story.read_text(), story.stem, args.pages, style, text_mode=args.text_mode)
            plan.save(cache)
            print(f"[plan] {story.stem}: '{plan.title}', {len(plan.characters)} characters, "
                  f"{len(plan.scenes)} pages")
        plans.append(plan)
    unload_local_llm()
    free_gpu()
    return plans


def score_books(results: list[dict], out_root: Path) -> None:
    """Automatic checks per book (see module docstring)."""
    import itertools

    import torch
    from PIL import Image

    from .evaluate import Scorer

    scorer = Scorer()

    def dino(images):
        with torch.no_grad():
            inp = scorer.dino_proc(images=images, return_tensors="pt").to(scorer.device)
            out = scorer.dino(**inp)
            emb = getattr(out, "pooler_output", None)
            emb = out.last_hidden_state[:, 0] if emb is None else emb
        return emb / emb.norm(dim=-1, keepdim=True)

    rows = []
    for r in results:
        meta = json.loads((r["images_dir"] / "metadata.json").read_text())
        scenes = meta["scenes"]
        imgs = [Image.open(r["images_dir"] / s["image"]).convert("RGB") for s in scenes]
        page_texts = [p.page_text or p.text for p in r["plan"].scenes]
        base = scorer.score(imgs, page_texts)  # CLIP text-image + overall consistency

        # character match: each picture vs the reference(s) used for the characters on that page
        ref_paths = dict(meta.get("reference_images") or {})
        look_paths = {k: v["reference"] for k, v in (meta.get("look_references") or {}).items()}
        sims = []
        for s, img in zip(scenes, imgs):
            refs = []
            for name in s.get("references_used", []):
                look = (s.get("looks") or {}).get(name)
                path = look_paths.get(f"{name} / {look}") if look else ref_paths.get(name)
                if path and Path(path).exists():
                    refs.append(Image.open(path).convert("RGB"))
            if refs:
                e = dino([img] + refs)
                sims.extend(float(e[0] @ e[k]) for k in range(1, len(refs) + 1))
        char_match = sum(sims) / len(sims) if sims else float("nan")
        rows.append({
            "story": r["plan"].story_id, "title": r["plan"].title, "pages": len(scenes),
            "characters": len(r["plan"].characters),
            "text_match_clip": round(base["clip_text_image"], 2),
            "character_match_dino": round(char_match, 3),
            "seconds_per_page": meta.get("seconds_per_page"),
            "minutes_per_book": round(meta.get("total_seconds", 0) / 60, 1),
            "pdf": str(r["pdf"]),
        })
        print(f"[score] {r['plan'].title}: text match {base['clip_text_image']:.2f}, "
              f"character match {char_match:.3f}")
    del scorer
    free_gpu()

    with open(out_root / "books_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Book | Pages | Characters | Text match (CLIP) ↑ | Character match (DINOv2) ↑ | "
             "Seconds per page | Minutes per book |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['title']} | {r['pages']} | {r['characters']} | {r['text_match_clip']} | "
              f"{r['character_match_dino']} | {r['seconds_per_page']} | {r['minutes_per_book']} |" for r in rows]
    (out_root / "books_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn children's stories into picture-book PDFs")
    ap.add_argument("stories", nargs="+", type=Path, help="story .txt files")
    ap.add_argument("--style", default="Watercolor & ink",
                    help=f"a preset ({', '.join(STYLE_PRESETS)}) or your own description")
    ap.add_argument("--text-mode", default="original", choices=list(PAGE_TEXT_RULES))
    ap.add_argument("--layout", default="mix", choices=LAYOUTS)
    ap.add_argument("--text-size", default="medium", choices=list(TEXT_SIZES))
    ap.add_argument("--pages", type=int, default=6, help="illustrated pages per book")
    ap.add_argument("--candidates", type=int, default=3, help="pictures drawn per page (best is kept)")
    ap.add_argument("--out", type=Path, default=Path("outputs/books"))
    ap.add_argument("--plans-dir", type=Path, default=Path("data/plans"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--replan", action="store_true", help="re-plan stories even if a plan is cached")
    ap.add_argument("--score", action="store_true", help="also compute the automatic checks")
    args = ap.parse_args()

    style = resolve_style(args.style)
    plans = plan_stories(args.stories, args, style)

    from .flux_generate import FluxStoryIllustrator

    flux = FluxStoryIllustrator()
    results = []
    for plan in plans:
        paths = flux.illustrate(plan, args.out, args.seed, candidates=args.candidates)
        images_dir = paths[0].parent
        book = make_book(plan, paths, args.out / plan.story_id / "book", args.layout, args.text_size)
        print(f"[book] {plan.title}: {book['pdf']}")
        results.append({"plan": plan, "images_dir": images_dir, "pdf": book["pdf"]})
    del flux
    free_gpu()

    if args.score:
        score_books(results, args.out)
    print("\nBooks:")
    for r in results:
        print(" -", r["pdf"])


if __name__ == "__main__":
    main()
