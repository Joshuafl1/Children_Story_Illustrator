"""Gradio web app: paste or upload a children's story, get it illustrated.

Usage:
    PYTHONPATH=src python -m storyboard.app            # local
    PYTHONPATH=src python -m storyboard.app --share    # public link (use on Colab)

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import re
import time

import gradio as gr

from .generate import ALL_METHODS, StoryIllustrator
from .story_parser import DEFAULT_STYLE, STYLE_PRESETS, _provider, parse_story, unload_local_llm

_ILLUSTRATOR = None  # StoryIllustrator (SDXL) or FluxStoryIllustrator; only one loaded at a time
_BACKEND: str | None = None
_ARGS: argparse.Namespace | None = None


def _free_illustrator() -> None:
    """Free the cached image model's GPU memory so the LLM has room to plan the next book.

    Without this, a cached image model from a previous request stays resident while the LLM
    loads for the next one, which can exceed GPU memory even though each model fits on its own.
    """
    global _ILLUSTRATOR, _BACKEND
    if _ILLUSTRATOR is None:
        return
    import gc

    import torch

    _ILLUSTRATOR = None
    _BACKEND = None
    gc.collect()
    torch.cuda.empty_cache()


def _get_illustrator(method: str):
    """Load the image model the method needs, swapping models if the method changed."""
    global _ILLUSTRATOR, _BACKEND
    backend = "flux" if method.startswith("flux") else "sdxl"
    if _ILLUSTRATOR is not None and _BACKEND != backend:
        import gc

        import torch

        _ILLUSTRATOR = None
        gc.collect()
        torch.cuda.empty_cache()
    _BACKEND = backend
    if _ILLUSTRATOR is None and backend == "flux":
        from .flux_generate import FluxStoryIllustrator

        _ILLUSTRATOR = FluxStoryIllustrator(size=_ARGS.size, low_vram=_ARGS.low_vram)
    if _ILLUSTRATOR is None:  # load SDXL once, on first request
        # With a local LLM, SDXL must be CPU-offloaded between requests so the LLM fits.
        low_vram = _ARGS.low_vram or _provider() == "local"
        _ILLUSTRATOR = StoryIllustrator(
            use_ip_adapter=True, steps=_ARGS.steps, size=_ARGS.size, low_vram=low_vram
        )
    return _ILLUSTRATOR


TEXT_MODES = {"Keep the story's own words": "original", "Simplify for young readers (3-6)": "simple"}
LAYOUT_CHOICES = {"Mix, like a real picture book": "mix", "Full-page pictures": "full",
                  "Picture above, text below": "below", "Soft-edged pictures": "vignette"}


def run(story: str, method: str, n_scenes: int, style: str, seed: int, text_mode: str, layout: str,
        text_size: str, progress=gr.Progress()):
    if not story.strip():
        raise gr.Error("Paste or upload a story first.")
    progress(0.05, desc="Reading the story...")
    if not _ARGS.keep_llm:
        # Free any image model left over from a previous book first, the same way the LLM is
        # freed below before the image model loads — otherwise both can be resident at once.
        _free_illustrator()
    story_id = re.sub(r"\W+", "_", story.strip().split("\n")[0][:30]).strip("_").lower() or "story"
    story_id = f"app_{story_id}_{int(time.time())}"
    plan = parse_story(story, story_id, int(n_scenes), style or DEFAULT_STYLE,
                       text_mode=TEXT_MODES.get(text_mode, "original"))
    # A cramped GPU (e.g. a T4) can't hold the local LLM and the image model at once, so by
    # default the LLM is unloaded after each request (it reloads from disk cache next time,
    # ~20-40 s). Pass --keep-llm on a GPU with enough VRAM for both at once to skip this.
    if not _ARGS.keep_llm:
        unload_local_llm()

    cast = "\n".join(f"- **{c.name}**: {c.description}" for c in plan.characters) or "_none found_"
    progress(0.2, desc="Loading the image model (first run takes a few minutes)...")
    ill = _get_illustrator(method)
    progress(0.3, desc=f"Drawing {len(plan.scenes)} scenes...")
    if method.startswith("flux"):
        paths = ill.illustrate(plan, "outputs/app", int(seed), candidates=3 if method == "flux_best" else 1)
    else:
        paths = ill.illustrate(plan, method, "outputs/app", int(seed))
    progress(0.95, desc="Making the book...")
    from .book import make_book

    book = make_book(plan, paths, paths[0].parent / "book", LAYOUT_CHOICES.get(layout, "mix"),
                     text_size.lower())
    gallery = [(str(p), f"Page {i}") for i, p in enumerate(book["pages"])]
    return gallery, f"### {plan.title}\n**Characters**\n{cast}", str(book["pdf"])


def load_file(path: str | None) -> str:
    """Read an uploaded .txt story into the text box."""
    if not path:
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def build() -> gr.Blocks:
    with gr.Blocks(title="StoryBoard") as demo:
        gr.Markdown(
            "# StoryBoard\nPaste or upload a children's story, choose an art style, and get a picture "
            "book where the characters look the same on every page."
        )
        with gr.Row():
            with gr.Column(scale=1):
                story = gr.Textbox(label="Story", lines=14, placeholder="Once upon a time...")
                upload = gr.File(label="...or upload a .txt file", file_types=[".txt"], type="filepath")
                preset = gr.Dropdown(list(STYLE_PRESETS) + ["Custom"], value=next(iter(STYLE_PRESETS)),
                                     label="Art style")
                style = gr.Textbox(value=DEFAULT_STYLE, lines=2,
                                   label="Style description (pick 'Custom' or edit to describe your own)")
                text_mode = gr.Radio(list(TEXT_MODES), value=next(iter(TEXT_MODES)), label="Words on the page")
                layout = gr.Dropdown(list(LAYOUT_CHOICES), value=next(iter(LAYOUT_CHOICES)), label="Page layout")
                text_size = gr.Radio(["Small", "Medium", "Large"], value="Medium", label="Text size")
                n_scenes = gr.Slider(3, 8, value=6, step=1, label="Number of pictures")
                method = gr.Dropdown(list(ALL_METHODS), value="flux_best", label="Illustration method (advanced; flux_best is recommended)")
                seed = gr.Number(value=42, precision=0, label="Seed")
                btn = gr.Button("Make my picture book", variant="primary")
            with gr.Column(scale=2):
                info = gr.Markdown()
                pdf = gr.File(label="Download the book (PDF)")
                gallery = gr.Gallery(label="Pages", columns=2, height="auto")
        upload.upload(load_file, upload, story)
        preset.change(lambda k: STYLE_PRESETS.get(k, ""), preset, style)
        btn.click(run, [story, method, n_scenes, style, seed, text_mode, layout, text_size],
                  [gallery, info, pdf])
    return demo


def main() -> None:
    global _ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--keep-llm", action="store_true",
                    help="keep the local LLM loaded between requests instead of reloading it "
                         "each time (needs enough VRAM for the LLM + image model at once, e.g. "
                         "a 24GB+ GPU)")
    _ARGS = ap.parse_args()
    build().queue().launch(share=_ARGS.share)


if __name__ == "__main__":
    main()
