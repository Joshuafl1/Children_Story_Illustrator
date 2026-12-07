"""Compose illustrations + story text into picture-book pages and a PDF.

The illustrations never contain text: image models misspell words, so the words are
typeset here with Pillow, using Andika (SIL, OFL), a font designed for beginning readers
with the single-story "a" and "g" children learn to write. Sizes follow picture-book
practice (about 16-24 pt body text with generous line spacing).

Layouts (as in real picture books):
  full      - the art runs to the edges; the text sits on a soft paper-colored panel in the
              quieter part of the picture (top or bottom, chosen automatically).
  below     - the art on top, the text on white paper underneath.
  vignette  - the art with soft fading edges on a white page, the text underneath.
  mix       - full, below, vignette in turn, for page-to-page rhythm (default).

Usage:
    PYTHONPATH=src python -m storyboard.book --plan data/plans/pip.json --images outputs/pip/flux_best

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

from .schema import StoryPlan

FONT_DIR = Path(__file__).parent / "fonts"
PAGE = 1600                       # square page, px (8 in at 200 dpi)
MARGIN = 100
PAPER = (251, 247, 239)           # warm off-white
INK = (48, 42, 38)                # soft near-black, easier on the eye than pure black
TEXT_SIZES = {"small": 42, "medium": 52, "large": 64}  # ~15 / 19 / 23 pt at 200 dpi
LAYOUTS = ("mix", "full", "below", "vignette")
MIX = ("full", "below", "vignette")


# ---------------------------------------------------------------- text
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / ("Andika-Bold.ttf" if bold else "Andika-Regular.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:  # font file missing: fall back to Pillow's built-in font
        return ImageFont.load_default(size=size)


def _wrap(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def _fit_text(text: str, size: int, box_w: int, box_h: int, draw, bold: bool = False):
    """Largest font size <= size whose wrapped text fits in the box."""
    while True:
        font = _font(size, bold)
        lines = _wrap(text, font, box_w, draw)
        line_h = int(size * 1.45)  # generous leading for young readers
        if len(lines) * line_h <= box_h or size <= 26:
            return font, lines, line_h
        size -= 3


def _draw_text_block(img: Image.Image, text: str, box: tuple[int, int, int, int], size: int,
                     bold: bool = False) -> None:
    """Centered text inside box = (x0, y0, x1, y1), vertically centered."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    font, lines, line_h = _fit_text(text, size, x1 - x0, y1 - y0, draw, bold)
    y = y0 + ((y1 - y0) - len(lines) * line_h) // 2
    for ln in lines:
        w = draw.textlength(ln, font=font)
        draw.text((x0 + (x1 - x0 - w) / 2, y), ln, font=font, fill=INK)
        y += line_h


def _text_height(text: str, size: int, width: int) -> int:
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    _, lines, line_h = _fit_text(text, size, width, 10**6, probe)
    return len(lines) * line_h


# ---------------------------------------------------------------- layouts
def _blank() -> Image.Image:
    return Image.new("RGB", (PAGE, PAGE), PAPER)


def _rounded(img: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *img.size), radius=radius, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img, (0, 0), mask)
    return out


def page_full(art: Image.Image, text: str, size: int) -> Image.Image:
    page = art.convert("RGB").resize((PAGE, PAGE), Image.LANCZOS)
    # Put the text where the picture is calmest (lowest detail), top or bottom band.
    band = int(PAGE * 0.3)
    gray = page.convert("L").filter(ImageFilter.FIND_EDGES)
    top_busy = ImageStat.Stat(gray.crop((0, 0, PAGE, band))).mean[0]
    bottom_busy = ImageStat.Stat(gray.crop((0, PAGE - band, PAGE, PAGE))).mean[0]
    width = PAGE - 2 * MARGIN - 80
    th = _text_height(text, size, width)
    pad = 40
    h = th + 2 * pad
    y0 = MARGIN - 30 if top_busy < bottom_busy else PAGE - MARGIN + 30 - h
    box = (MARGIN, y0, PAGE - MARGIN, y0 + h)
    overlay = Image.new("RGBA", page.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle(box, radius=36, fill=(*PAPER, 225))
    page = Image.alpha_composite(page.convert("RGBA"), overlay).convert("RGB")
    _draw_text_block(page, text, (box[0] + 40, box[1] + pad, box[2] - 40, box[3] - pad), size)
    return page


def page_below(art: Image.Image, text: str, size: int) -> Image.Image:
    page = _blank()
    side = int(PAGE * 0.66)
    pic = _rounded(art.convert("RGB").resize((side, side), Image.LANCZOS), 28)
    x, y = (PAGE - side) // 2, 80
    page.paste(pic, (x, y), pic)
    _draw_text_block(page, text, (MARGIN, y + side + 40, PAGE - MARGIN, PAGE - 70), size)
    return page


def page_vignette(art: Image.Image, text: str, size: int) -> Image.Image:
    page = _blank()
    side = int(PAGE * 0.72)
    pic = art.convert("RGB").resize((side, side), Image.LANCZOS)
    # Soft oval fade into the paper.
    mask = Image.new("L", (side, side), 0)
    inset = int(side * 0.06)
    ImageDraw.Draw(mask).ellipse((inset, inset, side - inset, side - inset), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(side * 0.05))
    x, y = (PAGE - side) // 2, 50
    page.paste(pic, (x, y), mask)
    _draw_text_block(page, text, (MARGIN, y + side + 10, PAGE - MARGIN, PAGE - 70), size)
    return page


LAYOUT_FUNCS = {"full": page_full, "below": page_below, "vignette": page_vignette}


def title_page(title: str, art: Image.Image | None) -> Image.Image:
    page = _blank()
    _draw_text_block(page, title, (MARGIN, 120, PAGE - MARGIN, 420), 104, bold=True)
    if art is not None:
        side = int(PAGE * 0.62)
        pic = art.convert("RGB").resize((side, side), Image.LANCZOS)
        mask = Image.new("L", (side, side), 0)
        inset = int(side * 0.06)
        ImageDraw.Draw(mask).ellipse((inset, inset, side - inset, side - inset), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(side * 0.05))
        page.paste(pic, ((PAGE - side) // 2, 470), mask)
    return page


def end_page() -> Image.Image:
    page = _blank()
    _draw_text_block(page, "The End", (MARGIN, PAGE // 2 - 150, PAGE - MARGIN, PAGE // 2 + 150), 110,
                     bold=True)
    return page


# ---------------------------------------------------------------- book
def make_book(
    plan: StoryPlan,
    image_paths: list[str | Path],
    out_dir: str | Path,
    layout: str = "mix",
    text_size: str = "medium",
    cover_image: str | Path | None = None,
) -> dict:
    """Write page PNGs and <title>.pdf to out_dir. Returns {"pages": [...], "pdf": path}."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    size = TEXT_SIZES.get(text_size, TEXT_SIZES["medium"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arts = [Image.open(p) for p in image_paths]
    cover = Image.open(cover_image) if cover_image else (arts[0] if arts else None)
    pages = [title_page(plan.title, cover)]
    for i, (scene, art) in enumerate(zip(plan.scenes, arts)):
        kind = MIX[i % len(MIX)] if layout == "mix" else layout
        text = scene.page_text or scene.text or ""
        pages.append(LAYOUT_FUNCS[kind](art, text, size))
    pages.append(end_page())

    paths = []
    for n, pg in enumerate(pages):
        p = out_dir / f"page_{n:02d}.png"
        pg.save(p)
        paths.append(p)
    safe = "".join(ch for ch in plan.title if ch.isalnum() or ch in " -_").strip() or "storybook"
    pdf = out_dir / f"{safe}.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=200)
    return {"pages": paths, "pdf": pdf}


def main() -> None:
    ap = argparse.ArgumentParser(description="Make a picture book PDF from a plan and its illustrations")
    ap.add_argument("--plan", type=Path, required=True, help="plan JSON (data/plans/<story>.json)")
    ap.add_argument("--images", type=Path, required=True, help="folder with scene_XX.png")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default <images>/book)")
    ap.add_argument("--layout", default="mix", choices=LAYOUTS)
    ap.add_argument("--text-size", default="medium", choices=list(TEXT_SIZES))
    args = ap.parse_args()
    plan = StoryPlan.load(args.plan)
    imgs = [args.images / f"scene_{s.id:02d}.png" for s in plan.scenes]
    res = make_book(plan, imgs, args.out or args.images / "book", args.layout, args.text_size)
    print(f"Book: {res['pdf']} ({len(res['pages'])} pages)")


if __name__ == "__main__":
    main()
