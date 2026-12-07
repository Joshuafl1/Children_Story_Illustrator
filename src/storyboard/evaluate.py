"""Score generated storyboards and build comparison grids.

Metrics, per (story, method):
  clip_text_image   - CLIPScore (100 * cosine, floored at 0) between each image and the
                      *story passage* it illustrates (scene.text, not the prompt, so all
                      methods are judged against the same text). Higher = matches story.
  dino_consistency  - mean pairwise cosine similarity of DINOv2 image embeddings across
                      the story's scenes. Higher = more visually consistent.
  clip_consistency  - same, using CLIP image embeddings.

Consistency alone can be gamed (identical images score 1.0), so always read it
next to clip_text_image: a good method raises consistency without losing alignment.

Writes outputs/results.csv, outputs/results_summary.md, outputs/<story>/comparison.png
and outputs/human_ratings_template.csv.

Usage:
    PYTHONPATH=src python -m storyboard.evaluate --out outputs

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

from .generate import ALL_METHODS as METHODS

CLIP_ID = "openai/clip-vit-large-patch14"
DINO_ID = "facebook/dinov2-small"


def _features(x):
    """transformers versions differ: get_*_features may return a tensor or an output object."""
    if hasattr(x, "pooler_output") and not hasattr(x, "shape"):
        return x.pooler_output
    return x


def mean_pairwise_cosine(emb) -> float:
    n = emb.shape[0]
    if n < 2:
        return float("nan")
    sims = [float((emb[i] * emb[j]).sum()) for i, j in itertools.combinations(range(n), 2)]
    return sum(sims) / len(sims)


class Scorer:
    def __init__(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.dino = AutoModel.from_pretrained(DINO_ID).to(self.device).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)

    def _norm(self, x):
        return x / x.norm(dim=-1, keepdim=True)

    def score(self, images, texts) -> dict:
        torch = self.torch
        with torch.no_grad():
            ci = self.clip_proc(images=images, return_tensors="pt").to(self.device)
            img_emb = self._norm(_features(self.clip.get_image_features(**ci)))
            ct = self.clip_proc(
                text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77
            ).to(self.device)
            txt_emb = self._norm(_features(self.clip.get_text_features(**ct)))
            di = self.dino_proc(images=images, return_tensors="pt").to(self.device)
            out = self.dino(**di)
            dino_emb = getattr(out, "pooler_output", None)
            if dino_emb is None:
                dino_emb = out.last_hidden_state[:, 0]
            dino_emb = self._norm(dino_emb)

        clip_scores = (100 * (img_emb * txt_emb).sum(-1)).clamp(min=0)
        return {
            "clip_text_image": float(clip_scores.mean()),
            "dino_consistency": mean_pairwise_cosine(dino_emb.cpu()),
            "clip_consistency": mean_pairwise_cosine(img_emb.cpu()),
            "n_scenes": len(images),
        }


def comparison_grid(story_dir: Path, thumb: int = 256) -> Path | None:
    """Rows = methods, columns = scenes. Handy for the README and the videos."""
    from PIL import Image, ImageDraw

    rows = []
    for m in METHODS:
        imgs = sorted((story_dir / m).glob("scene_*.png"))
        if imgs:
            rows.append((m, imgs))
    if not rows:
        return None
    label_w = 140
    cols = max(len(r[1]) for r in rows)
    grid = Image.new("RGB", (label_w + cols * thumb, len(rows) * thumb), "white")
    draw = ImageDraw.Draw(grid)
    for r, (m, imgs) in enumerate(rows):
        draw.text((10, r * thumb + thumb // 2), m, fill="black")
        for c, p in enumerate(imgs):
            im = Image.open(p).convert("RGB").resize((thumb, thumb))
            grid.paste(im, (label_w + c * thumb, r * thumb))
    path = story_dir / "comparison.png"
    grid.save(path)
    return path


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser(description="Evaluate generated storyboards")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    metas = sorted(args.out.glob("*/*/metadata.json"))
    if not metas:
        raise SystemExit(f"No metadata.json files under {args.out}/<story>/<method>/")

    scorer = Scorer()
    rows = []
    for meta_path in metas:
        meta = json.loads(meta_path.read_text())
        images = [Image.open(meta_path.parent / s["image"]).convert("RGB") for s in meta["scenes"]]
        texts = [s["text"] for s in meta["scenes"]]
        res = scorer.score(images, texts)
        res["seconds_per_page"] = meta.get("seconds_per_page", float("nan"))
        rows.append({"story_id": meta["story_id"], "method": meta["method"], **res})
        print(f"{meta['story_id']:<28} {meta['method']:<11} "
              f"CLIP={res['clip_text_image']:.2f}  DINO-cons={res['dino_consistency']:.3f}  "
              f"CLIP-cons={res['clip_consistency']:.3f}")

    fields = ["story_id", "method", "clip_text_image", "dino_consistency", "clip_consistency", "n_scenes",
              "seconds_per_page"]
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
    lines = [
        "| Method | CLIP text-image ↑ | DINOv2 consistency ↑ | CLIP consistency ↑ | Seconds per page | Stories |",
        "|---|---|---|---|---|---|",
    ]
    for m in METHODS:
        rs = by_method.get(m)
        if not rs:
            continue
        avg = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        lines.append(f"| {m} | {avg('clip_text_image'):.2f} | {avg('dino_consistency'):.3f} | "
                     f"{avg('clip_consistency'):.3f} | {avg('seconds_per_page'):.1f} | {len(rs)} |")
    summary = "\n".join(lines) + "\n"
    (args.out / "results_summary.md").write_text(summary)
    print("\n" + summary)

    for story_dir in sorted({p.parent.parent for p in metas}):
        g = comparison_grid(story_dir)
        if g:
            print(f"grid -> {g}")

    with open(args.out / "human_ratings_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["story_id", "method", "rater", "character_consistency_1to5", "matches_story_1to5", "notes"])
        for r in rows:
            w.writerow([r["story_id"], r["method"], "", "", "", ""])


if __name__ == "__main__":
    main()
