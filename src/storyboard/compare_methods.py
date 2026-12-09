"""Compare the illustration methods on the same stories, plans and seeds (evaluation).

Runs every method in ALL_METHODS (SDXL: baseline, charsheet, ip_adapter, ip_multi;
FLUX.2: flux_multiref, flux_best) on the same cached story plans and seeds, then
scores them with evaluate.py (CLIP text-image, DINOv2 and CLIP consistency, seconds
per page) and writes outputs/comparison/results_summary.md + comparison grids.

Usage:
    PYTHONPATH=src python -m storyboard.compare_methods data/stories/*.txt

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .generate import ALL_METHODS, METHODS as SDXL_METHODS, StoryIllustrator
from .make_books import resolve_style
from .schema import StoryPlan
from .story_parser import DEFAULT_STYLE, parse_story, unload_local_llm


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare illustration methods on the same stories")
    ap.add_argument("stories", nargs="+", type=Path)
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    ap.add_argument("--n-scenes", type=int, default=6)
    ap.add_argument("--style", default=DEFAULT_STYLE)
    ap.add_argument("--plans-dir", type=Path, default=Path("data/plans"))
    ap.add_argument("--out", default="outputs/comparison")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=25, help="SDXL steps")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--ip-scale", type=float, default=0.4)
    ap.add_argument("--ip-mode", default="full", choices=["full", "style"])
    ap.add_argument("--multi-scale", type=float, default=0.6, help="ip_multi strength in two-character scenes")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--candidates", type=int, default=3, help="flux_best: candidates per scene")
    ap.add_argument("--replan", action="store_true", help="ignore cached plans")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    style = resolve_style(args.style)
    plans = []
    for story in args.stories:
        plan_path = args.plans_dir / f"{story.stem}.json"
        if plan_path.exists() and not args.replan:
            plan = StoryPlan.load(plan_path)
            plan.style = style  # the style only affects prompts, so a cached plan can switch style
            print(f"[plan] using cached {plan_path}")
        else:
            plan = parse_story(story.read_text(), story.stem, args.n_scenes, style)
            plan.save(plan_path)
            print(f"[plan] {story.stem}: {len(plan.characters)} characters, {len(plan.scenes)} scenes")
        plans.append(plan)

    unload_local_llm()  # free GPU memory before loading SDXL

    def free_gpu() -> None:
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    sdxl_methods = [m for m in args.methods if m in SDXL_METHODS]
    if sdxl_methods:
        ill = StoryIllustrator(
            use_ip_adapter=bool({"ip_adapter", "ip_multi"} & set(sdxl_methods)),
            ip_adapter_scale=args.ip_scale,
            ip_mode=args.ip_mode,
            multi_scale=args.multi_scale,
            steps=args.steps,
            size=args.size,
            low_vram=args.low_vram,
        )
        for plan in plans:
            for m in sdxl_methods:
                ill.illustrate(plan, m, args.out, args.seed)
        del ill  # only one image model on the GPU at a time
        free_gpu()

    flux_runs = [(m, 1 if m == "flux_multiref" else args.candidates)
                 for m in ("flux_multiref", "flux_best") if m in args.methods]
    if flux_runs:
        from .flux_generate import FluxStoryIllustrator

        flux = FluxStoryIllustrator(size=args.size, low_vram=args.low_vram)
        for plan in plans:
            for _, n in flux_runs:
                flux.illustrate(plan, args.out, args.seed, candidates=n)
        del flux
        free_gpu()

    if not args.skip_eval:
        subprocess.run([sys.executable, "-m", "storyboard.evaluate", "--out", args.out], check=True)


if __name__ == "__main__":
    main()
