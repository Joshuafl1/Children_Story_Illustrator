"""FLUX.2 [klein] 4B multi-reference illustration (methods "flux_multiref" and "flux_best").

  1. Draw a reference picture of each main character's default look with FLUX.2 klein.
  2. For every other look a character has in the story (e.g. Pip "without hat", the frog as
     "prince"), make a look reference: two candidates, one EDITED from the default reference
     (best for small changes) and one drawn FRESH from the look's description (best for big
     changes like transformations). CLIP keeps the candidate that best matches the look
     description and shows the least of any removed items (see score_look()).
  3. For every scene, pass the references of the (up to 3 most important) characters in the
     scene, in their look for that scene, as reference images (`image=[...]`) with a prompt that
     says which reference is which character. FLUX.2 treats these as in-context references.
  4. flux_best: draw N candidates per scene and keep the best (rerank.py).

Why it beats the SDXL methods: FLUX.2 klein reads long prompts (no 77-token CLIP limit) and was
trained for multi-reference editing, so it rarely swaps features between characters.

Model: black-forest-labs/FLUX.2-klein-4B (Apache 2.0, ~13 GB VRAM, 4-step distilled).
Needs a GPU with bfloat16 support (L4 / A100); a T4 will be very slow.

Outputs match generate.py: <out_root>/<story_id>/<method>/scene_XX.png + metadata.json,
so evaluate.py scores them alongside the SDXL methods.

Usage:
    PYTHONPATH=src python -m storyboard.flux_generate data/plans/*.json --candidates 3

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .generate import scene_characters
from .schema import Character, Look, Scene, StoryPlan, scene_look

METHOD = "flux_multiref"
BEST_METHOD = "flux_best"  # same, but best of N candidates per scene (see rerank.py)
FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"
MAX_REFS = 3        # reference images per scene (klein supports up to 4 images in total)
MAX_CHARACTERS = 5  # characters that get reference pictures


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "x"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- looks
def flux_reference_prompt(description: str, style: str) -> str:
    # The name is left out on purpose: FLUX renders text well and would write it on the image.
    return (
        f"A single character illustration: {description}. Full body, whole character visible, "
        f"standing in the center, friendly expression, plain white background, no text, no letters. "
        f"{style}. Gentle and suitable for young children."
    )


def look_edit_prompt(look: Look) -> str:
    parts = []
    if look.removed:
        parts.append(f"Remove the {_join(look.removed)} from this character completely.")
    parts.append(f"The character should look like this: {look.description}.")
    parts.append("Keep the same art style and plain white background. Show only this one character. No text.")
    return " ".join(parts)


def score_look(text_sim: float, item_sim: float, identity_sim: float) -> float:
    """Higher = better look reference: matches the look description, shows little of the removed
    items, and still resembles the default reference (small weight, so transformations can win)."""
    return 2.0 * text_sim - 2.0 * item_sim + 0.5 * identity_sim


def flux_scene_prompt(scene: Scene, plan: StoryPlan, chars: list[Character]) -> str:
    """Long, explicit prompt: which reference image is which character, then the scene."""
    parts = []
    if chars:
        descs = []
        for i, c in enumerate(chars):
            found = scene_look(scene, c)
            if found:
                _, look = found
                d = f"reference image {i + 1} shows {c.name} as they look in this scene: {look.description}"
                if look.removed:
                    d += f" ({c.name} is NOT wearing or carrying the {_join(look.removed)} here)"
            else:
                d = f"reference image {i + 1} shows {c.name} ({c.description})"
            descs.append(d)
        parts.append(
            "Use the reference images to keep the characters looking exactly the same: "
            + "; ".join(descs)
            + ". Each character keeps their own body, colors and clothing; do not mix features between them."
        )
        names = ", ".join(c.name for c in chars)
        parts.append(f"Each character ({names}) appears exactly once; no duplicates and no extra copies.")
        # Items taken off someone in this scene are somewhere else (in a pond, on a branch, held):
        # say explicitly that nobody wears them, so they don't jump onto another character.
        loose = sorted({it for c in chars if (f := scene_look(scene, c)) for it in f[1].removed})
        if loose:
            parts.append(f"Nobody in this scene is wearing the {_join(loose)}.")
    if scene.props:
        names = {c.name.lower() for c in plan.characters}
        held = []
        for obj, where in scene.props.items():
            if where.strip().lower() in names:
                held.append(f"there is exactly one {obj}, and {where} is holding it")
            elif where:
                held.append(f"there is exactly one {obj}, {where}")
            else:
                held.append(f"there is exactly one {obj}")
        parts.append("Objects: " + "; ".join(held) + ".")
    parts.append(f"Scene: {scene.prompt}.")
    parts.append(f"Story moment: {scene.text}")
    parts.append(
        f"Style: {plan.style}, a full illustrated scene with a detailed background, "
        f"gentle and suitable for young children, no text."
    )
    return " ".join(parts)


# ---------------------------------------------------------------- generator
class FluxStoryIllustrator:
    """Wraps a FLUX.2 klein pipeline for multi-reference story illustration."""

    def __init__(
        self,
        model_id: str = FLUX_MODEL,
        steps: int = 4,
        guidance: float = 1.0,
        size: int = 1024,
        low_vram: bool = False,
    ) -> None:
        import torch

        try:
            from diffusers import Flux2KleinPipeline
        except ImportError as e:
            raise ImportError(
                "Your diffusers version has no Flux2KleinPipeline. Run: pip install -U diffusers "
                "(or: pip install git+https://github.com/huggingface/diffusers.git), then restart."
            ) from e

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        try:
            self.pipe.vae.enable_tiling()
        except AttributeError:
            pass
        if low_vram and self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)
        self.steps, self.guidance, self.size = steps, guidance, size

    def _generate(self, prompt: str, seed: int, refs=None):
        gen = self.torch.Generator(device="cpu").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            height=self.size,
            width=self.size,
            guidance_scale=self.guidance,
            num_inference_steps=self.steps,
            generator=gen,
        )
        if refs:
            kwargs["image"] = refs if len(refs) > 1 else refs[0]
        return self.pipe(**kwargs).images[0]

    def _get_selector(self):
        if getattr(self, "_selector", None) is None:
            from .rerank import CandidateSelector

            self._selector = CandidateSelector()
        return self._selector

    def reference_image(self, plan: StoryPlan, c: Character, story_dir: Path, seed: int):
        """Default-look reference picture (cached)."""
        from PIL import Image

        path = story_dir / f"reference_flux_{_slug(c.name)}.png"
        if path.exists():
            return Image.open(path).convert("RGB"), path
        img = self._generate(flux_reference_prompt(c.description, plan.style), seed)
        story_dir.mkdir(parents=True, exist_ok=True)
        img.save(path)
        return img, path

    def look_reference(self, plan: StoryPlan, c: Character, look_name: str, look: Look, base,
                       story_dir: Path, seed: int):
        """Reference picture for a non-default look, chosen from an edited and a fresh candidate."""
        from PIL import Image

        path = story_dir / f"reference_flux_{_slug(c.name)}__{_slug(look_name)[:40]}.png"
        if path.exists():
            return Image.open(path).convert("RGB"), path, None
        if look.edit_only:
            # Only the change is known (e.g. "purple pajamas with stars"): edit the default reference.
            prompt = (f"Change this character's clothes to: {look.description}. Keep the same face, hair, "
                      f"body, art style and plain white background. Show only this one character. No text.")
            cands = {"edited": self._generate(prompt, seed, [base]),
                     "edited_2": self._generate(prompt, seed + 7, [base])}
        else:
            cands = {
                "edited": self._generate(look_edit_prompt(look), seed, [base]),
                "fresh": self._generate(flux_reference_prompt(look.description, plan.style), seed + 7),
            }
        sel = self._get_selector()
        scores = {}
        for kind, im in cands.items():
            t = sel.text_similarity(im, look.description)
            it = max((sel.text_similarity(im, x) for x in look.removed), default=0.0)
            idn = sel.image_similarity(im, base)
            scores[kind] = {"text": t, "removed_items": it, "identity": idn, "total": score_look(t, it, idn)}
        best = max(scores, key=lambda k: scores[k]["total"])
        cands[best].save(path)
        for kind, im in cands.items():
            if kind != best:
                im.save(path.with_name(f"{path.stem}_rejected_{kind}.png"))
        print(f"[look] {c.name} / {look_name}: " +
              ", ".join(f"{k} {v['total']:.3f}" for k, v in scores.items()) + f" -> kept {best}")
        return cands[best], path, {"chosen": best, "scores": scores}

    def illustrate(
        self, plan: StoryPlan, out_root: str | Path = "outputs", seed: int = 42, candidates: int = 1
    ) -> list[Path]:
        """candidates > 1: draw that many per scene and keep the best (method "flux_best")."""
        t_start = time.perf_counter()
        method = BEST_METHOD if candidates > 1 else METHOD
        selector = self._get_selector() if candidates > 1 else None
        story_dir = Path(out_root) / plan.story_id
        out_dir = story_dir / method
        out_dir.mkdir(parents=True, exist_ok=True)

        main_chars = plan.characters[:MAX_CHARACTERS]
        refs, ref_paths = {}, {}
        for i, c in enumerate(main_chars):
            img, path = self.reference_image(plan, c, story_dir, seed + 1000 * i)
            refs[c.name], ref_paths[c.name] = img, str(path)
        look_refs: dict[tuple[str, str], object] = {}  # (character, look name) -> image
        look_info: dict[str, dict] = {}

        meta = {
            "story_id": plan.story_id,
            "title": plan.title,
            "method": method,
            "model": FLUX_MODEL,
            "base_seed": seed,
            "steps": self.steps,
            "guidance": self.guidance,
            "candidates_per_scene": candidates,
            "reference_images": ref_paths or None,
            "look_references": look_info,
            "scenes": [],
        }
        paths = []
        for scene in plan.scenes:
            # Characters in story order of importance; the first MAX_REFS get reference images.
            chars = [c for c in scene_characters(scene, plan) if c.name in refs][:MAX_REFS]
            if not chars and scene.characters is None and main_chars:
                chars = [main_chars[0]]  # older plans without per-scene character lists
            scene_refs, looks_used = [], {}
            for c in chars:
                found = scene_look(scene, c)
                if not found:
                    scene_refs.append(refs[c.name])
                    continue
                look_name, look = found
                key = (c.name, look_name)
                if key not in look_refs:
                    i = [m.name for m in main_chars].index(c.name)
                    img_l, path_l, info = self.look_reference(
                        plan, c, look_name, look, refs[c.name], story_dir, seed + 1000 * i + 500)
                    look_refs[key] = img_l
                    look_info[f"{c.name} / {look_name}"] = {"reference": str(path_l), **(info or {})}
                scene_refs.append(look_refs[key])
                looks_used[c.name] = look_name
            prompt = flux_scene_prompt(scene, plan, chars)
            s = seed + scene.id
            t_scene = time.perf_counter()  # page time includes all drafts and their scoring
            if selector is None:
                img, scores, best = self._generate(prompt, s, scene_refs), None, 0
            else:
                # Draw several candidates (different seeds) and keep the best-scoring one.
                seeds = [s + 100 * k for k in range(candidates)]
                cands = [self._generate(prompt, sk, scene_refs) for sk in seeds]
                scores = selector.score(cands, scene.text or scene.prompt, scene_refs)
                best = max(range(len(cands)), key=lambda k: scores[k]["total"])
                img, s = cands[best], seeds[best]
                cand_dir = out_dir / "candidates"
                cand_dir.mkdir(exist_ok=True)
                for k, c_img in enumerate(cands):  # kept for the report/video
                    c_img.save(cand_dir / f"scene_{scene.id:02d}_c{k}{'_best' if k == best else ''}.png")
            path = out_dir / f"scene_{scene.id:02d}.png"
            img.save(path)
            paths.append(path)
            meta["scenes"].append({
                "id": scene.id, "text": scene.text, "prompt_used": prompt, "seed": s,
                "references_used": [c.name for c in chars], "looks": looks_used, "image": path.name,
                "candidate_scores": scores, "chosen_candidate": best,
                "seconds": round(time.perf_counter() - t_scene, 2),
            })
            print(f"[{plan.story_id}/{method}] scene {scene.id} -> {path}"
                  + (f" (picked candidate {best} of {candidates})" if selector else ""))

        # Timing: total includes reference pictures; per page includes all drafts of that page.
        meta["total_seconds"] = round(time.perf_counter() - t_start, 1)
        meta["seconds_per_page"] = round(sum(s["seconds"] for s in meta["scenes"]) / max(1, len(meta["scenes"])), 2)
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Illustrate story plans with FLUX.2 klein multi-reference")
    ap.add_argument("plans", nargs="+", type=Path)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--candidates", type=int, default=1, help=">1 = best-of-N (method flux_best)")
    args = ap.parse_args()
    ill = FluxStoryIllustrator(steps=args.steps, size=args.size, low_vram=args.low_vram)
    for p in args.plans:
        ill.illustrate(StoryPlan.load(p), args.out, args.seed, args.candidates)


if __name__ == "__main__":
    main()
