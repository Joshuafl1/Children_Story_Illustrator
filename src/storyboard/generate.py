"""StoryPlan -> images with Stable Diffusion XL, using one of four consistency methods.

Methods (the experiment compares these):
  baseline   - each scene's prompt as written by the LLM (characters only named),
               a different seed per scene. This is the naive approach.
  charsheet  - every character name in the prompt is expanded with that character's
               fixed visual description, and all scenes share one seed.
  ip_adapter - charsheet prompts + IP-Adapter: a reference portrait of the main
               character is generated first and fed to the scenes they appear in.
  ip_multi   - one reference per main character (up to 2). One-character scenes use that
               character's reference; two-character scenes put each reference on its own
               half of the image with IP-Adapter attention masks, and the prompt says who
               is on the left/right. Targets SDXL mixing up two characters' features.

Outputs go to <out_root>/<story_id>/<method>/scene_XX.png plus metadata.json.

Usage:
    PYTHONPATH=src python -m storyboard.generate data/plans/lighthouse.json --methods baseline ip_adapter

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .schema import Character, Scene, StoryPlan, scene_look

METHODS = ("baseline", "charsheet", "ip_adapter", "ip_multi")  # SDXL methods (this file)
ALL_METHODS = METHODS + ("flux_multiref", "flux_best")  # + FLUX.2 klein (flux_generate.py)
DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
NEGATIVE_PROMPT = (
    "text, watermark, signature, blurry, deformed, extra limbs, extra fingers, "
    "bad anatomy, low quality, duplicate, multiple heads, "
    # keep illustrations child-friendly
    "scary, horror, gore, blood, violence, weapons, creepy, photorealistic"
)


# ---------------------------------------------------------------- prompts
def baseline_prompt(scene: Scene, plan: StoryPlan) -> str:
    return f"{scene.prompt}, {plan.style}"


def scene_characters(scene: Scene, plan: StoryPlan) -> list[Character]:
    """Characters in this scene: those the LLM listed, plus any named in the prompt."""
    listed = {n.lower() for n in scene.characters or []}
    return [
        c for c in plan.characters
        if c.name.lower() in listed or re.search(rf"\b{re.escape(c.name)}\b", scene.prompt, re.I)
    ]


def charsheet_prompt(scene: Scene, plan: StoryPlan) -> str:
    """Add each in-scene character's fixed description to the prompt.

    SDXL's text encoders only read about 77 tokens, so descriptions go early in the
    prompt: in-line after the character's name, or as a prefix if the name isn't used.
    """
    p, prefix = scene.prompt, []
    chars = scene_characters(scene, plan)
    max_words = 12 if len(chars) <= 1 else 7  # cap length to stay within ~77 tokens
    for c in chars:
        found = scene_look(scene, c)  # e.g. Pip "without hat": use that look's description
        desc = " ".join((found[1].description if found else c.description).split()[:max_words])
        pat = re.compile(rf"\b{re.escape(c.name)}\b", re.I)
        if pat.search(p):
            p = pat.sub(lambda m: f"{m.group(0)} ({desc})", p, count=1)
        else:
            prefix.append(f"{c.name}, {desc}")
    if prefix:
        p = "; ".join(prefix) + ": " + p
    return f"{p}, {plan.style}"


def two_character_prompt(scene: Scene, plan: StoryPlan, left: Character, right: Character) -> str:
    """Prompt for a masked two-character scene.

    Text conditioning applies to the whole image (only the reference images are
    masked), so long descriptions of both characters make each one borrow the
    other's features. Instead: say up front who is where with a short description,
    then the scene with plain names.
    """
    def short(c: Character) -> str:
        found = scene_look(scene, c)
        first = (found[1].description if found else c.description).split(",")[0]  # e.g. "Little hedgehog with a red knitted hat"
        return " ".join(first.split()[:7])

    return (
        f"{left.name}, {short(left)}, on the left; {right.name}, {short(right)}, on the right. "
        f"{scene.prompt}, {plan.style}"
    )


def reference_prompt(plan: StoryPlan, character: Character | None = None) -> str:
    c = character or plan.characters[0]
    # Small, full-body figure on a blank background, so IP-Adapter picks up the
    # character's look without copying a close-up composition into every scene.
    return (
        f"full body character design of {c.description}, whole body visible, "
        f"small figure standing in the center, simple plain white background, {plan.style}"
    )


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "character"


# ---------------------------------------------------------------- generator
class StoryIllustrator:
    """Wraps an SDXL pipeline (optionally with IP-Adapter) for story illustration."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        use_ip_adapter: bool = True,
        ip_adapter_scale: float = 0.4,
        ip_mode: str = "full",
        multi_scale: float = 0.6,
        steps: int = 30,
        guidance: float = 7.0,
        size: int = 1024,
        low_vram: bool = False,
    ) -> None:
        import torch
        from diffusers import AutoPipelineForText2Image

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        kwargs = {"torch_dtype": dtype, "use_safetensors": True}
        if self.device == "cuda":
            kwargs["variant"] = "fp16"
            # SDXL's stock VAE must upcast to float32 to decode, causing a big memory
            # spike at the end of every image. This fine-tuned VAE works in float16.
            from diffusers import AutoencoderKL

            kwargs["vae"] = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
        self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
        # Decode in tiles/slices to keep the decoding step's memory low.
        try:
            self.pipe.vae.enable_tiling()
            self.pipe.vae.enable_slicing()
        except AttributeError:
            pass

        self.use_ip_adapter = use_ip_adapter
        self.ip_adapter_scale = ip_adapter_scale
        # Two-character masked scenes need stronger references, because the text
        # (which isn't masked) pulls both characters toward each other's features.
        self.multi_scale = multi_scale
        # "full": reference affects the whole image (strong look, but copies its layout).
        # "style": reference only feeds the UNet's appearance block (InstantStyle-style
        #          block targeting), so the scene layout comes from the text prompt.
        if ip_mode not in ("full", "style"):
            raise ValueError("ip_mode must be 'full' or 'style'")
        self.ip_mode = ip_mode
        if use_ip_adapter:
            # Must be loaded before CPU offload is enabled.
            self.pipe.load_ip_adapter(
                "h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin"
            )
        if low_vram and self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)

        self.steps, self.guidance, self.size = steps, guidance, size

    def _lr_masks(self):
        """Left-half / right-half masks in the format IP-Adapter masking expects."""
        if getattr(self, "_masks", None) is None:
            from diffusers.image_processor import IPAdapterMaskProcessor
            from PIL import Image

            w = h = self.size
            left = Image.new("L", (w, h), 0)
            left.paste(255, (0, 0, w // 2, h))
            right = Image.new("L", (w, h), 0)
            right.paste(255, (w // 2, 0, w, h))
            m = IPAdapterMaskProcessor().preprocess([left, right], height=h, width=w)
            self._masks = [m.reshape(1, m.shape[0], m.shape[2], m.shape[3])]
        return self._masks

    def _generate(self, prompt: str, seed: int, ip_image=None, ip_scale: float = 0.0):
        """ip_image: None, one PIL image, or a list of two (left, right) for masked generation."""
        from PIL import Image

        gen = self.torch.Generator(device="cpu").manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance,
            height=self.size,
            width=self.size,
            generator=gen,
        )
        if self.use_ip_adapter and isinstance(ip_image, list) and len(ip_image) == 2 and ip_scale > 0:
            # Two characters: each reference only influences its half of the image.
            self.pipe.set_ip_adapter_scale([[ip_scale, ip_scale]])
            kwargs["ip_adapter_image"] = [ip_image]
            kwargs["cross_attention_kwargs"] = {"ip_adapter_masks": self._lr_masks()}
        elif self.use_ip_adapter:
            if isinstance(ip_image, list):
                ip_image = ip_image[0] if ip_image else None
            # Once IP-Adapter is loaded the pipeline always expects an image;
            # scale 0 + a blank image turns it off for the non-IP methods.
            if ip_scale > 0 and self.ip_mode == "style":
                self.pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, ip_scale, 0.0]}})
            else:
                self.pipe.set_ip_adapter_scale(ip_scale)
            kwargs["ip_adapter_image"] = ip_image or Image.new("RGB", (224, 224), (128, 128, 128))
        return self.pipe(**kwargs).images[0]

    def reference_image(self, plan: StoryPlan, story_dir: Path, seed: int, character: Character | None = None):
        """Generate (or reuse) a reference portrait of a character (default: the main one)."""
        from PIL import Image

        name = "reference.png" if character is None else f"reference_{_slug(character.name)}.png"
        path = story_dir / name
        if path.exists():
            return Image.open(path).convert("RGB"), path
        img = self._generate(reference_prompt(plan, character), seed)
        story_dir.mkdir(parents=True, exist_ok=True)
        img.save(path)
        return img, path

    def illustrate(
        self, plan: StoryPlan, method: str, out_root: str | Path = "outputs", seed: int = 42
    ) -> list[Path]:
        """Generate one image per scene with the given method. Returns image paths."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method in ("ip_adapter", "ip_multi") and not self.use_ip_adapter:
            raise ValueError(f"{method} method needs StoryIllustrator(use_ip_adapter=True)")
        if method in ("ip_adapter", "ip_multi") and not plan.characters:
            print(f"[{plan.story_id}] no characters found; {method} falls back to charsheet")

        t_start = time.perf_counter()
        story_dir = Path(out_root) / plan.story_id
        out_dir = story_dir / method
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_img, ref_path = None, None
        if method == "ip_adapter" and plan.characters:
            ref_img, ref_path = self.reference_image(plan, story_dir, seed)
        refs: dict[str, object] = {}  # ip_multi: character name -> reference image
        ref_paths: dict[str, str] = {}
        if method == "ip_multi":
            for i, c in enumerate(plan.characters[:2]):
                img_c, path_c = self.reference_image(plan, story_dir, seed + 1000 * i, c)
                refs[c.name], ref_paths[c.name] = img_c, str(path_c)

        meta = {
            "story_id": plan.story_id,
            "title": plan.title,
            "method": method,
            "base_seed": seed,
            "ip_adapter_scale": self.ip_adapter_scale if ref_img is not None else 0.0,
            "ip_mode": self.ip_mode if ref_img is not None else None,
            "reference_image": str(ref_path) if ref_path else None,
            "reference_images": ref_paths or None,
            "scenes": [],
        }
        paths = []
        main = plan.characters[0] if plan.characters else None
        for scene in plan.scenes:
            if method == "baseline":
                prompt, s = baseline_prompt(scene, plan), seed + scene.id
            elif method == "charsheet":
                # one shared seed is part of this method's consistency trick
                prompt, s = charsheet_prompt(scene, plan), seed
            else:
                # IP-Adapter handles consistency, so each scene gets its own seed;
                # a shared seed made every picture start from the same layout
                prompt, s = charsheet_prompt(scene, plan), seed + scene.id
            in_scene = scene_characters(scene, plan)
            refs_used: list[str] = []
            if method == "ip_multi":
                chosen = [c for c in in_scene if c.name in refs][:2]
                if not chosen and scene.characters is None and main is not None:
                    chosen = [main]  # older plans without per-scene character lists
                refs_used = [c.name for c in chosen]
                if len(chosen) == 2:
                    prompt = two_character_prompt(scene, plan, chosen[0], chosen[1])
                    ip_in, scale = [refs[n] for n in refs_used], self.multi_scale
                else:
                    ip_in = refs[refs_used[0]] if refs_used else None
                    scale = self.ip_adapter_scale if refs_used else 0.0
            else:
                # Only use the main character's reference in scenes they appear in, so it
                # doesn't leak onto other characters. Old plans without per-scene
                # character lists fall back to using it everywhere.
                use_ref = ref_img is not None and (main in in_scene or (scene.characters is None and not in_scene))
                scale = self.ip_adapter_scale if use_ref else 0.0
                ip_in = ref_img
                if use_ref:
                    refs_used = [main.name]
            t_scene = time.perf_counter()
            img = self._generate(prompt, s, ip_in, scale)
            secs = time.perf_counter() - t_scene
            path = out_dir / f"scene_{scene.id:02d}.png"
            img.save(path)
            paths.append(path)
            meta["scenes"].append(
                {"id": scene.id, "text": scene.text, "prompt_used": prompt, "seed": s,
                 "ip_scale_used": scale, "references_used": refs_used, "image": path.name,
                 "seconds": round(secs, 2)}
            )
            print(f"[{plan.story_id}/{method}] scene {scene.id} -> {path}")

        # Timing: total includes reference pictures; per page is the page drawing alone.
        meta["total_seconds"] = round(time.perf_counter() - t_start, 1)
        meta["seconds_per_page"] = round(sum(s["seconds"] for s in meta["scenes"]) / max(1, len(meta["scenes"])), 2)
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate illustrations for story plans")
    ap.add_argument("plans", nargs="+", type=Path, help="plan JSON files")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--ip-scale", type=float, default=0.4)
    ap.add_argument("--ip-mode", default="full", choices=["full", "style"])
    ap.add_argument("--multi-scale", type=float, default=0.6, help="ip_multi strength in two-character scenes")
    ap.add_argument("--low-vram", action="store_true")
    args = ap.parse_args()

    ill = StoryIllustrator(
        use_ip_adapter=bool({"ip_adapter", "ip_multi"} & set(args.methods)),
        ip_adapter_scale=args.ip_scale,
        ip_mode=args.ip_mode,
        multi_scale=args.multi_scale,
        steps=args.steps,
        size=args.size,
        low_vram=args.low_vram,
    )
    for plan_path in args.plans:
        plan = StoryPlan.load(plan_path)
        for m in args.methods:
            ill.illustrate(plan, m, args.out, args.seed)


if __name__ == "__main__":
    main()
