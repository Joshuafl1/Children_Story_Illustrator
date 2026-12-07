"""Story -> StoryPlan: split a story into key scenes and extract character sheets.

An LLM reads the story and returns JSON with (a) a short visual description of
each main character and (b) N key scenes, each with an image prompt. If no LLM
is configured, a simple heuristic fallback is used so the pipeline still runs.

LLM provider is chosen with the LLM_PROVIDER environment variable:
  - "local":     open-weight model run on your own GPU with Hugging Face transformers,
                 no API key (model: LOCAL_MODEL, default Qwen/Qwen3-4B-Instruct-2507)
  - "anthropic": needs ANTHROPIC_API_KEY (model: ANTHROPIC_MODEL)
  - "openai":    needs OPENAI_API_KEY; set OPENAI_BASE_URL for any
                 OpenAI-compatible endpoint (model: OPENAI_MODEL)
  - "none":      heuristic fallback, no model at all
If LLM_PROVIDER is unset: "local" when a CUDA GPU is available, otherwise an API
provider if its key is set, otherwise "none".

Usage:
    PYTHONPATH=src python -m storyboard.story_parser data/stories/lighthouse_keeper.txt

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from .schema import Character, Scene, StoryPlan

STYLE_PRESETS = {
    # Named by medium and technique (how real picture books are described), never by artist.
    "Watercolor & ink": "children's picture book illustration, loose watercolor washes with fine ink outlines, "
                        "soft paper texture, gentle warm colors",
    "Gouache": "children's picture book illustration in opaque gouache paint, vivid saturated colors, "
               "simple flat shapes, visible brush texture",
    "Colored pencil": "children's picture book illustration in colored pencil on textured paper, "
                      "soft hatching, light airy colors",
    "Cut-paper collage": "children's picture book illustration made of cut and torn paper collage, "
                         "layered textured paper shapes, bold simple forms",
    "Vintage pencil": "vintage children's book illustration, soft pencil drawing with a muted limited "
                      "color palette, gentle and nostalgic",
}
DEFAULT_STYLE = STYLE_PRESETS["Watercolor & ink"]

SYSTEM_PROMPT = """You turn children's stories into illustration plans for a picture book drawn by a text-to-image model.
Return ONLY valid JSON, no commentary, in exactly this shape:
{
  "title": "story title",
  "characters": [
    {"name": "Name", "description": "default look, 8-12 words",
     "looks": {"look name": {"description": "full look, 8-12 words", "removed": ["item"]}}}
  ],
  "scenes": [
    {"id": 1, "text": "1-3 sentence summary of this moment in the story", "characters": ["Name"],
     "looks": {"Name": "a look name defined in that character's looks"},
     "props": {"object": "who holds it, or where it is"},
     "page_text": "words printed on this page", "prompt": "image prompt"}
  ]
}
Rules:
- Include at most 5 main characters, most important first. Characters may be children, adults, animals,
  toys or magical objects that act in the story; places, plants and scenery (a tree, a pond) are NOT
  characters unless they talk or act. Describe them purely visually: for people give age, hair and
  clothing; for animals or toys give species/type, color, size and any clothing or accessory. Invent
  plausible, friendly details if the story does not give them. If a character has no name
  (e.g. "the little fox"), use that phrase as the name.
- "description" is the character's DEFAULT look. Add "looks" ONLY if the character looks different in
  some part of the story, for example:
    an item is lost or taken off -> "without hat": {"description": "little hedgehog with curly brown
      spines and bright eyes", "removed": ["red knitted hat"]}
    a transformation -> "prince": {"description": "young prince with golden hair, blue velvet coat and
      a small gold crown", "removed": []}
    new clothes or a messy state -> "muddy": {"description": "...", "removed": []}
  A look's description is complete and positive: describe what IS there, never "no hat" or "without";
  put items that disappeared in "removed", copied word for word from the default description.
  Use {} for characters who always look the same.
- Pick exactly {n_scenes} scenes in story order, covering beginning, middle and end.
- "characters" lists the exact names of the characters visible in that scene ([] if none).
- "looks" says which non-default look each visible character has in that scene, using a look NAME
  defined in that character's "looks" (define the look there first, e.g. "pajamas"). Never write
  clothing descriptions here. Leave a character out when they have their default look. Track changes through the whole story: once a hat blows away, the
  owner is "without hat" in every later scene until they put it back on.
- "props" lists the important objects visible in that scene (at most 3) and who holds each one, or
  where it is, e.g. {"brass lantern": "Leo", "hatbox": "Mina"} or {"red hat": "floating in the pond"}.
  Use the same object names in every scene. Use {} if there are no important objects.
{page_text_rule}
- Each prompt is under 30 words and describes one concrete visual moment as a wide scene, not a
  close-up portrait: the setting first, then who is doing what, then lighting/mood. Refer to every
  character by their exact name (write "Pip", not "a hedgehog"). No dialogue or text.
- Keep every scene suitable for young children: show scary or sad moments gently
  (e.g. a shadowy forest, a worried face), never violence or injury.
"""

PAGE_TEXT_RULES = {
    "original": (
        '- "page_text" is the words printed on that page of the book: the story\'s OWN sentences for this\n'
        "  moment, copied word for word (for a long story, keep the most important sentences). About 15-40\n"
        "  words. Reading every page in order should tell the whole story."
    ),
    "simple": (
        '- "page_text" is the words printed on that page of the book, retold simply for children aged 3-6:\n'
        "  short sentences and everyday words, about 10-25 words. Reading every page in order should tell\n"
        "  the whole story."
    ),
}

REVIEW_PROMPT = """You check an illustration plan for a children's story and fix mistakes.
You get the STORY and the PLAN (JSON). Fix only real mistakes, then return the COMPLETE corrected plan
as JSON in exactly the same shape, with no commentary. Check:
1. Every character who appears in a scene's moment is listed in that scene's "characters".
2. Looks are tracked correctly: if a character's appearance changes in the story (an item lost, given
   away, taken off or put back on; new clothes; a transformation), the character has a matching entry
   in "looks", and every scene where they are in that look names it in the scene's "looks". The change
   carries forward to every later scene until the story changes it back.
3. Look descriptions describe what IS there (never "no X" or "without X"); removed items are listed in
   "removed" using the exact words from the default description.
4. Places, plants and scenery are not characters unless they talk or act.
5. Prompts use the characters' exact names and match the scene's moment.
6. Keep each scene's "page_text" as it is unless it describes a different moment than the scene.
7. Every look name used in a scene's "looks" is defined in that character's "looks"; if the story
   changes a character's clothes (e.g. into pajamas), define that look and use it.
8. "props" says who holds each important object exactly as the story does (check who carries what).
Keep the same number of scenes, the same ids and the same order."""



# ---------------------------------------------------------------- LLM calls
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # Apache 2.0, ~8 GB in 16-bit
_LOCAL = None  # (tokenizer, model), loaded on first use


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _provider() -> str:
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p:
        return p
    if _cuda_available():
        return "local"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "none"


def _local_generate(system: str, user: str, max_new_tokens: int = 1500) -> str:
    """Run an open-weight chat model locally with transformers (greedy decoding)."""
    global _LOCAL
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if _LOCAL is None:
        model_id = os.environ.get("LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
        print(f"[llm] loading {model_id} ...")
        if torch.cuda.is_available():
            # T4 (compute capability 7.5) only emulates bfloat16, which is very slow; use float16 there
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        else:
            dtype = torch.float32
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")
        model.eval()
        _LOCAL = (tok, model)

    tok, model = _LOCAL
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    return tok.decode(new_tokens, skip_special_tokens=True)


def unload_local_llm() -> None:
    """Free the local LLM's GPU memory so SDXL has room (call after planning)."""
    global _LOCAL
    if _LOCAL is None:
        return
    _LOCAL = None
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def call_llm(system: str, user: str) -> str:
    """Send one prompt to the configured LLM and return the text reply."""
    provider = _provider()
    if provider == "local":
        return _local_generate(system, user)
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""
    raise RuntimeError(f"Unknown or disabled LLM_PROVIDER: {provider!r}")


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles ``` fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM output")
    return json.loads(text[start : end + 1])


# ---------------------------------------------------------------- fallback
_STOP = {
    "The", "A", "An", "He", "She", "It", "They", "We", "I", "You", "His", "Her", "Their",
    "But", "And", "Then", "When", "There", "This", "That", "In", "On", "At", "As", "So",
    "Mr", "Mrs", "Miss", "One", "What", "Now", "If", "Oh", "Yes", "No", "For", "With",
}


def heuristic_plan(text: str, story_id: str, n_scenes: int, style: str) -> StoryPlan:
    """No-LLM fallback: guess names from capitalized words, split text evenly."""
    words = re.findall(r"\b[A-Z][a-z]{2,}\b", text)
    names = [w for w, _ in Counter(w for w in words if w not in _STOP).most_common(2)]
    characters = [Character(n, "a friendly storybook character") for n in names]

    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    sentences = [s for s in sentences if len(s.split()) > 3] or sentences
    n = max(1, min(n_scenes, len(sentences)))
    chunk = len(sentences) / n
    scenes = []
    for i in range(n):
        part = sentences[int(i * chunk) : int((i + 1) * chunk)] or sentences[-1:]
        summary = " ".join(part[:3])
        prompt = " ".join(max(part, key=len).split()[:30])
        scenes.append(Scene(id=i + 1, text=summary, prompt=prompt))
    return StoryPlan(story_id, story_id.replace("_", " ").title(), style, characters, scenes)


# ---------------------------------------------------------------- scenery filter
# Small LLMs often list places or plants as "characters" despite the prompt. Those
# would get their own reference image, so they are removed here.
_SCENERY = {
    "tree", "oak", "pine", "willow", "forest", "wood", "woods", "pond", "lake", "river", "stream",
    "sea", "ocean", "meadow", "field", "garden", "hill", "mountain", "valley", "house", "home",
    "castle", "cottage", "village", "town", "city", "road", "path", "bridge", "sky", "sun", "moon",
    "cloud", "clouds", "wind", "rain", "snow", "rock", "stone", "flower", "flowers", "bush", "grass",
    "branch", "nest", "cave", "beach", "island", "farm", "barn", "school", "well", "fountain", "tower",
    "gate", "door", "window", "wall", "fence", "hut", "palace", "kingdom", "room", "kitchen", "bed",
}


def drop_scenery_characters(plan: StoryPlan) -> StoryPlan:
    def is_scenery(c) -> bool:
        words = re.findall(r"[a-z]+", c.name.lower())
        if not (words and words[-1] in _SCENERY):  # "Oak Tree", "the Pond" -> maybe scenery
            return False
        # ...but keep it if it is described like a living character (a talking tree with a face)
        alive = re.search(r"\b(face|eyes?|smil\w*|mouth|talk\w*|arms?|legs?|friendly|wise|kind|voice)\b",
                          c.description.lower())
        return not alive

    removed = {c.name for c in plan.characters if is_scenery(c)}
    if removed:
        plan.characters = [c for c in plan.characters if c.name not in removed]
        for s in plan.scenes:
            if s.characters is not None:
                s.characters = [n for n in s.characters if n not in removed]
    return plan


# ---------------------------------------------------------------- main API
def parse_story(
    text: str,
    story_id: str,
    n_scenes: int = 6,
    style: str = DEFAULT_STYLE,
    max_words: int = 6000,
    review: bool = True,
    text_mode: str = "original",
) -> StoryPlan:
    """Turn raw story text into a StoryPlan (LLM if configured, else heuristic)."""
    text = " ".join(text.split()[:max_words])  # keep the request a sensible size
    if _provider() == "none":
        return heuristic_plan(text, story_id, n_scenes, style)

    if text_mode not in PAGE_TEXT_RULES:
        raise ValueError(f"text_mode must be one of {list(PAGE_TEXT_RULES)}")
    system = SYSTEM_PROMPT.replace("{n_scenes}", str(n_scenes)).replace(
        "{page_text_rule}", PAGE_TEXT_RULES[text_mode])
    last_err: Exception | None = None
    for _ in range(2):  # one retry if the JSON is malformed
        try:
            data = extract_json(call_llm(system, f"STORY:\n{text}"))
            data["story_id"] = story_id
            data["style"] = style
            for i, s in enumerate(data.get("scenes", []), start=1):
                s["id"] = int(s.get("id", i))
            plan = drop_scenery_characters(StoryPlan.from_dict(data))
            if plan.scenes:
                return review_plan(text, plan) if review else plan
        except Exception as e:  # noqa: BLE001 - retry on any parse/API error
            last_err = e
    raise RuntimeError(f"LLM story parsing failed: {last_err}")


def review_plan(text: str, plan: StoryPlan) -> StoryPlan:
    """Second LLM pass: re-read the story and fix the plan (missed characters, look tracking).

    Falls back to the original plan if the review is not valid JSON or changes the scene list.
    """
    original = plan.to_dict()
    try:
        reply = call_llm(REVIEW_PROMPT, f"STORY:\n{text}\n\nPLAN:\n{json.dumps(original, ensure_ascii=False)}")
        data = extract_json(reply)
        data["story_id"], data["style"] = plan.story_id, plan.style
        reviewed = drop_scenery_characters(StoryPlan.from_dict(data))
    except Exception as e:  # noqa: BLE001
        print(f"[plan] review skipped ({type(e).__name__}); using first plan")
        return plan
    if [s.id for s in reviewed.scenes] != [s.id for s in plan.scenes] or not reviewed.characters:
        print("[plan] review changed the scene list; using first plan")
        return plan
    changed = reviewed.to_dict() != original
    print(f"[plan] review {'made corrections' if changed else 'found nothing to fix'}")
    return reviewed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("story", type=Path, help="path to a .txt story")
    ap.add_argument("--n-scenes", type=int, default=6)
    ap.add_argument("--style", default=DEFAULT_STYLE)
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default data/plans/<id>.json)")
    args = ap.parse_args()

    story_id = args.story.stem
    plan = parse_story(args.story.read_text(), story_id, args.n_scenes, args.style)
    unload_local_llm()
    out = plan.save(args.out or Path("data/plans") / f"{story_id}.json")
    print(f"Saved plan with {len(plan.characters)} characters, {len(plan.scenes)} scenes -> {out}")


if __name__ == "__main__":
    main()
