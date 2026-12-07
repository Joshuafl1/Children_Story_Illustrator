"""Shared data format passed from the story parser to the image generator.

A story "plan" is a JSON file shaped like:

    {
      "story_id": "gift_of_the_magi",
      "title": "The Gift of the Magi",
      "style": "watercolor storybook illustration, soft light",
      "characters": [{"name": "Della", "description": "young woman with long brown hair, ..."}],
      "scenes": [{"id": 1, "text": "...", "prompt": "Della counts coins at a small table"}]
    }

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Look:
    """An alternative appearance of a character, e.g. Pip "without hat" or the frog as "prince"."""
    description: str                                    # full positive visual description in this look
    removed: list[str] = field(default_factory=list)    # items from the default look that are gone
    # True for looks made on the fly from a scene's clothing text (e.g. "purple pajamas with stars"):
    # the description only covers what changed, so the reference is made by EDITING the default one.
    edit_only: bool = False


@dataclass
class Character:
    name: str
    description: str  # default look: short visual description
    looks: dict[str, Look] = field(default_factory=dict)  # other looks, by name


@dataclass
class Scene:
    id: int
    text: str    # the passage from the story this scene illustrates
    prompt: str  # image prompt; refers to characters by name
    characters: list[str] | None = None  # names visible in this scene; None = not specified (older plans)
    looks: dict[str, str] | None = None  # character name -> look name ("default" or absent = default look)
    page_text: str | None = None  # words printed on this page of the book (None = use `text`)
    # Important objects in the scene -> who holds them or where they are, e.g.
    # {"brass lantern": "Leo", "hatbox": "Mina"}. Used to stop duplicated or swapped objects.
    props: dict[str, str] | None = None
    # Older plan format: items a character doesn't have in this scene, e.g. {"Pip": ["red knitted hat"]}.
    without: dict[str, list[str]] | None = None


def _str_list(v) -> list[str]:
    v = v if isinstance(v, list) else ([v] if v else [])
    return [str(i).strip() for i in v if str(i).strip()]


def _parse_character(c: dict) -> Character:
    looks = {}
    for name, lk in (c.get("looks") or {}).items():
        if isinstance(lk, str):
            lk = {"description": lk}
        if isinstance(lk, dict) and str(lk.get("description", "")).strip():
            looks[str(name).strip()] = Look(str(lk["description"]).strip(), _str_list(lk.get("removed")))
    return Character(name=str(c["name"]).strip(), description=str(c.get("description", "")).strip(), looks=looks)


def _parse_scene(s: dict) -> Scene:
    looks = s.get("looks")
    without = s.get("without")
    return Scene(
        id=int(s["id"]),
        text=s.get("text", ""),
        prompt=s.get("prompt", ""),
        characters=None if s.get("characters") is None else [str(n) for n in s["characters"]],
        looks={str(k): str(v) for k, v in looks.items() if str(v).strip()} if isinstance(looks, dict) else None,
        page_text=str(s["page_text"]).strip() if s.get("page_text") else None,
        props={str(k).strip(): str(v).strip() for k, v in s["props"].items() if str(k).strip()}
        if isinstance(s.get("props"), dict) else None,
        without={str(k): _str_list(v) for k, v in without.items() if v} if isinstance(without, dict) else None,
    )


def _words(text: str) -> set[str]:
    stop = {"with", "and", "the", "his", "her", "their", "wearing", "wears", "has", "a", "an", "of", "in"}
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in stop}


def _restates(text: str, description: str) -> bool:
    """True if most content words of `text` already appear in the character's default description."""
    w = _words(text)
    return bool(w) and len(w & _words(description)) / len(w) >= 0.6


def scene_look(scene: Scene, c: Character) -> tuple[str, Look] | None:
    """The non-default look this character has in this scene, if any.

    Reads scene.looks (current format) or scene.without (older format, converted to a look).
    Look names are matched case-insensitively; unknown names are ignored.
    """
    for name, look_name in (scene.looks or {}).items():
        if name.strip().lower() != c.name.lower():
            continue
        key = look_name.strip().lower()
        if key in ("default", "normal", "usual", ""):
            return None
        for ln, lk in c.looks.items():
            if ln.strip().lower() == key:
                return ln, lk
        # Small LLMs sometimes write clothing text instead of a look name. If it just restates the
        # default look, use the default; if it describes something new (e.g. "purple pajamas with
        # stars"), make an edit-only look from it so the character can still change clothes.
        if _restates(look_name, c.description):
            return None
        return look_name.strip(), Look(look_name.strip(), [], edit_only=True)
    for name, items in (scene.without or {}).items():  # older plans
        if name.strip().lower() == c.name.lower() and items:
            items = sorted({i.lower() for i in items})
            desc = c.description
            for it in items:  # drop "with a red knitted hat" etc. from the default description
                desc = re.sub(rf"(,?\s*(with|wearing|and)\s+)?(a|an|his|her|their|the)?\s*{re.escape(it)}",
                              "", desc, flags=re.I)
            desc = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", desc)).strip(" ,")
            return "without " + " and ".join(items), Look(desc or c.description, items)
    return None


@dataclass
class StoryPlan:
    story_id: str
    title: str
    style: str
    characters: list[Character] = field(default_factory=list)
    scenes: list[Scene] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StoryPlan":
        return cls(
            story_id=d["story_id"],
            title=d.get("title", d["story_id"]),
            style=d.get("style", ""),
            characters=[_parse_character(c) for c in d.get("characters", []) if c.get("name")],
            scenes=[_parse_scene(s) for s in d.get("scenes", [])],
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "StoryPlan":
        return cls.from_dict(json.loads(Path(path).read_text()))
