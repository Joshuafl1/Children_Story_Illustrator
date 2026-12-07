"""Best-of-N selection: score candidate images for a scene and keep the best one.

Score = W_TEXT * (CLIP text-image cosine with the scene's story text)
      + W_IDENTITY * (mean CLIP image-image cosine with the in-scene characters' references)

The first term rewards showing the right story moment; the second rewards keeping
the characters' look. Scenes with no characters use the text term only.

IMPORTANT for fair evaluation: selection uses CLIP ViT-B/32, while evaluate.py
scores with CLIP ViT-L/14 and DINOv2. Using different models keeps the selection
from directly optimizing the evaluation metrics (some correlation remains and is
noted in the README).

AI attribution: this file was generated with Claude (Anthropic) and reviewed by
the project team. See ATTRIBUTION.md.
"""

from __future__ import annotations

SELECT_CLIP = "openai/clip-vit-base-patch32"
W_TEXT = 2.0      # CLIP text-image cosines are small (~0.2-0.35), so weight them up
W_IDENTITY = 0.75  # image-image cosines are larger (~0.5-0.9); kept below text so the story moment
                   # wins over "anything that looks like the character" (e.g. a hat with spines)


def _features(x):
    """transformers versions differ: get_*_features may return a tensor or an output object."""
    if hasattr(x, "pooler_output") and not hasattr(x, "shape"):
        return x.pooler_output
    return x


class CandidateSelector:
    def __init__(self, model_id: str = SELECT_CLIP) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)

    def _norm(self, x):
        return x / x.norm(dim=-1, keepdim=True)

    def _image_emb(self, images):
        with self.torch.no_grad():
            inp = self.proc(images=images, return_tensors="pt").to(self.device)
            return self._norm(_features(self.model.get_image_features(**inp)))

    def _text_emb(self, text: str):
        with self.torch.no_grad():
            inp = self.proc(text=[text], return_tensors="pt", padding=True, truncation=True,
                            max_length=77).to(self.device)
            return self._norm(_features(self.model.get_text_features(**inp)))

    def text_similarity(self, image, text: str) -> float:
        """CLIP cosine between one image and a short text (e.g. "red knitted hat")."""
        return float((self._image_emb([image]) @ self._text_emb(text).T).squeeze())

    def image_similarity(self, a, b) -> float:
        """CLIP cosine between two images."""
        e = self._image_emb([a, b])
        return float(e[0] @ e[1])

    def score(self, candidates, text: str, references) -> list[dict]:
        """Score each candidate PIL image. references: list of PIL images (may be empty)."""
        cand = self._image_emb(candidates)
        text_sim = (cand @ self._text_emb(text).T).squeeze(-1)  # (N,)
        if references:
            ref = self._image_emb(references)
            id_sim = (cand @ ref.T).mean(dim=-1)  # mean over characters
        else:
            id_sim = self.torch.zeros_like(text_sim)
        total = W_TEXT * text_sim + (W_IDENTITY * id_sim if references else 0)
        return [
            {"text": float(t), "identity": float(i) if references else None, "total": float(s)}
            for t, i, s in zip(text_sim, id_sim, total)
        ]
