"""Optional pluggable VLM enricher contract for `learning_center.parser` (default OFF).

Only consumes `EpisodeRecord` items flagged with `needs_vlm_review == True`, capped by `max_items`,
and degrades gracefully on missing credentials, network errors, or timeouts.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

from learning_center.loader import SessionBundle
from learning_center.parser.schema import EpisodeKind, EpisodeRecord

logger = logging.getLogger("learning_center.parser.vlm_enricher")

DEFAULT_MAX_VLM_ITEMS = 50


@dataclass(frozen=True)
class VLMEnrichment:
    note: str
    refined_title: Optional[str] = None
    refined_kind: Optional[EpisodeKind] = None


class VLMEnricher(Protocol):
    def enrich(self, episode: EpisodeRecord, images: List[Path]) -> Optional[VLMEnrichment]: ...


class AnthropicVLMEnricher:
    """Optional Anthropic Claude VLM enricher (requires `ANTHROPIC_API_KEY`)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
        timeout_s: float = 25.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        self.model = model
        self.timeout_s = timeout_s
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout_s)
        return self._client

    def enrich(self, episode: EpisodeRecord, images: List[Path]) -> Optional[VLMEnrichment]:
        if not self.available or not images:
            return None
        content: List[dict] = []
        for img_path in images[:2]:
            if not img_path.is_file():
                continue
            ext = img_path.suffix.lower().lstrip(".")
            media_type = "image/webp" if ext == "webp" else "image/png"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": b64},
                }
            )
        if not content:
            return None

        prompt = (
            "You are analyzing a Fantasy Westward Journey (梦幻西游) gameplay screenshot segment.\n"
            f"Current auto-parsed episode: kind={episode.kind}, title={episode.title}, "
            f"quest={episode.active_quest}.\n"
            'Respond ONLY with JSON: {"note": "<1 sentence Chinese summary>", "refined_title": "<short Chinese title or null>"}'
        )
        content.append({"type": "text", "text": prompt})

        try:
            client = self._get_client()
            resp = client.messages.create(
                model=self.model,
                max_tokens=256,
                messages=[{"role": "user", "content": content}],
            )
            raw_text = "".join(getattr(block, "text", "") for block in resp.content).strip()
            data = json.loads(raw_text)
            note = str(data.get("note") or "").strip()
            if not note:
                return None
            refined_title = data.get("refined_title")
            return VLMEnrichment(
                note=note,
                refined_title=str(refined_title).strip() if refined_title else None,
            )
        except Exception as exc:
            logger.warning("VLM enrich failed for %s (graceful fallback): %s", episode.episode_id, exc)
            return None


def apply_vlm_enrichment(
    bundle: SessionBundle,
    episodes: List[EpisodeRecord],
    enricher: Optional[VLMEnricher],
    *,
    max_items: int = DEFAULT_MAX_VLM_ITEMS,
) -> int:
    """Enrich at most `max_items` flagged episodes in-place; never raises on VLM failure."""
    if enricher is None or max_items <= 0:
        return 0

    enriched_count = 0
    for ep in episodes:
        if not ep.needs_vlm_review:
            continue
        if enriched_count >= max_items:
            break
        resolved_images: List[Path] = []
        for rel in ep.evidence_frames:
            try:
                p = bundle.resolve_asset(rel)
            except ValueError:
                p = None
            if p is not None:
                resolved_images.append(p)
        if not resolved_images:
            continue
        try:
            result = enricher.enrich(ep, resolved_images)
        except Exception as exc:
            logger.warning("VLM enricher raised for %s (graceful fallback): %s", ep.episode_id, exc)
            continue
        if result is None:
            continue
        ep.vlm_note = result.note
        if result.refined_title:
            ep.title = result.refined_title
        if result.refined_kind is not None:
            ep.kind = result.refined_kind
        ep.needs_vlm_review = False
        enriched_count += 1

    return enriched_count
