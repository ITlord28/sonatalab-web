"""Merge bundled l2_knowledge.json, instruments_culture.json, bilingual enrichment, and sample clips."""

from __future__ import annotations

import json
from functools import lru_cache

from ..config import (
    CLASSES,
    CULTURE_KNOWLEDGE_PATH,
    ENRICHMENT_PATH,
    L2_KNOWLEDGE_PATH,
    SAMPLES_DIR,
)
from ..schemas import InstrumentProfile, LocalizedList, LocalizedText, SampleClip, SourceCitation

MAX_SAMPLES_PER_CLASS = 6


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if item.strip() and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def list_class_samples(cls_id: str, limit: int = MAX_SAMPLES_PER_CLASS) -> list[SampleClip]:
    folder = SAMPLES_DIR / cls_id
    if not folder.is_dir():
        return []
    files = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        return []
    if len(files) <= limit:
        chosen = files
    else:
        step = max(1, len(files) // limit)
        chosen = [files[i] for i in range(0, len(files), step)][:limit]
    return [
        SampleClip(filename=name, url=f"/api/samples/{cls_id}/{name}", duration_s=3.0)
        for name in chosen
    ]


@lru_cache(maxsize=1)
def load_instrument_profiles() -> dict[str, InstrumentProfile]:
    l2_raw = json.loads(L2_KNOWLEDGE_PATH.read_text(encoding="utf-8")) if L2_KNOWLEDGE_PATH.is_file() else {}
    cult_raw = (
        json.loads(CULTURE_KNOWLEDGE_PATH.read_text(encoding="utf-8"))
        if CULTURE_KNOWLEDGE_PATH.is_file()
        else {}
    )
    enrich_raw = json.loads(ENRICHMENT_PATH.read_text(encoding="utf-8"))

    profiles: dict[str, InstrumentProfile] = {}
    for cls_id in CLASSES:
        l2 = l2_raw.get(cls_id, {})
        cult = cult_raw.get(cls_id, {})
        enr = enrich_raw[cls_id]

        vi_origin = cult.get("cultural_origin") or l2.get("origin") or enr["origin_en"]
        vi_community = cult.get("ethnicity") or l2.get("community") or enr["community_en"]
        if l2.get("community") and cls_id in ("dan_nhi", "dan_tranh", "dan_ty_ba", "sao_truc"):
            vi_community = f"{vi_community}. {l2['community']}"

        vi_contexts = _dedupe(list(cult.get("genres_and_contexts", [])) + list(l2.get("contexts", [])))
        vi_techniques = _dedupe(list(cult.get("playing_techniques", [])))
        vi_works = _dedupe(list(cult.get("famous_songs", [])) + list(l2.get("works", [])))

        sources = [
            SourceCitation(title=s.get("title", ""), url=s.get("url"))
            for s in l2.get("sources", [])
            if s.get("title")
        ]

        quick_guide = {k: LocalizedText(vi=v["vi"], en=v["en"]) for k, v in enr["quick_guide"].items()}

        profiles[cls_id] = InstrumentProfile(
            id=cls_id,
            name=LocalizedText(**enr["name"]),
            alternative_names=list(cult.get("alternative_names", [])),
            region_group=enr["region_group"],
            family=enr["family"],
            play_mode=enr["play_mode"],
            pitch_band=(int(enr["pitch_band"][0]), int(enr["pitch_band"][1])),
            pitch_range_label=enr["pitch_range_label"],
            image_url=f"/images/instruments/{cls_id}.jpg",
            image_credit=enr["image_credit"],
            quick_guide=quick_guide,
            origin=LocalizedText(vi=vi_origin, en=enr["origin_en"]),
            community=LocalizedText(vi=vi_community, en=enr["community_en"]),
            contexts=LocalizedList(vi=vi_contexts, en=enr["contexts_en"]),
            techniques=LocalizedList(vi=vi_techniques, en=enr["techniques_en"]),
            famous_works=LocalizedList(vi=vi_works, en=enr["works_en"]),
            artists=list(cult.get("prominent_artists", [])),
            sources=sources,
            samples=list_class_samples(cls_id),
        )

    return profiles
