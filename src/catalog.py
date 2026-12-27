"""Catalog of the official Moroccan laws indexed by the pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.arabic_text import normalize_arabic


@dataclass(frozen=True, slots=True)
class LawInfo:
    law_name_ar: str
    law_name_fr: str | None = None
    aliases: tuple[str, ...] = ()


LAW_CATALOG: tuple[LawInfo, ...] = (
    LawInfo(
        law_name_ar="مدونة الشغل",
        law_name_fr="Code du Travail",
        aliases=("code_travail", "65.99", "65-99"),
    ),
    LawInfo(
        law_name_ar="مدونة التجارة",
        law_name_fr="Code de Commerce",
        aliases=("code commerce", "code du commerce", "15.95", "15-95"),
    ),
    LawInfo(
        law_name_ar=(
            "القانون رقم 09.08 المتعلق بحماية الأشخاص الذاتيين "
            "تجاه معالجة المعطيات ذات الطابع الشخصي"
        ),
        law_name_fr=(
            "Loi n° 09-08 relative à la protection des personnes physiques "
            "à l'égard du traitement des données à caractère personnel"
        ),
        aliases=(
            "09-08",
            "protection des données",
            "données personnelles",
            "المعطيات ذات الطابع الشخصي",
            "حماية الأشخاص الذاتيين",
        ),
    ),
    LawInfo(
        law_name_ar=(
            "القانون رقم 103.12 المتعلق بمؤسسات الائتمان "
            "والهيئات المعتبرة في حكمها"
        ),
        law_name_fr=(
            "Loi bancaire n° 103-12 relative aux établissements de crédit "
            "et organismes assimilés"
        ),
        aliases=("loi bancaire", "bancaire", "103.12", "103-12", "مؤسسات الائتمان"),
    ),
    LawInfo(
        law_name_ar="القانون رقم 55.19 المتعلق بتبسيط المساطر والإجراءات الإدارية",
        law_name_fr=(
            "Loi n° 55-19 relative à la simplification des procédures "
            "et des formalités administratives"
        ),
        aliases=(
            "55.19",
            "55-19",
            "تبسيط المساطر",
            "simplification des procédures",
            "formalités administratives",
        ),
    ),
)

_PUNCTUATION = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_SPACES = re.compile(r"\s+")


def _match_key(value: str) -> str:
    text = normalize_arabic(value).casefold().replace("_", " ")
    text = _PUNCTUATION.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def _law_aliases(law: LawInfo) -> tuple[str, ...]:
    names = (law.law_name_ar, law.law_name_fr or "", *law.aliases)
    return tuple(key for name in names if (key := _match_key(name)))


def find_law(value: str | None) -> LawInfo | None:
    """Resolve a law name, question, or blob filename to a catalog entry."""
    if not value:
        return None
    needle = _match_key(value)
    if not needle:
        return None

    for law in LAW_CATALOG:
        if needle in _law_aliases(law):
            return law

    for law in LAW_CATALOG:
        if any(alias in needle for alias in _law_aliases(law)):
            return law
    return None


def resolve_law(source_file: str) -> LawInfo:
    """Resolve an official catalog law from a source filename."""
    law = find_law(Path(source_file).stem)
    if law is None:
        raise ValueError(
            f"No catalog law matched '{source_file}'. Add it to LAW_CATALOG "
            "before ingesting so official-source metadata stays accurate."
        )
    return law


def available_laws_text() -> str:
    return "\n".join(
        f"- {law.law_name_ar}" + (f" / {law.law_name_fr}" if law.law_name_fr else "")
        for law in LAW_CATALOG
    )
