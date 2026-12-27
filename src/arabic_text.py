"""Arabic text normalization helpers shared by ingestion and retrieval."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_DIACRITICS_AND_TATWEEL = re.compile(
    r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]"
)
_BIDI_CONTROLS = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_WHITESPACE = re.compile(r"\s+")
_ARABIC_CHAR = re.compile(r"[\u0600-\u06ff]")
_LATIN_ACCENT = re.compile(r"[àâçéèêëîïôûùüÿœ]")
_FRENCH_MARKERS = frozenset(
    {
        "le",
        "la",
        "les",
        "des",
        "du",
        "un",
        "une",
        "est",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "dans",
        "avec",
        "loi",
        "droit",
        "travail",
        "contrat",
        "salaire",
        "employeur",
        "salarie",
        "salarié",
        "conge",
        "congé",
        "duree",
        "durée",
        "delai",
        "délai",
        "préavis",
        "preavis",
        "licenciement",
    }
)

_RAW_ORDINALS = {
    "الأول": "1",
    "الأولى": "1",
    "الاول": "1",
    "الاولى": "1",
    "الوحيد": "1",
    "الوحيدة": "1",
    "الثاني": "2",
    "الثانية": "2",
    "الثالث": "3",
    "الثالثة": "3",
    "الرابع": "4",
    "الرابعة": "4",
    "الخامس": "5",
    "الخامسة": "5",
    "السادس": "6",
    "السادسة": "6",
    "السابع": "7",
    "السابعة": "7",
    "الثامن": "8",
    "الثامنة": "8",
    "التاسع": "9",
    "التاسعة": "9",
    "العاشر": "10",
    "العاشرة": "10",
    "الحادي عشر": "11",
    "الحادية عشرة": "11",
    "الثاني عشر": "12",
    "الثانية عشرة": "12",
    "الثالث عشر": "13",
    "الثالثة عشرة": "13",
    "الرابع عشر": "14",
    "الرابعة عشرة": "14",
    "الخامس عشر": "15",
    "الخامسة عشرة": "15",
    "السادس عشر": "16",
    "السادسة عشرة": "16",
    "السابع عشر": "17",
    "السابعة عشرة": "17",
    "الثامن عشر": "18",
    "الثامنة عشرة": "18",
    "التاسع عشر": "19",
    "التاسعة عشرة": "19",
    "العشرون": "20",
    "العشرين": "20",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic for matching only; never use it as legal source text."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DIGIT_TRANSLATION)
    text = _BIDI_CONTROLS.sub("", text)
    text = _DIACRITICS_AND_TATWEEL.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    return _WHITESPACE.sub(" ", text).strip()


_DARIJA_EXPLICIT = re.compile(
    r"(?:بالدارج[ةه]|الدارج[ةه]|داريج[ةه]|darija)", re.IGNORECASE
)
_DARIJA_MARKERS = frozenset(
    {
        "واش",
        "كيفاش",
        "شنو",
        "اشنو",
        "بغيت",
        "بغينا",
        "باغي",
        "ديال",
        "دابا",
        "دلوقتي",
        "ماشي",
        "كاين",
        "كاينة",
        "خاصني",
        "خاصك",
        "علاش",
        "فين",
        "امتى",
        "قداش",
        "شحال",
        "بزاف",
        "دير",
        "ديرو",
        "جاوبني",
        "عافاك",
        "هاد",
        "هاذ",
        "هاكذا",
        "كيما",
        "بحال",
        "غادي",
    }
)


_ORDINALS = {normalize_arabic(key): value for key, value in _RAW_ORDINALS.items()}
_ORDINAL_PATTERN = "|".join(
    r"\s+".join(re.escape(part) for part in word.split())
    for word in sorted(_ORDINALS, key=len, reverse=True)
)
_ARTICLE_VALUE_PATTERN = (
    rf"(?:[0-9]{{1,4}}(?:[-–][0-9]{{1,3}})?(?![0-9])|{_ORDINAL_PATTERN})"
)
_ARTICLE_HEADING = re.compile(
    rf"^(?P<label>المادة|الفصل)\s*(?P<value>{_ARTICLE_VALUE_PATTERN})"
    rf"(?:\s*\(?\s*(?P<repeat>(?:ال)?مكرر(?:ة)?)\s*\)?)?"
)
_ARTICLE_MENTION = re.compile(
    rf"(?:المادة|الفصل|\barticles?\b|\barts?\.)\s*"
    rf"(?:n(?:[°ºo]\.?)?\s*)?"
    rf"(?P<value>{_ARTICLE_VALUE_PATTERN})"
    rf"(?:\s*\(?\s*(?P<repeat>(?:ال)?مكرر(?:ة)?)\s*\)?)?",
    re.IGNORECASE,
)
# A wrapped cross-reference such as "المادة 5 أعلاه، على..." starts a line
# exactly like an article heading. Do not mistake it for a new article.
_CROSS_REFERENCE_TAIL = re.compile(
    r"^(?:اعلاه|ادناه|السابق|السابقة|المذكور|المذكورة|المشار|"
    r"او|ل(?=\S)|و?ما\s+يلي(?:ها|ه|هم|هما)?|"
    r"من\s+(?:هذا|هذه|ذلك|تلك|القانون|المادة|الفصل|احكام|مقتضيات))"
)


@dataclass(frozen=True, slots=True)
class ArticleHeading:
    label: str
    value: str

    @property
    def normalized_number(self) -> str:
        return f"{self.label} {self.value}"


def _normalized_value(raw_value: str, repeat: str | None) -> str:
    numeric = re.fullmatch(r"([0-9]{1,4})(?:[-–]([0-9]{1,3}))?", raw_value)
    if numeric:
        value = str(int(numeric.group(1)))
        if numeric.group(2):
            value = f"{value}-{int(numeric.group(2))}"
    else:
        value = _ORDINALS.get(raw_value, raw_value)
    return f"{value} مكرر" if repeat else value


def parse_article_heading(line: str) -> ArticleHeading | None:
    """Return the article heading at the start of a line, if any."""
    normalized = normalize_arabic(line)
    normalized = re.sub(r"^[\s#>*_\-]+", "", normalized)
    if normalized.rstrip().endswith(("؛", ";", "،", ",")):
        return None
    match = _ARTICLE_HEADING.match(normalized)
    if not match:
        return None
    remainder = normalized[match.end() :].strip(" \t:.-–—؛،")
    if not remainder and normalized.rstrip().endswith("."):
        return None
    if _CROSS_REFERENCE_TAIL.match(remainder):
        return None
    return ArticleHeading(
        label=match.group("label"),
        value=_normalized_value(match.group("value"), match.group("repeat")),
    )


def extract_article_value(text: str) -> str | None:
    """Extract a normalized article number from a user question or article label."""
    match = _ARTICLE_MENTION.search(normalize_arabic(text))
    if not match:
        return None
    return _normalized_value(match.group("value"), match.group("repeat"))


_ARTICLE_LABEL_PREFIX = re.compile(
    r"^(?:(?:الماده|المادة|الفصل|articles?|arts?\.?)\s*|n(?:[°ºo]\.?)?\s*)+",
    re.IGNORECASE,
)
_BIS_SUFFIX = re.compile(r"(?<=[0-9])\s*[-–]?\s*\bbis\b", re.IGNORECASE)
_ARTICLE_KEY = re.compile(
    r"^(?P<number>[0-9]{1,4}(?:\s*[-–]\s*[0-9]{1,3})?)"
    r"(?:\s*\(?\s*(?P<repeat>(?:ال)?مكرر(?:ة)?|bis)\s*\)?)?$",
    re.IGNORECASE,
)


def normalize_article_key(text: str | None) -> str | None:
    """Return the canonical stored article value, or None if not an article.

    Handles bare values ("363"), label-prefixed values ("المادة 363",
    "الفصل 363"), Arabic-Indic digits, the "مكرر"/"bis" suffix, and
    hyphenated subdivisions ("392-10"). Suffixes are part of the legal
    identity and are always preserved. Distinct provisions are never
    collapsed onto the same key.
    """
    if text is None:
        return None
    normalized = normalize_arabic(str(text)).strip(" \t.،؛:()[]")
    if not normalized:
        return None
    normalized = _BIS_SUFFIX.sub(" مكرر", normalized)
    extracted = extract_article_value(normalized)
    if extracted:
        return extracted
    normalized = _ARTICLE_LABEL_PREFIX.sub("", normalized).strip()
    match = _ARTICLE_KEY.fullmatch(normalized)
    if not match:
        return None
    number = re.sub(r"\s*[-–]\s*", "-", match.group("number"))
    whole, _, part = number.partition("-")
    number = str(int(whole)) + (f"-{int(part)}" if part else "")
    return f"{number} مكرر" if match.group("repeat") else number


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_CHAR.search(text))


def detect_darija(text: str) -> bool:
    """Return True when the Arabic-script question is explicitly Darija."""
    normalized = normalize_arabic(text)
    if _DARIJA_EXPLICIT.search(normalized):
        return True
    words = set(re.findall(r"[\u0600-\u06ff]+", normalized))
    return len(words & _DARIJA_MARKERS) >= 2


def detect_language(text: str) -> str:
    """Return one of ar, fr, en for the supported query languages."""
    if contains_arabic(text):
        return "ar"
    lowered = text.casefold()
    if _LATIN_ACCENT.search(lowered):
        return "fr"
    words = set(re.findall(r"[a-zà-ÿ]+", lowered))
    return "fr" if words & _FRENCH_MARKERS else "en"
