"""Small, editable terminology mapping grounded in the indexed corpus.

The mapping is intentionally conservative: it only adds Arabic statutory
terms that actually occur in the five indexed laws. It is not a translation
layer and it never replaces the user's wording. The runtime switch
``RAG_ENABLE_TERMINOLOGY_MAPPING`` controls whether retrieval uses it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.arabic_text import normalize_arabic


@dataclass(frozen=True, slots=True)
class TerminologyEntry:
    """One concept expressed as source-language triggers and Arabic terms."""

    concept: str
    triggers: tuple[str, ...]
    arabic_terms: tuple[str, ...]


# Edit this table to add corpus-grounded synonyms. Keep entries narrow: broad
# triggers (for example "droit" or "contrat") add noise rather than recall.
TERMINOLOGY: tuple[TerminologyEntry, ...] = (
    TerminologyEntry(
        concept="wage",
        triggers=("salaire", "rémunération", "remuneration", "paie", "wage", "salary"),
        arabic_terms=("الأجر",),
    ),
    TerminologyEntry(
        concept="notice_period",
        triggers=("préavis", "preavis", "notice period", "notice"),
        arabic_terms=("أجل الإخطار",),
    ),
    TerminologyEntry(
        concept="dismissal",
        triggers=("licenciement", "renvoi", "dismissal", "dismissed", "fired"),
        arabic_terms=("الفصل من الشغل",),
    ),
    TerminologyEntry(
        concept="trial_period",
        triggers=("période d'essai", "periode d'essai", "période dessai", "probation"),
        arabic_terms=("فترة الاختبار",),
    ),
    TerminologyEntry(
        concept="annual_leave",
        triggers=("congé annuel", "conge annuel", "congés payés", "conges payes", "annual leave"),
        arabic_terms=("العطلة السنوية",),
    ),
    TerminologyEntry(
        concept="overtime",
        triggers=("heures supplémentaires", "heures supplementaires", "overtime"),
        arabic_terms=("الساعات الإضافية",),
    ),
    TerminologyEntry(
        concept="weekly_rest",
        triggers=("repos hebdomadaire", "weekly rest", "day off"),
        arabic_terms=("الراحة الأسبوعية",),
    ),
    TerminologyEntry(
        concept="maternity_leave",
        triggers=("congé de maternité", "conge de maternite", "maternity leave"),
        arabic_terms=("إجازة الولادة",),
    ),
    TerminologyEntry(
        concept="commercial_lease",
        triggers=("bail commercial", "commercial lease", "lease"),
        arabic_terms=("الكراء التجاري",),
    ),
    TerminologyEntry(
        concept="business_assets",
        triggers=("fonds de commerce", "goodwill", "business assets"),
        arabic_terms=("الصل التجاري",),
    ),
    TerminologyEntry(
        concept="cheque",
        triggers=("chèque", "cheque", "check"),
        arabic_terms=("الشيك",),
    ),
    TerminologyEntry(
        concept="bill_of_exchange",
        triggers=("lettre de change", "bill of exchange", "draft"),
        arabic_terms=("الكمبيالة",),
    ),
    TerminologyEntry(
        concept="payment_default",
        triggers=("cessation de paiement", "cessation des paiements", "insolvency"),
        arabic_terms=("التوقف عن الدفع",),
    ),
    TerminologyEntry(
        concept="banking_secrecy",
        triggers=("secret bancaire", "secret professionnel", "banking secrecy", "bank secrecy"),
        arabic_terms=("السر المهني",),
    ),
    TerminologyEntry(
        concept="credit_institution",
        triggers=("établissement de crédit", "etablissement de credit", "credit institution", "bank"),
        arabic_terms=("مؤسسة ائتمان",),
    ),
    TerminologyEntry(
        concept="accreditation",
        triggers=("agrément", "agrement", "accreditation", "licence", "license"),
        arabic_terms=("الاعتماد",),
    ),
    TerminologyEntry(
        concept="personal_data",
        triggers=("données personnelles", "donnees personnelles", "personal data", "data protection"),
        arabic_terms=("المعطيات ذات الطابع الشخصي",),
    ),
    TerminologyEntry(
        concept="consent",
        triggers=("consentement", "consent"),
        arabic_terms=("الرضى",),
    ),
    TerminologyEntry(
        concept="administrative_silence",
        triggers=("silence de l'administration", "silence de ladministration", "tacit approval", "implicit approval"),
        arabic_terms=("سكوت الإدارة",),
    ),
    TerminologyEntry(
        concept="administrative_decision",
        triggers=("décision administrative", "decision administrative", "administrative decision"),
        arabic_terms=("القرار الإداري",),
    ),
    TerminologyEntry(
        concept="appeal",
        triggers=("recours", "appeal", "challenge"),
        arabic_terms=("الطعن",),
    ),
    TerminologyEntry(
        concept="deadline",
        triggers=("délai", "delai", "deadline", "time limit"),
        arabic_terms=("الأجل",),
    ),
)

_LATIN_BOUNDARY_TEMPLATE = r"(?<![a-z0-9]){term}(?![a-z0-9])"


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )


def _has_arabic(text: str) -> bool:
    return any("\u0600" <= character <= "\u06ff" for character in text)


def _matches(folded_query: str, term: str) -> bool:
    folded_term = _fold(term)
    if not folded_term:
        return False
    if _has_arabic(folded_term):
        return _fold(normalize_arabic(folded_term)) in folded_query
    pattern = _LATIN_BOUNDARY_TEMPLATE.format(term=re.escape(folded_term))
    return re.search(pattern, folded_query) is not None


def expand_query_terminology(query: str) -> tuple[str, list[str]]:
    """Append corpus-grounded Arabic synonyms for detected concepts.

    Returns the original query unchanged plus an empty list when nothing
    matches. Duplicate synonyms and synonyms already present in the query are
    never appended. This function has no side effects and makes no LLM calls.
    """
    folded_query = _fold(query)
    added: list[str] = []
    for entry in TERMINOLOGY:
        if not any(_matches(folded_query, trigger) for trigger in entry.triggers):
            continue
        for term in entry.arabic_terms:
            normalized_term = normalize_arabic(term)
            if normalized_term and normalized_term not in normalize_arabic(query):
                if term not in added:
                    added.append(term)
    if not added:
        return query, []

    def bare(term: str) -> str:
        normalized = normalize_arabic(term).replace(" ", "")
        return normalized[2:] if normalized.startswith("ال") else normalized

    # Prefer a specific statutory phrase over a generic term it contains, for
    # example "أجل الإخطار" over "الأجل".
    pruned = [
        term
        for term in added
        if not any(
            bare(term) != bare(other) and bare(term) in bare(other)
            for other in added
        )
    ]
    return f"{query} {' '.join(pruned)}", pruned
