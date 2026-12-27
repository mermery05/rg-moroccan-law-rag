"""Validated lightweight legal document-tree representation.

This module adapts existing preprocessed text and structural candidates; it does
not run a second heading detector or implement recursive chunking.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.local_pdf_extractor import CanonicalPdfDocument
from src.ingestion.structural_validator import StructuralCandidate, validate_structure
from src.ingestion.text_preprocessor import preprocess_document


class LegalTreeNode(BaseModel):
    node_id: str
    node_type: str
    canonical_level: str | None = None
    article_number: str | None = None
    original_text: str
    normalized_text: str
    page_start: int
    page_end: int
    source_start: int | None = None
    source_end: int | None = None
    source_lines: tuple[int, ...] = ()
    parent_node_id: str | None = None
    child_node_ids: list[str] = Field(default_factory=list)
    provision_scope: str = "main"
    amending_law: str | None = None
    amending_article: str | None = None
    target_law: str | None = None
    target_article: str | None = None
    scope_evidence: tuple[str, ...] = ()
    validation_status: str
    evidence: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LegalDocumentTree(BaseModel):
    source_file: str
    pdf_sha256: str
    extraction_method: str
    root_node_id: str
    nodes: list[LegalTreeNode]
    page_count: int
    extraction_warnings: list[str] = Field(default_factory=list)
    profile_version: str
    preprocessing_version: str
    validated_at: str


def _stable_node_id(source_file: str, candidate_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_file}|{candidate_id}"))


def _fallback_profile(source_file: str, content_hash: str) -> DocumentProfile:
    return DocumentProfile(
        document_type="law",
        language="unknown",
        hierarchy_levels=[],
        article_heading_patterns=[{
            "pattern_name": "label-first",
            "description": "Label-first Arabic or French article heading",
            "format_style": "label_first",
            "examples": [{"page": 1, "example": "المادة 1"}],
            "status": "hypothesis",
        }],
        paragraph_and_list_patterns=[],
        front_matter_patterns=[],
        annex_patterns=[],
        repeated_artifacts=[],
        special_cases_and_uncertainties=["Profile not supplied; article styles only, hierarchy unprofiled."],
        source_file=source_file,
        content_hash=content_hash,
        sample_pages_used=[1],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _candidate_evidence(candidate: StructuralCandidate) -> list[str]:
    evidence = [f"reason:{reason}" for reason in candidate.reasons]
    if candidate.source_lines:
        evidence.append("source_lines:" + ",".join(str(n) for n in candidate.source_lines))
    if candidate.original_char_start is not None:
        evidence.append(f"original_char:{candidate.original_char_start}-{candidate.original_char_end}")
    evidence.extend(f"scope_evidence:{item}" for item in candidate.scope_evidence)
    return evidence


def _candidate_sequence(candidate: StructuralCandidate) -> int:
    """Recover document order from the validator's monotonic candidate IDs."""
    suffix = candidate.candidate_id.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def build_legal_document_tree(
    extracted: CanonicalPdfDocument,
    *,
    profile: DocumentProfile | None = None,
) -> LegalDocumentTree:
    """Build a deterministic tree from existing preprocessing and validation logic."""
    preprocessed = preprocess_document(extracted.text, source_file=extracted.source_file)
    if profile is None:
        raise ValueError("A document profile is required; generic fallback profiles are not allowed.")
    resolved_profile = profile
    report = validate_structure(preprocessed, resolved_profile)

    root_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{extracted.source_file}|document_root"))
    nodes: list[LegalTreeNode] = [LegalTreeNode(
        node_id=root_id,
        node_type="document_root",
        canonical_level="document_root",
        original_text="",
        normalized_text="",
        page_start=1,
        page_end=extracted.page_count,
        source_start=0,
        source_end=len(extracted.text),
        source_lines=(),
        parent_node_id=None,
        child_node_ids=[],
        provision_scope="main",
        validation_status="confirmed",
        evidence=["document_root"],
        warnings=[],
    )]

    # Validation groups candidates by status; rebuild document order so a
    # confirmed article can always resolve an uncertain parent heading that
    # appeared earlier in the source.
    candidates = sorted(
        list(report.confirmed) + list(report.uncertain) + list(report.rejected),
        key=_candidate_sequence,
    )
    candidate_to_node: dict[str, str] = {}

    for candidate in candidates:
        node_id = _stable_node_id(extracted.source_file, candidate.candidate_id)
        candidate_to_node[candidate.candidate_id] = node_id

        parent_id = root_id
        if candidate.parent_id and candidate.parent_id in candidate_to_node:
            parent_id = candidate_to_node[candidate.parent_id]

        warnings: list[str] = []
        if candidate.status == "uncertain":
            warnings.append("Uncertain structural candidate; original text retained.")
        if candidate.status == "rejected":
            warnings.append("Rejected structural candidate; retained for audit only.")

        nodes.append(LegalTreeNode(
            node_id=node_id,
            node_type=candidate.kind,
            canonical_level=candidate.level if candidate.kind == "hierarchy_heading" else None,
            article_number=candidate.article_number,
            original_text=candidate.original_text,
            normalized_text=candidate.normalized_text,
            page_start=candidate.page,
            page_end=candidate.page,
            source_start=candidate.original_char_start,
            source_end=candidate.original_char_end,
            source_lines=candidate.source_lines,
            parent_node_id=parent_id,
            child_node_ids=[],
            provision_scope=candidate.provision_scope,
            amending_law=candidate.amending_law,
            amending_article=candidate.amending_article,
            target_law=candidate.target_law,
            target_article=candidate.target_article,
            scope_evidence=candidate.scope_evidence,
            validation_status=candidate.status,
            evidence=_candidate_evidence(candidate),
            warnings=warnings,
        ))

    by_id = {node.node_id: node for node in nodes}
    for node in nodes:
        if node.parent_node_id:
            parent = by_id.get(node.parent_node_id)
            if parent is not None and node.node_id not in parent.child_node_ids:
                parent.child_node_ids.append(node.node_id)

    # A multi-page article must expose its full page span in the tree, not just
    # the page carrying its heading. Aggregate child spans bottom-up so article
    # and hierarchy nodes reflect every continuation paragraph they contain.
    def _aggregate_spans(node: LegalTreeNode) -> None:
        for child_id in node.child_node_ids:
            child = by_id.get(child_id)
            if child is None:
                continue
            _aggregate_spans(child)
            node.page_start = min(node.page_start, child.page_start)
            node.page_end = max(node.page_end, child.page_end)
            # Source offsets are page-relative: preserve the heading start and
            # take the final continuation end in document order.
            if child.source_start is not None and node.source_start is None:
                node.source_start = child.source_start
            if child.source_end is not None:
                node.source_end = child.source_end

    root_node = by_id.get(root_id)
    if root_node is not None:
        _aggregate_spans(root_node)

    issue_warnings = [
        f"{issue.kind}:{issue.severity}:page={issue.page}:{issue.message}"
        for issue in report.issues
    ]

    return LegalDocumentTree(
        source_file=extracted.source_file,
        pdf_sha256=extracted.pdf_sha256,
        extraction_method=extracted.extraction_method,
        root_node_id=root_id,
        nodes=nodes,
        page_count=extracted.page_count,
        extraction_warnings=list(extracted.warnings) + issue_warnings,
        profile_version=report.profile_version,
        preprocessing_version=report.preprocessing_version,
        validated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
