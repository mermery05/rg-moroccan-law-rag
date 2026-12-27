"""Arabic PDF extraction through Azure AI Document Intelligence."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import (
    AnalyzeDocumentRequest,
    DocumentContentFormat,
)
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import (
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)
from pypdf import PdfReader, PdfWriter

from src.config import Settings, secret_value
from src.ingestion.heading_repair import repair_article_headings

logger = logging.getLogger(__name__)

MODEL_ID = "prebuilt-layout"
_MAX_ANALYZE_ATTEMPTS = 5
_PAGE_BREAK = re.compile(r"<!--\s*PageBreak\s*-->", re.IGNORECASE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FIGURE_TAG = re.compile(r"</?figure[^>]*>", re.IGNORECASE)
_MARKDOWN_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_DOMAIN_LINE = re.compile(
    r"(?im)^\s*(?:https?://|www\.)?"
    r"[a-z0-9][a-z0-9.-]*\.[a-z0-9-]+\.[a-z]{1,3}\s*$"
)
_MANY_NEWLINES = re.compile(r"\n{3,}")
_TABLE_TAG = re.compile(
    r"</?(?:table|thead|tbody|tfoot|tr|td|th|br)\b[^>]*>",
    re.IGNORECASE,
)
_PAGE_MARKER_TOKEN = "[[PDF_PAGE:"


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    source_file: str
    content: str
    pages: int
    tables: int
    model_id: str
    parsed_at: str


class ArabicDocumentParser:
    def __init__(
        self,
        settings: Settings,
        *,
        cache_dir: Path | None = None,
        client: DocumentIntelligenceClient | None = None,
    ) -> None:
        self._settings = settings
        self._cache_dir = cache_dir or settings.extracted_dir
        self._client = client

    def _get_client(self) -> DocumentIntelligenceClient:
        if self._client is not None:
            return self._client
        key = secret_value(self._settings.azure_di_key)
        if not key:
            raise RuntimeError("AZURE_DI_KEY is not configured.")
        self._client = DocumentIntelligenceClient(
            endpoint=self._settings.azure_di_endpoint,
            credential=AzureKeyCredential(key),
            timeout=120,
        )
        return self._client

    def _cache_path(self, source_file: str) -> Path:
        safe = re.sub(r"[^\w\u0600-\u06ff.-]+", "_", Path(source_file).stem)[:80]
        digest = hashlib.sha1(source_file.encode("utf-8")).hexdigest()[:8]
        return self._cache_dir / f"{safe}-{digest}.json"

    def parse_file(
        self,
        pdf_path: Path,
        source_file: str,
        *,
        force: bool = False,
    ) -> ParsedDocument:
        page_count = self._page_count(pdf_path)
        cache_path = self._cache_path(source_file)
        if cache_path.exists() and not force:
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                document = ParsedDocument(**payload)
                if document.pages != page_count:
                    raise ValueError(
                        f"cached page count {document.pages} != {page_count}"
                    )
                if document.model_id != MODEL_ID:
                    raise ValueError(
                        f"cached model {document.model_id} != {MODEL_ID}"
                    )
                document = replace(
                    document,
                    content=self._strip_table_markup(
                        repair_article_headings(
                            self._clean_content(document.content),
                            pdf_path,
                        )
                    ),
                )
                if _PAGE_MARKER_TOKEN not in document.content:
                    raise ValueError("cached content has no PDF page markers")
                logger.info(
                    "Using cached Document Intelligence output for %s (%d pages).",
                    source_file,
                    document.pages,
                )
                return document
            except (OSError, TypeError, ValueError):
                logger.warning("Ignoring stale or invalid parse cache: %s", cache_path)

        pdf_bytes = pdf_path.read_bytes()
        reader = PdfReader(BytesIO(pdf_bytes))
        content_parts: list[str] = []
        table_count = 0
        batch_size = self._settings.azure_di_max_pages_per_request

        for batch_index, start in enumerate(
            range(1, page_count + 1, batch_size)
        ):
            if batch_index and self._settings.azure_di_request_interval_seconds:
                time.sleep(self._settings.azure_di_request_interval_seconds)
            end = min(start + batch_size - 1, page_count)
            page_range = self._page_range(1, end - start + 1)
            batch_bytes = self._extract_pages(reader, start, end)
            result = self._analyze(batch_bytes, page_range)
            cleaned = self._clean_content(result.content or "", first_page=start)
            if cleaned:
                content_parts.append(cleaned)
            table_count += len(result.tables or [])
            logger.debug(
                "Document Intelligence processed pages %s of %s.",
                page_range,
                source_file,
            )

        content = "\n\n".join(content_parts).strip()
        if not content:
            raise RuntimeError(f"Document Intelligence returned no text for {source_file}.")
        content = self._strip_table_markup(repair_article_headings(content, pdf_path))

        document = ParsedDocument(
            source_file=source_file,
            content=content,
            pages=page_count,
            tables=table_count,
            model_id=MODEL_ID,
            parsed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(asdict(document), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(cache_path)
        logger.info(
            "Parsed %s with %s: %d pages, %d tables.",
            source_file,
            MODEL_ID,
            document.pages,
            document.tables,
        )
        return document

    @staticmethod
    def _page_range(start: int, end: int) -> str:
        return str(start) if start == end else f"{start}-{end}"

    @staticmethod
    def _extract_pages(reader: PdfReader, start: int, end: int) -> bytes:
        writer = PdfWriter()
        for page in reader.pages[start - 1 : end]:
            writer.add_page(page)
        buffer = BytesIO()
        writer.write(buffer)
        return buffer.getvalue()

    def _analyze(self, pdf_bytes: bytes, page_range: str):
        for attempt in range(1, _MAX_ANALYZE_ATTEMPTS + 1):
            try:
                return self._get_client().begin_analyze_document(
                    MODEL_ID,
                    body=AnalyzeDocumentRequest(bytes_source=pdf_bytes),
                    output_content_format=DocumentContentFormat.MARKDOWN,
                    pages=page_range,
                    locale=self._settings.azure_di_locale,
                ).result()
            except HttpResponseError as exc:
                status = exc.status_code
                retryable = status == 429 or (status is not None and status >= 500)
                if not retryable or attempt == _MAX_ANALYZE_ATTEMPTS:
                    raise
                delay = self._retry_after_seconds(exc) or min(30, 2**attempt)
                logger.warning(
                    "Document Intelligence returned %s for pages %s "
                    "(attempt %d/%d); retrying in %ss.",
                    status,
                    page_range,
                    attempt,
                    _MAX_ANALYZE_ATTEMPTS,
                    delay,
                )
                time.sleep(delay)
            except (ServiceRequestError, ServiceResponseError) as exc:
                if attempt == _MAX_ANALYZE_ATTEMPTS:
                    raise
                delay = min(30, 2**attempt)
                logger.warning(
                    "Document Intelligence network error for pages %s "
                    "(attempt %d/%d, %s); retrying in %ss.",
                    page_range,
                    attempt,
                    _MAX_ANALYZE_ATTEMPTS,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError("Document Intelligence request retries were exhausted.")

    @staticmethod
    def _retry_after_seconds(exc: HttpResponseError) -> float | None:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        raw = headers.get("Retry-After") if headers else None
        try:
            return max(0.0, float(raw)) if raw is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _page_count(pdf_path: Path) -> int:
        with pdf_path.open("rb") as handle:
            reader = PdfReader(handle)
            count = len(reader.pages)
        if count == 0:
            raise RuntimeError(f"PDF has no pages: {pdf_path.name}")
        return count

    @staticmethod
    def _clean_content(content: str, *, first_page: int | None = None) -> str:
        if first_page is not None:
            page = first_page

            def mark_page(_: re.Match[str]) -> str:
                nonlocal page
                page += 1
                return f"\n\n[[PDF_PAGE:{page}]]\n\n"

            content = _PAGE_BREAK.sub(mark_page, content)
            content = f"[[PDF_PAGE:{first_page}]]\n\n{content}"
        else:
            content = _PAGE_BREAK.sub("\n\n", content)
        content = _HTML_COMMENT.sub("", content)
        content = _FIGURE_TAG.sub("", content)
        content = _MARKDOWN_ESCAPE.sub(r"\1", content)
        content = _DOMAIN_LINE.sub("", content)
        return _MANY_NEWLINES.sub("\n\n", content).strip()

    @staticmethod
    def _strip_table_markup(content: str) -> str:
        content = _TABLE_TAG.sub("\n", content)
        return _MANY_NEWLINES.sub("\n\n", content).strip()
