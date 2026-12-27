"""Azure Blob Storage loader for the official Arabic PDFs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from azure.storage.blob import BlobServiceClient

from src.config import Settings, secret_value

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BlobInfo:
    name: str
    size: int


class BlobLoader:
    def __init__(self, settings: Settings) -> None:
        connection_string = secret_value(settings.azure_storage_connection_string)
        if not connection_string:
            raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is not configured.")
        service = BlobServiceClient.from_connection_string(connection_string)
        self._container = service.get_container_client(
            settings.azure_storage_container_name
        )

    def list_pdfs(self, *, name_contains: str | None = None) -> list[BlobInfo]:
        needle = name_contains.casefold() if name_contains else None
        blobs = [
            BlobInfo(name=blob.name, size=blob.size or 0)
            for blob in self._container.list_blobs()
            if blob.name.casefold().endswith(".pdf")
            and (needle is None or needle in blob.name.casefold())
        ]
        return sorted(blobs, key=lambda blob: blob.name)

    def download(
        self,
        blob_name: str,
        destination_dir: Path,
        *,
        overwrite: bool = False,
        expected_size: int | None = None,
    ) -> Path:
        destination_dir.mkdir(parents=True, exist_ok=True)
        target = destination_dir / Path(blob_name).name
        if target.exists() and target.stat().st_size > 0 and not overwrite:
            cached_size = target.stat().st_size
            if not expected_size or cached_size == expected_size:
                logger.info("Using cached blob download: %s", target.name)
                return target
            logger.warning(
                "Cached download size mismatch for %s (%d != %d); downloading again.",
                target.name,
                cached_size,
                expected_size,
            )

        payload = self._container.download_blob(blob_name).readall()
        if expected_size and len(payload) != expected_size:
            raise RuntimeError(
                f"Incomplete download for {blob_name}: "
                f"{len(payload)} bytes instead of {expected_size}."
            )
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(target)
        logger.info("Downloaded %s (%.1f MB)", blob_name, len(payload) / 1_048_576)
        return target
