# betindex/app/services/ocr_service.py

import re
import unicodedata
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from PIL import Image, ImageSequence

from app.core.config import settings


class OCRService:
    """Extract OCR through the dedicated OCR GPU API.

    PaddleOCR and the local BERT NER both need CUDA.  They load incompatible
    CUDA binary stacks when they share this process, so OCR is intentionally
    executed by the dedicated service.  The indexer still receives one cleaned
    continuous text in exactly the same way as before.
    """

    SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}

    def __init__(self, *, provider: str | None = None, api_url: str | None = None, timeout: float | None = None):
        self.provider = (provider or settings.ocr_provider).strip().lower()
        self.api_url = (api_url or settings.ocr_api_url).rstrip("/")
        self.timeout = timeout if timeout is not None else settings.ocr_timeout_seconds
        if self.provider != "remote-api":
            raise ValueError("OCR_PROVIDER deve ser 'remote-api'.")

    def extract_text(self, file_path: str) -> str:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(file_path)

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            raise ValueError(f"Formato não suportado: {path.suffix}")

        with ExitStack() as stack:
            upload_path = path
            upload_name = path.name
            if suffix != ".pdf":
                # The dedicated endpoint accepts PDF. Convert the original
                # image locally without OCR so PNG/JPEG/WEBP/TIFF uploads keep
                # their documented support; multi-page TIFFs remain multi-page.
                with Image.open(path) as source:
                    pages = [page.convert("RGB") for page in ImageSequence.Iterator(source)]
                if not pages:
                    return ""
                temporary = stack.enter_context(NamedTemporaryFile(suffix=".pdf"))
                pages[0].save(temporary.name, "PDF", save_all=True, append_images=pages[1:])
                upload_path = Path(temporary.name)
                upload_name = f"{path.stem}.pdf"

            handle = stack.enter_context(upload_path.open("rb"))
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.api_url}/ocr/pdf",
                        files={"arquivo": (upload_name, handle, "application/pdf")},
                    )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise RuntimeError(f"OCR remoto indisponível: {exc}") from exc

        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("OCR remoto retornou uma resposta inválida.")
        return self.clean_text(str(payload.get("texto") or ""))

    @staticmethod
    def clean_text(text):

        text = unicodedata.normalize(
            "NFC",
            text or "",
        )

        text = text.replace(
            "\u00ad",
            "",
        )

        text = text.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

        text = re.sub(
            r"[ \t]+",
            " ",
            text,
        )

        text = re.sub(
            r" *\n *",
            "\n",
            text,
        )

        text = re.sub(
            r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])-\n(?=[A-Za-zÀ-ÖØ-öø-ÿ])",
            "",
            text,
        )

        lines = []

        for line in text.split("\n"):

            line = line.strip()

            if not line:
                continue

            line = re.sub(
                r"\s+([,.;:!?%)\]}])",
                r"\1",
                line,
            )

            line = re.sub(
                r"([(\[{])\s+",
                r"\1",
                line,
            )

            line = re.sub(
                r"([A-Za-zÀ-ÖØ-öø-ÿ])\1{4,}",
                r"\1\1\1",
                line,
            )

            lines.append(line)

        text = "\n".join(lines)

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text,
        )

        return text.strip()
