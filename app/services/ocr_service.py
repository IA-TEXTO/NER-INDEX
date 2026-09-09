# betindex/app/services/ocr_service.py

from pathlib import Path

import re
import unicodedata

import numpy as np
from PIL import Image

from pdf2image import convert_from_path
from paddleocr import PaddleOCR


class OCRService:

    def __init__(self):

        self.ocr = PaddleOCR(
            lang="pt",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device="gpu",
        )

    def extract_text(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(file_path)

        if path.suffix.lower() == ".pdf":

            pages = convert_from_path(
                str(path),
                dpi=180,
            )

        elif path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".tif",
            ".tiff",
        }:

            pages = [
                Image.open(path).convert("RGB")
            ]

        else:

            raise ValueError(
                f"Formato não suportado: {path.suffix}"
            )

        texts = []

        for page in pages:

            text = self._ocr_page(page)

            if text:
                texts.append(
                    self.clean_text(text)
                )

        return "\n\n".join(
            x for x in texts if x
        ).strip()

    def _ocr_page(self, image):

        # PaddleOCR não aceita PIL.Image diretamente.
        # Converte para numpy.ndarray RGB contíguo.
        if isinstance(image, Image.Image):

            image = np.asarray(
                image.convert("RGB")
            )

        image = np.ascontiguousarray(
            image
        )

        lines = []

        for res in self.ocr.predict(image):

            data = getattr(
                res,
                "json",
                None,
            )

            data = (
                data()
                if callable(data)
                else data
            )

            if not isinstance(data, dict):
                continue

            p = data.get(
                "res",
                data,
            )

            if not isinstance(p, dict):
                continue

            texts = p.get(
                "rec_texts",
                [],
            )

            scores = p.get(
                "rec_scores",
                [],
            )

            polys = p.get(
                "rec_polys",
                [],
            )

            for i, text in enumerate(texts):

                text = str(text).strip()

                if not text:
                    continue

                try:

                    score = (
                        float(scores[i])
                        if i < len(scores)
                        else 1.0
                    )

                except Exception:

                    score = 1.0

                y = 0

                if i < len(polys):

                    try:

                        y = min(
                            float(q[1])
                            for q in polys[i]
                        )

                    except Exception:

                        pass

                lines.append(
                    (
                        y,
                        text,
                        score,
                    )
                )

        lines.sort(
            key=lambda x: x[0]
        )

        return "\n".join(
            x[1]
            for x in lines
        )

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