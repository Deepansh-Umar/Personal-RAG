"""Read a job description from an uploaded file: PDF, Word (.docx), text, Markdown, LaTeX or HTML."""

from __future__ import annotations

import html
import io
import re
import zipfile

SUPPORTED = ["pdf", "docx", "txt", "md", "markdown", "tex", "html", "htm", "rtf"]


class JDImportError(ValueError):
    """The file could not be read as a job description."""


def _tidy(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:                      # pypdf raises many types on broken files
        raise JDImportError(f"could not read this PDF ({e.__class__.__name__})") from e


def _docx(data: bytes) -> str:
    """Paragraph text from word/document.xml; no extra dependency needed."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    except (zipfile.BadZipFile, KeyError) as e:
        raise JDImportError("this is not a valid .docx file (old .doc files are not supported)") from e
    xml = re.sub(r"<w:tab/>", "\t", xml)
    xml = re.sub(r"<w:br[^>]*/>", "\n", xml)
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        paras.append("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S)))
    return html.unescape("\n".join(paras))


def _html(text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</(p|div|li|h[1-6]|tr)>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


def _tex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)                       # comments
    text = re.sub(r"\\item\s*", "- ", text)
    text = re.sub(r"\\(?:textbf|textit|emph|underline|section\*?|subsection\*?|href\{[^}]*\})\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    return text.replace("{", "").replace("}", "")


def _rtf(text: str) -> str:
    text = re.sub(r"\\par[d]?", "\n", text)
    text = re.sub(r"\\'[0-9a-f]{2}", "", text)
    text = re.sub(r"\\[a-z]+-?\d* ?", "", text)
    return text.replace("{", "").replace("}", "")


def extract_text(filename: str, data: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        text = _pdf(data)
    elif ext == "docx":
        text = _docx(data)
    elif ext in SUPPORTED:
        raw = data.decode("utf-8", errors="replace")
        text = {"html": _html, "htm": _html, "tex": _tex, "rtf": _rtf}.get(ext, lambda s: s)(raw)
    else:
        raise JDImportError(f".{ext or '?'} files are not supported; use one of: {', '.join(SUPPORTED)}")
    text = _tidy(text)
    if len(text) < 30:
        raise JDImportError("no readable text found (a scanned PDF needs OCR first)")
    return text
