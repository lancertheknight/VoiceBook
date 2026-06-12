"""
Phase 3: Book Ingestion

Parses EPUB or PDF books into a list of chapter text strings,
then chunks each chapter into short segments safe for XTTS v2.

INTERVIEW CONNECTION — why chunking matters:
  XTTS v2 can only handle short text at a time (~250 chars).
  Breaking a large input into fixed-size windows is the classic
  "sliding window" pattern from coding interviews.
  It also appears in real systems: pagination, streaming pipelines,
  database batch jobs. Once you understand why we chunk here,
  those interview problems will feel intuitive.

WHY separate ingest.py from synthesize.py:
  Separation of concerns. ingest.py knows about books and text.
  synthesize.py knows about audio. Neither needs to know about the other.
  This makes both easier to test and change independently.
"""

import re
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import pdfplumber
import nltk

# Download the sentence tokenizer model on first run.
# nltk stores it in ~/nltk_data — a one-time download.
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize


def extract_epub_chapters(path: str) -> list[str]:
    """
    Parse an EPUB file into a list of chapter text strings.

    WHY BeautifulSoup: EPUB files are ZIP archives containing HTML files.
    We use BeautifulSoup to strip the HTML tags and get plain text.
    This is the same pattern you'd use to scrape a web page.
    """
    book = epub.read_epub(path)
    chapters = []
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            soup = BeautifulSoup(item.get_content(), "html.parser")
            text = soup.get_text(separator=" ", strip=True)
            if len(text) > 100:  # skip nav/toc pages that are mostly empty
                chapters.append(_clean_text(text))
    return chapters


def extract_pdf_text(path: str) -> list[str]:
    """
    Parse a PDF into a list of page text strings.

    Note: PDFs don't have a built-in "chapter" concept, so each page
    becomes one entry. You may want to merge pages manually later.
    """
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(_clean_text(text))
    return pages


def _clean_text(text: str) -> str:
    """
    Remove common artifacts from extracted book text.

    WHY: Raw EPUB/PDF text often contains:
      - Multiple spaces (collapsed here to one)
      - Stray page numbers or headers
      - Unicode smart quotes (fine to keep, but normalize dashes)
    This is a light pass — heavier cleaning can be added if needed.
    """
    text = re.sub(r"\s+", " ", text)       # collapse whitespace
    text = re.sub(r"\s*\n\s*", " ", text)  # flatten newlines
    return text.strip()


def chunk_text(text: str, max_chars: int = 250) -> list[str]:
    """
    Split text into chunks of at most max_chars characters.

    Strategy: tokenize into sentences first, then greedily pack sentences
    into chunks without exceeding the limit.

    WHY sentences, not arbitrary character splits:
      Splitting mid-sentence sounds unnatural in audio. We want complete
      thoughts per synthesis call.

    WHY max_chars=250:
      XTTS v2 quality degrades on very long inputs. 250 chars ≈ 2–3 sentences,
      which is a comfortable size for one inference call.

    INTERVIEW CONNECTION:
      This is the bin-packing variant of the sliding window problem.
      A common interview question asks you to split an array into subarrays
      of bounded size — this is that, but for strings.
    """
    sentences = sent_tokenize(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) < max_chars:
            current += (" " if current else "") + sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


def load_book(path: str) -> list[str]:
    """
    Auto-detect format and return a list of chapter/page text strings.
    """
    if path.endswith(".epub"):
        return extract_epub_chapters(path)
    elif path.endswith(".pdf"):
        return extract_pdf_text(path)
    else:
        raise ValueError(f"Unsupported format: {path}. Use .epub or .pdf")
