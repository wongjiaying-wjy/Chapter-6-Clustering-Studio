"""Bounded document inputs and spreadsheet-safe exports."""
import io
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse, urljoin

import pandas as pd
import requests

MAX_BYTES = 15 * 1024 * 1024


def read_table(content, name):
    if len(content) > MAX_BYTES:
        raise ValueError("Files must be smaller than 15 MB.")
    suffix = Path(name).suffix.lower()
    if suffix == ".xlsx":
        with pd.ExcelFile(io.BytesIO(content), engine="openpyxl") as book:
            frame = pd.read_excel(book, sheet_name=0, nrows=20001)
    elif suffix == ".csv":
        for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
            try:
                frame = pd.read_csv(io.BytesIO(content), encoding=encoding, sep=None,
                                    engine="python", nrows=20001)
                break
            except UnicodeError:
                continue
        else:
            raise ValueError("Cannot decode this CSV. Export it as UTF-8.")
    else:
        raise ValueError("Choose a CSV or XLSX file.")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The file has no data rows.")
    if len(frame) > 20000:
        raise ValueError("The file exceeds the 20,000 row workspace limit.")
    frame.columns = [str(c) for c in frame.columns]
    return frame


def validate_public_url(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a public HTTPS CSV URL without embedded credentials.")
    if parsed.port not in (None, 443):
        raise ValueError("Use the standard HTTPS port (443).")
    addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("Local and private network URLs cannot be loaded.")


def load_public_csv(url):
    """Reject private destinations at each redirect; retain infrastructure egress controls."""
    with requests.Session() as session:
        for _ in range(4):
            validate_public_url(url)
            with session.get(url, timeout=(5, 20), stream=True, allow_redirects=False) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers.get("Location", ""))
                    continue
                response.raise_for_status()
                data = bytearray()
                for block in response.iter_content(65536):
                    data.extend(block)
                    if len(data) > MAX_BYTES:
                        raise ValueError("Remote CSV exceeds 15 MB.")
                return read_table(bytes(data), "remote.csv")
    raise ValueError("Too many redirects. Use a direct CSV link.")


def pdf_pages(content, name="document.pdf"):
    if len(content) > MAX_BYTES:
        raise ValueError("Files must be smaller than 15 MB.")
    import pdfplumber
    rows = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        if len(pdf.pages) > 150:
            raise ValueError("Upload a PDF with no more than 150 pages.")
        for number, page in enumerate(pdf.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                rows.append({"source": name, "page": number, "text": text})
    if not rows:
        raise ValueError("No readable text was found. Scanned PDFs need OCR first.")
    return rows


def split_text(text, mode="Paragraphs", size=800):
    import re
    if mode == "Lines":
        values = [line.strip() for line in text.splitlines() if line.strip()]
    elif mode == "Paragraphs":
        values = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(values) < 2:
            values = [" ".join(text.split())[i:i+size] for i in range(0, len(" ".join(text.split())), size)]
    else:
        text = " ".join(text.split())
        values = [text[i:i+size] for i in range(0, len(text), size)]
    return pd.DataFrame({"text": values})


def safe_spreadsheet(frame):
    result = frame.copy()
    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value
    for col in result.columns:
        if result[col].dtype == object or pd.api.types.is_string_dtype(result[col]):
            result[col] = result[col].map(safe)
    result.columns = [safe(str(c)) for c in result.columns]
    return result


def csv_bytes(frame):
    return safe_spreadsheet(frame).to_csv(index=False).encode("utf-8-sig")


def excel_bytes(frame):
    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        safe_spreadsheet(frame).to_excel(writer, index=False, sheet_name="Results")
    return stream.getvalue()
