"""Local, authorization-gated ingestion for research books and papers."""
from __future__ import annotations

import hashlib
import html
from dataclasses import dataclass
from html.parser import HTMLParser
import json
import posixpath
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

SUPPORTED = {".pdf", ".epub", ".txt"}
HEADING = re.compile(r"(?im)^\s*(?:#{1,3}\s+.+|chapter\s+[\wIVX-]+.*|第[一二三四五六七八九十百\d]+章.*|part\s+[\wIVX-]+.*)\s*$")
FACTOR_TERMS = (
    "momentum", "reversal", "mean reversion", "volatility", "volume", "relative strength",
    "moving average", "breakout", "carry", "value", "quality", "beta", "drawdown", "liquidity",
    "ic", "rank ic", "rsi", "macd", "vwap", "恐惧贪婪", "动量", "反转", "均值回归", "波动率",
    "成交量", "相对强度", "均线", "突破", "价值", "质量", "贝塔", "回撤", "流动性", "主力资金",
)
RULE_TERMS = ("entry", "exit", "stop loss", "buy when", "sell when", "above", "below", "cross", "进场", "出场", "止损", "买入", "卖出", "突破", "跌破")
FORMULA_RE = re.compile(r"(?:=|≈|∑|∏|\bE\[|\bVar\(|\bCov\(|\\frac\{|\\sum|β\s*=|σ\s*=)")


class AuthorizationError(ValueError):
    pass


class UnsupportedDocument(ValueError):
    pass


class ParserUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceUnit:
    unit_ref: str
    chapter: str
    page: int | None
    text: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def load_metadata(path: Path) -> dict:
    sidecar = metadata_path(path)
    if not sidecar.is_file():
        raise AuthorizationError(f"authorization sidecar missing: {sidecar.name}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("authorized_for_private_research") is not True:
        raise AuthorizationError("explicit private-research authorization is required")
    if metadata.get("rights_basis") not in {"owned_or_licensed", "open_access_license", "public_domain", "written_permission"}:
        raise AuthorizationError("rights_basis must identify a permitted use")
    if not metadata.get("title") or not isinstance(metadata.get("authors"), list) or not metadata.get("rights_reference"):
        raise ValueError("metadata requires title, authors and a rights_reference")
    return metadata


def _text_units(text: str, source: str) -> list[SourceUnit]:
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    matches = list(HEADING.finditer(text))
    units: list[SourceUnit] = []
    if not matches:
        body = text.strip()
        if body:
            units.append(SourceUnit("document", "Unsectioned", None, body))
        return units
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            units.append(SourceUnit(f"section-{i + 1:04d}", match.group(0).strip().lstrip("# "), None, body))
    preface = text[:matches[0].start()].strip()
    if preface:
        units.insert(0, SourceUnit("preface", "Preface", None, preface))
    return units


class _HtmlText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data):
        value = data.strip()
        if value:
            self.parts.append(value)


def _pdf_units(path: Path) -> list[SourceUnit]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ParserUnavailable("PDF support requires the pypdf package") from exc
    reader = PdfReader(str(path), strict=False)
    output = []
    chapter = "Unsectioned"
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        headings = [line.strip().lstrip("# ") for line in text.splitlines() if HEADING.fullmatch(line)]
        if headings:
            chapter = headings[-1]
        if text.strip():
            output.append(SourceUnit(f"page-{page_number:05d}", chapter, page_number, text.strip()))
    return output


def _epub_units(path: Path) -> list[SourceUnit]:
    with zipfile.ZipFile(path) as book:
        container = ET.fromstring(book.read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile")
        if rootfile is None or not rootfile.attrib.get("full-path"):
            raise ValueError("EPUB package document was not found")
        opf_path = rootfile.attrib["full-path"]
        opf = ET.fromstring(book.read(opf_path))
        folder = Path(opf_path).parent.as_posix()
        if folder == ".":
            folder = ""
        manifest = {x.attrib["id"]: x.attrib["href"] for x in opf.findall(".//{*}manifest/{*}item") if "id" in x.attrib and "href" in x.attrib}
        output = []
        for chapter_number, itemref in enumerate(opf.findall(".//{*}spine/{*}itemref"), 1):
            href = manifest.get(itemref.attrib.get("idref", ""))
            if not href:
                continue
            member = posixpath.normpath(posixpath.join(folder, href))
            if member.startswith("../") or member.startswith("/"):
                raise ValueError("EPUB chapter path escapes the archive")
            parser = _HtmlText()
            parser.feed(book.read(member).decode("utf-8", errors="replace"))
            text = "\n".join(parser.parts).strip()
            if not text:
                continue
            lines = text.splitlines()
            chapter = lines[0][:200] if lines else f"Chapter {chapter_number}"
            output.append(SourceUnit(f"spine-{chapter_number:04d}", chapter, None, text))
        return output


def extract_units(path: Path) -> list[SourceUnit]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(f"unsupported document type: {suffix}")
    if suffix == ".pdf":
        return _pdf_units(path)
    if suffix == ".epub":
        return _epub_units(path)
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "gb18030"):
        try:
            return _text_units(raw.decode(encoding), path.name)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"unable to decode {path.name}")


def identify_candidates(unit: SourceUnit) -> list[dict]:
    """Conservative local keyword extraction; candidates require human review."""
    text = unit.text
    lowered = text.casefold()
    kinds = []
    factors = [term for term in FACTOR_TERMS if term.casefold() in lowered]
    if factors:
        kinds.append(("factor", factors))
    # Retain short equation-like lines in the private index for a researcher to
    # verify; never treat them as source claims or publish them in the shared index.
    formulas = list(dict.fromkeys(line.strip()[:180] for line in text.splitlines()
                                  if FORMULA_RE.search(line) and len(line.strip()) <= 180))
    if formulas:
        kinds.append(("formula", formulas))
    if any(term.casefold() in lowered for term in RULE_TERMS):
        kinds.append(("trading_rule", factors[:3]))
    output = []
    for kind, found in kinds:
        label = ", ".join(found[:5]) if found else "formula or rule pattern"
        output.append({
            "kind": kind,
            "candidate": label,
            "statement": f"Research whether {label} contains incremental out-of-sample information; this is an automatically generated research prompt, not a claim attributed to the source.",
            "unit_ref": unit.unit_ref,
            "chapter": unit.chapter,
            "page": unit.page,
            "review_status": "needs_human_review",
            "hypothesis": {"signal_definition": None, "entry": None, "exit": None, "stop": None,
                           "universe": None, "horizon": None, "status": "needs_researcher_completion"},
            "evidence_excerpt": text[:500],
        })
    return output

