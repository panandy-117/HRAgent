"""Corpus ingestion for the Employee HR Policy Manual (PDF).

The manual is one PDF made of ten numbered policies ("1. PTO Policy" ... "10. Workplace Conduct").
Each numbered policy is treated as a *policy document* (doc_id HRM-01 ... HRM-10), and each bold
lead-in paragraph inside it ("Accrual cap.", "Work location.") is a *section* and one retrieval chunk.

Structure is read from the PDF itself, not hard-coded:
  - policy headings  = serif 16.5pt lines "N. Title"
  - section labels   = semibold lead-in at the start of a paragraph
  - tables           = pdfplumber table detection; a table that continues across a page break
                       (header row repeated) is merged, and a table is attached to the paragraph it follows
  - page numbers     = kept on every chunk so citations can say "p.3"

Table rows are rendered as "Header: value | Header: value" so a chunk is self-describing; every cell
value is still a verbatim substring of the PDF text, which is what the quote validator checks.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pdfplumber

DEFAULT_PDF = Path(os.environ.get("POLICY_PDF", Path(__file__).resolve().parent.parent / "data" / "Employee_HR_Policy_Manual.pdf"))

# Our own grouping (the PDF has none); used only for the optional category filter.
CATEGORY_BY_POLICY = {
    1: "Time off", 2: "Time off", 9: "Time off",
    3: "Work arrangements", 8: "Work arrangements",
    4: "Finance",
    5: "Benefits",
    6: "Security", 10: "Conduct",
    7: "Onboarding",
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # e.g. "HRM-03#work-location"
    doc_id: str        # policy id, e.g. "HRM-03"
    title: str         # policy title, e.g. "Remote Work"
    section: str       # lead-in label, e.g. "Work location" ("Overview" for the opening paragraph)
    category: str      # derived grouping, usable as a filter
    as_of: str         # manual date (ISO)
    page_start: int
    page_end: int
    text: str

    @property
    def pages(self) -> str:
        return f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"

    @property
    def label(self) -> str:
        return f"{self.doc_id} {self.title} › {self.section} ({self.pages})"

    @property
    def cite(self) -> str:
        return f"{self.doc_id} › {self.section}, {self.pages}"


# ------------------------------------------------------------------------------ parsing

def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _join(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out and not out.endswith("-"):
            out += " "
        out += ln
    return out


def _in_bbox(c: dict, boxes: list) -> bool:
    cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
    return any(b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1 for b in boxes)


def _elements(pdf) -> list[dict]:
    """Flatten the PDF into ordered elements: heading / title / byline / para / table."""
    els: list[dict] = []
    for pno, page in enumerate(pdf.pages, 1):
        # Real tables here have >= 2 columns; a 1-column "table" is a page border/decoration (page 10 has
        # one spanning the whole page), and treating it as a table would swallow the page's text.
        tables = [t for t in page.find_tables() if len(t.extract()[0]) >= 2]
        boxes = [t.bbox for t in tables]
        body = page.filter(lambda o: o.get("object_type") != "char" or not _in_bbox(o, boxes))
        for ln in body.extract_text_lines(return_chars=True):
            text = ln["text"].strip()
            if not text or re.fullmatch(r"\d+\s*/\s*\d+", text):      # page footer "3 / 10"
                continue
            chars = ln["chars"]
            size = round(chars[0]["size"], 1)
            if size >= 24:
                els.append(dict(kind="title", page=pno, top=ln["top"], text=text))
            elif size >= 16:
                m = re.match(r"(\d+)\.\s+(.+)", text)
                if m:
                    els.append(dict(kind="heading", page=pno, top=ln["top"], num=int(m[1]), text=m[2].strip()))
            elif size <= 10.6 and not els[-1:] == []:
                els.append(dict(kind="byline", page=pno, top=ln["top"], text=text))
            else:
                # Bold lead-in = the run of semibold characters (spaces may be regular weight) at line start.
                # pdfplumber chars carry no space characters, so align the line text (which has them)
                # with the non-space chars one-to-one to find where the semibold run ends.
                glyphs = [c for c in chars if not c["text"].isspace()]
                lead, last_pos, j = "", -1, 0
                if len(glyphs) == len(re.sub(r"\s", "", text)) and "Semibold" in glyphs[0]["fontname"]:
                    for pos, ch in enumerate(text):
                        if ch.isspace():
                            continue
                        if "Semibold" not in glyphs[j]["fontname"]:
                            break
                        last_pos = pos
                        j += 1
                    lead, text = text[: last_pos + 1].strip(), text[last_pos + 1:].strip()
                els.append(dict(kind="line", page=pno, top=ln["top"], text=text, lead=lead))
        for t in tables:
            rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t.extract()]
            rows = [r for r in rows if any(r)]
            if rows:
                els.append(dict(kind="table", page=pno, top=t.bbox[1], rows=rows))
    els.sort(key=lambda e: (e["page"], e["top"]))
    return els


def _render_table(rows: list[list[str]]) -> str:
    header, body = rows[0], rows[1:]
    return "\n".join(" | ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in body)


def parse_manual(path: Path = DEFAULT_PDF) -> list[Chunk]:
    with pdfplumber.open(str(path)) as pdf:
        els = _elements(pdf)

    as_of = ""
    blocks: list[dict] = []            # {num, title, label, lines, tables, p0, p1}
    cur: Optional[dict] = None
    section: Optional[tuple[int, str]] = None

    def new_block(label: str, page: int) -> dict:
        b = dict(num=section[0], title=section[1], label=label, lines=[], tables=[], p0=page, p1=page)
        blocks.append(b)
        return b

    prev_table: Optional[dict] = None
    for e in els:
        k = e["kind"]
        if k == "byline":
            m = re.search(r"[A-Z][a-z]{2} \d{1,2}, \d{4}", e["text"])
            if m and not as_of:
                as_of = datetime.strptime(m[0], "%b %d, %Y").date().isoformat()
        elif k == "heading":
            section, cur, prev_table = (e["num"], e["text"]), None, None
        elif section is None:
            continue
        elif k == "line":
            prev_table = None
            if e["lead"] or cur is None:
                label = e["lead"].rstrip(".").strip() or "Overview"
                cur = new_block(label, e["page"])
                if e["text"]:
                    cur["lines"].append(e["text"])
            else:
                cur["lines"].append(e["text"])
            cur["p1"] = e["page"]
        elif k == "table":
            if cur is None:
                cur = new_block("Overview", e["page"])
            if prev_table is not None and prev_table["rows"][0] == e["rows"][0]:
                prev_table["rows"].extend(e["rows"][1:])          # continuation across a page break
            else:
                t = dict(rows=[list(r) for r in e["rows"]])
                cur["tables"].append(t)
                prev_table = t
            cur["p1"] = e["page"]

    chunks, seen = [], {}
    for b in blocks:
        doc_id = f"HRM-{b['num']:02d}"
        parts = [_join(b["lines"])] if b["lines"] else []
        for t in b["tables"]:
            parts.append(_render_table(t["rows"]))
        text = "\n".join(p for p in parts if p)
        if not text:
            continue
        cid = f"{doc_id}#{_slug(b['label'])}"
        seen[cid] = seen.get(cid, 0) + 1
        if seen[cid] > 1:
            cid += f"-{seen[cid]}"
        chunks.append(Chunk(cid, doc_id, b["title"], b["label"], CATEGORY_BY_POLICY.get(b["num"], "Other"),
                            as_of, b["p0"], b["p1"], text))
    return chunks


_CACHE: dict[str, list[Chunk]] = {}


def load_chunks(path: Optional[Path] = None) -> list[Chunk]:
    p = str(path or DEFAULT_PDF)
    if p not in _CACHE:
        _CACHE[p] = parse_manual(Path(p))
    return list(_CACHE[p])


if __name__ == "__main__":      # python -m policy_rag.corpus  -> dump the parsed chunks
    for c in load_chunks():
        print(f"\n### {c.chunk_id}  [{c.category}] {c.label}  ({len(c.text.split())} words)\n{c.text}")
