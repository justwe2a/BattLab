#!/usr/bin/env python3
"""Archive project references without starting models, services, or experiments.

Inputs: manifest.csv (preserved original), kb/reference_sources.json (additions).
Outputs: kb/raw, kb/engineering, kb/metadata, kb/text, kb/catalog.json, kb/CATALOG.md.
Existing files are validated and reused. Use --only ID ... for targeted retries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "kb"


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts = []
        self.metadata = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta":
            key = attrs.get("name", attrs.get("property", ""))
            if key and attrs.get("content"):
                self.metadata.setdefault(key, []).append(attrs["content"])
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip += 1
        if tag in {"p", "div", "li", "br", "h1", "h2", "h3", "tr", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"} and self.skip:
            self.skip -= 1
        if tag in {"p", "div", "li", "h1", "h2", "h3", "tr", "section"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def text(self):
        return "\n".join(x.strip() for x in "".join(self.parts).splitlines() if x.strip())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def fetch(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "BattLab-Reference-Archive/1.0 (local research archive)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.geturl(), resp.headers.get("Content-Type", "")


def sources():
    with (ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    supplements = json.loads((KB / "reference_sources.json").read_text(encoding="utf-8"))
    for row in rows:
        row.update(kind="pdf", collection="engineering" if row["layer"] == "REF" else "battery",
                   urls=[row["pdf_url"]] if row["pdf_url"] else [])
        row.update(supplements.get("overrides", {}).get(row["id"], {}))
    rows.extend(supplements["additional"])
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source IDs")
    return rows


def validate(data, kind):
    if kind == "pdf":
        if not data.startswith(b"%PDF") or b"%%EOF" not in data[-8192:]:
            raise ValueError("not a complete PDF response")
        return
    s = data.decode("utf-8-sig")
    probe = s[:12000].lower()
    if kind == "xml":
        if ET.fromstring(s).tag.rsplit("}", 1)[-1] != "article":
            raise ValueError("not a full-text article XML")
        return
    if len(s.strip()) < 100:
        raise ValueError("empty or very short document")
    if any(x in probe for x in ("<title>just a moment", "<title>access denied", "<title>404", "<title>making sure", "<title>captcha", "<title>oh noes", "<title>checking your browser")):
        raise ValueError("access challenge or error page, not source content")
    if kind == "html" and "<html" not in probe and "<!doctype" not in probe:
        raise ValueError("expected HTML source")


def extract(record, path):
    target = KB / "text" / f"{record['id']}.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if record["kind"] == "pdf":
        executable = shutil.which("pdftotext")
        if not executable:
            record["extraction_status"] = "missing_pdftotext"
            return
        result = subprocess.run([executable, "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=90)
        if result.returncode:
            record["extraction_status"] = "failed"
            record["extraction_error"] = result.stderr.decode("utf-8", errors="backslashreplace")[:1200]
            return
        pages = result.stdout.decode("utf-8").split("\f")
        if pages and not pages[-1].strip():
            pages.pop()
        text = "\n\n".join(f"[PDF page {i}]\n{page}" for i, page in enumerate(pages, 1))
        record["page_count"] = len(pages)
        first = " ".join(pages[:2])
        record.pop("first_page_excerpt", None)
        version = re.search(r"arXiv:\s*(\d{4}\.\d{4,5}v\d+)", first, re.I)
        if version:
            record["observed_arxiv_version"] = version.group(1)
        words = set(re.findall(r"[a-z]{3,}", record["title"].lower()))
        found = set(re.findall(r"[a-z]{3,}", first.lower()))
        record["title_token_coverage"] = round(len(words & found) / len(words), 3) if words else None
    else:
        source = path.read_text(encoding="utf-8-sig")
        if record["kind"] == "xml":
            root = ET.fromstring(source)
            title = root.find(".//article-title")
            if title is not None:
                record["observed_title"] = " ".join("".join(title.itertext()).split())
            text = "\n".join(" ".join("".join(node.itertext()).split()) for node in root.iter() if node.tag in {"article-title", "title", "p", "table", "label", "ref"})
        elif record["kind"] == "html":
            parser = PageText()
            parser.feed(source)
            text = parser.text()
            record["page_metadata"] = parser.metadata
        else:
            text = source
    if len(text.strip()) < 100:
        record["extraction_status"] = "needs_ocr_or_manual_review"
        return
    target.write_text(text, encoding="utf-8")
    record.update(extraction_status="extracted_unreviewed", text_path=relative(target), text_sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def write_catalog(records):
    save_json(KB / "catalog.json", {"schema_version": 1, "updated_at_utc": now(), "records": records})
    counts = {}
    for r in records:
        counts[r.get("status", "pending")] = counts.get(r.get("status", "pending"), 0) + 1
    lines = ["# 资料目录", "", "本文件由 `scripts/archive_resources.py` 从来源清单和实际文件生成；状态明细以 `catalog.json` 为准。", "",
             "下载、可提取文字、身份核对、内容审核和检索入库是不同状态。本次文件归档不代表已完成知识审核或向量索引。", "",
             "状态统计：" + "；".join(f"{k}={v}" for k, v in sorted(counts.items())), "",
             "| ID | 类别 | 标题 | 本地资料 | 文本 | 状态 |", "|---|---|---|---|---|---|"]
    for r in records:
        def link(field, label):
            value = r.get(field)
            return f"[{label}](../{value})" if value else "—"
        title = r["title"].replace("|", "／")
        lines.append(f"| {r['id']} | {r['collection']} | [{title}]({r.get('landing_url', r['urls'][0] if r['urls'] else '')}) | {link('path', '文件')} | {link('text_path', '文本')} | {r.get('status', 'pending')} |")
    lines.extend(["", "## 下载未完成的条目", ""])
    failed = [r for r in records if r.get("status") != "available"]
    for r in failed:
        lines.append(f"- **{r['id']}**：" + "; ".join(x['error'] for x in r.get('attempts', [])) + ("；暂无可用直接地址" if not r['urls'] else ""))
    if not failed:
        lines.append("当前来源清单中的文件均已归档；内容审核状态仍须分别检查。")
    (KB / "CATALOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--delay", type=float, default=3, help="retrieval pacing, not an experiment parameter")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    old = {}
    if (KB / "catalog.json").exists():
        old = {r["id"]: r for r in json.loads((KB / "catalog.json").read_text(encoding="utf-8"))["records"]}
    records = []
    for source in sources():
        record = dict(old.get(source["id"], {}))
        record.update(source)
        record.setdefault("content_review", "pending")
        record.setdefault("identity_review", "pending")
        record.setdefault("index_state", "not_indexed")
        observed = record.get("observed_arxiv_version")
        if observed:
            record["reproducible_pdf_url"] = "https://arxiv.org/pdf/" + observed
            record["urls"] = [record["reproducible_pdf_url"] if re.fullmatch(r"https://arxiv\.org/pdf/\d{4}\.\d{4,5}", u) else u for u in record["urls"]]
        records.append(record)
    for i, record in enumerate(records, 1):
        if args.only is not None and record["id"] not in args.only:
            continue
        suffix = {"pdf": "pdf", "xml": "xml", "html": "html", "markdown": "md", "text": "txt"}[record["kind"]]
        directory = "raw" if record["kind"] in {"pdf", "xml"} else "engineering"
        target = KB / directory / f"{record['id']}.{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        record.setdefault("attempts", [])
        data = None
        if target.exists():
            try:
                data = target.read_bytes()
                validate(data, record["kind"])
            except (ValueError, UnicodeError, ET.ParseError) as exc:
                record["status"] = "invalid_existing_file"
                record["attempts"].append({"at": now(), "error": str(exc)})
                print(f"[{i}/{len(records)}] invalid_existing_file {record['id']}", flush=True)
                write_catalog(records)
                continue
        elif not args.offline:
            for url in record["urls"]:
                try:
                    candidate, resolved, mime = fetch(url, args.timeout)
                    validate(candidate, record["kind"])
                    tmp = target.with_suffix(target.suffix + ".part")
                    tmp.write_bytes(candidate)
                    tmp.replace(target)
                    data = candidate
                    record.update(fetched_at_utc=now(), requested_url=url, resolved_url=resolved, content_type=mime)
                    break
                except (OSError, ValueError, UnicodeError, ET.ParseError) as exc:
                    record["attempts"].append({"at": now(), "url": url, "error": str(exc)})
                finally:
                    time.sleep(args.delay)
        if data is not None:
            record.update(status="available", path=relative(target), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), checked_at_utc=now())
            if "requested_url" not in record:
                record["provenance_note"] = "Reused existing file from original manifest downloader; exact HTTP redirect not recorded."
                record["requested_url"] = record.get("pdf_url", "")
            try:
                extract(record, target)
            except (OSError, UnicodeError, subprocess.TimeoutExpired, ET.ParseError) as exc:
                record.update(extraction_status="failed", extraction_error=str(exc))
        else:
            record["status"] = "unavailable" if record["urls"] else "needs_source"
        print(f"[{i}/{len(records)}] {record['status']:<14} {record['id']}", flush=True)
        write_catalog(records)
    write_catalog(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
