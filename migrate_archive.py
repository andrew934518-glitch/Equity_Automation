import argparse
import json
import os
import re
import time
import zipfile
from pathlib import Path

import requests

NOTION_TOKEN = os.environ.get("NOTION_TOKEN", "").strip()
COMPANIES_DB_ID = os.environ.get("NOTION_COMPANIES_DB_ID", "").strip()
GICS_DB_ID = os.environ.get("NOTION_GICS_DB_ID", "").strip()
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY", "andrew934518-glitch/Equity_Automation").strip()

BUNDLE_PATH = Path("archive_migration_bundle.zip")
ASSETS_DIR = Path("docs/archive_assets")
DATA_JSON_PATH = Path("docs/archive_assets/migration_data.json")
MARKER_TEXT = "Archive_GICS_Old 마이그레이션 완료"


def get_pages_asset_base() -> str:
    if "/" in GITHUB_REPO:
        owner, repo = GITHUB_REPO.split("/", 1)
        return f"https://{owner}.github.io/{repo}/archive_assets"
    return ""


def clean_notion_id(raw_id: str) -> str:
    cleaned = raw_id.split("?")[0].replace("-", "")
    matches = re.findall(r"([0-9a-fA-F]{32})", cleaned)
    if not matches:
        raise ValueError(f"Invalid Notion ID format: {raw_id}")
    return matches[-1]


def notion_request(method: str, url: str, json_body: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json",
    }
    for attempt in range(6):
        resp = requests.request(method, url, headers=headers, json=json_body, timeout=40)
        if resp.status_code in (429, 502, 503, 529):
            wait = int(resp.headers.get("Retry-After", 2 ** attempt))
            time.sleep(wait)
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"Notion {resp.status_code} {url}: {resp.text[:500]}")
        return resp.json()
    raise RuntimeError(f"Notion API failed after retries: {url}")


def query_all_pages(db_id: str) -> list[dict]:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    results = []
    payload = {"page_size": 100}
    while True:
        data = notion_request("POST", url, payload)
        results.extend(data.get("results", []))
        if not data.get("has_more"):
            break
        payload["start_cursor"] = data["next_cursor"]
    return results


def get_text(props: dict, key: str) -> str:
    prop = props.get(key, {})
    ptype = prop.get("type")
    if ptype == "title":
        return "".join(t.get("plain_text", "") for t in prop.get("title", [])).strip()
    if ptype == "rich_text":
        return "".join(t.get("plain_text", "") for t in prop.get("rich_text", [])).strip()
    if ptype == "select":
        sel = prop.get("select")
        return sel["name"].strip() if sel else ""
    return ""


def parse_rich_text(text: str, max_len: int = 1800) -> list[dict]:
    text = (text or "").strip()
    if not text:
        return [{"type": "text", "text": {"content": ""}}]
    text = text[:max_len]

    token_re = re.compile(r'(\*\*[^*\n]+?\*\*|`[^`\n]+?`|\[[^\]\n]+?\]\(https?://[^)\s]+\))')
    parts = []
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            parts.append({"type": "text", "text": {"content": text[pos:m.start()]}})
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            parts.append({
                "type": "text",
                "text": {"content": tok[2:-2]},
                "annotations": {"bold": True},
            })
        elif tok.startswith("`") and tok.endswith("`"):
            parts.append({
                "type": "text",
                "text": {"content": tok[1:-1]},
                "annotations": {"code": True},
            })
        elif tok.startswith("["):
            lm = re.match(r'^\[([^\]]+)\]\((https?://[^)\s]+)\)$', tok)
            if lm:
                lbl, url = lm.group(1), lm.group(2)
                lbl_clean = lbl.replace("**", "")
                parts.append({
                    "type": "text",
                    "text": {"content": lbl_clean, "link": {"url": url}},
                    "annotations": {"bold": lbl.startswith("**") and lbl.endswith("**")},
                })
            else:
                parts.append({"type": "text", "text": {"content": tok}})
        pos = m.end()
    if pos < len(text):
        parts.append({"type": "text", "text": {"content": text[pos:]}})

    if not parts:
        return [{"type": "text", "text": {"content": text[:1800]}}]
    return parts[:90]


def make_table_blocks(table_lines: list[str]) -> list[dict]:
    parsed_rows = []
    for line in table_lines:
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.match(r'^:?-+:?$', c.replace(" ", "")) for c in cells if c != ""):
            continue
        parsed_rows.append(cells)

    if len(parsed_rows) < 2:
        return [
            {"object": "block", "type": "paragraph", "paragraph": {"rich_text": parse_rich_text(l)}}
            for l in table_lines if l.strip()
        ]

    width = max(1, min(20, max(len(r) for r in parsed_rows)))
    header = (parsed_rows[0] + [""] * width)[:width]
    body_rows = [(r + [""] * width)[:width] for r in parsed_rows[1:]]

    blocks = []
    chunk_size = 85
    for start in range(0, len(body_rows), chunk_size):
        chunk = [header] + body_rows[start:start + chunk_size]
        row_blocks = []
        for row in chunk:
            row_blocks.append({
                "object": "block",
                "type": "table_row",
                "table_row": {
                    "cells": [parse_rich_text(cell, max_len=1500) for cell in row]
                },
            })
        blocks.append({
            "object": "block",
            "type": "table",
            "table": {
                "table_width": width,
                "has_column_header": True,
                "has_row_header": False,
                "children": row_blocks,
            },
        })
    return blocks


def markdown_to_notion_blocks(md: str, asset_base_url: str) -> list[dict]:
    blocks: list[dict] = [
        {
            "object": "block",
            "type": "callout",
            "callout": {
                "icon": {"type": "emoji", "emoji": "📦"},
                "rich_text": parse_rich_text(f"{MARKER_TEXT} — 구 아카이브에서 구조화·이관된 리서치 노트입니다."),
            },
        }
    ]

    lines = md.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue

        if re.match(r'^-{3,}$', s):
            blocks.append({"object": "block", "type": "divider", "divider": {}})
            i += 1
            continue

        if s.startswith("EMBED:"):
            url = s[len("EMBED:"):].strip()
            if url.startswith("http"):
                blocks.append({"object": "block", "type": "embed", "embed": {"url": url}})
            i += 1
            continue

        img_m = re.match(r'^!\[([^\]]*)\]\(ASSET:([^)]+)\)$', s)
        if img_m:
            fname = img_m.group(2).strip()
            blocks.append({
                "object": "block",
                "type": "image",
                "image": {"type": "external", "external": {"url": f"{asset_base_url}/{fname}"}},
            })
            i += 1
            continue

        if s.startswith("|") and s.endswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            blocks.extend(make_table_blocks(tbl_lines))
            continue

        h_m = re.match(r'^(#{1,4})\s+(.+)$', s)
        if h_m:
            lvl = min(3, len(h_m.group(1)))
            htype = f"heading_{lvl}"
            blocks.append({
                "object": "block",
                "type": htype,
                htype: {"rich_text": parse_rich_text(h_m.group(2).strip())},
            })
            i += 1
            continue

        if s.startswith("> "):
            blocks.append({
                "object": "block",
                "type": "quote",
                "quote": {"rich_text": parse_rich_text(s[2:].strip())},
            })
            i += 1
            continue

        b_m = re.match(r'^[-*]\s+(.+)$', s)
        if b_m:
            content = b_m.group(1).strip()
            im_inline = re.search(r'!\[([^\]]*)\]\(ASSET:([^)]+)\)', content)
            if im_inline:
                txt_part = re.sub(r'!\[[^\]]*\]\(ASSET:[^)]+\)', '', content).strip()
                if txt_part:
                    blocks.append({
                        "object": "block",
                        "type": "bulleted_list_item",
                        "bulleted_list_item": {"rich_text": parse_rich_text(txt_part)},
                    })
                blocks.append({
                    "object": "block",
                    "type": "image",
                    "image": {"type": "external", "external": {"url": f"{asset_base_url}/{im_inline.group(2).strip()}"}},
                })
            else:
                blocks.append({
                    "object": "block",
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {"rich_text": parse_rich_text(content)},
                })
            i += 1
            continue

        n_m = re.match(r'^\d+\.\s+(.+)$', s)
        if n_m:
            content = n_m.group(1).strip()
            im_inline = re.search(r'!\[([^\]]*)\]\(ASSET:([^)]+)\)', content)
            if im_inline:
                txt_part = re.sub(r'!\[[^\]]*\]\(ASSET:[^)]+\)', '', content).strip()
                if txt_part:
                    blocks.append({
                        "object": "block",
                        "type": "numbered_list_item",
                        "numbered_list_item": {"rich_text": parse_rich_text(txt_part)},
                    })
                blocks.append({
                    "object": "block",
                    "type": "image",
                    "image": {"type": "external", "external": {"url": f"{asset_base_url}/{im_inline.group(2).strip()}"}},
                })
            else:
                blocks.append({
                    "object": "block",
                    "type": "numbered_list_item",
                    "numbered_list_item": {"rich_text": parse_rich_text(content)},
                })
            i += 1
            continue

        for start in range(0, len(s), 1800):
            blocks.append({
                "object": "block",
                "type": "paragraph",
                "paragraph": {"rich_text": parse_rich_text(s[start:start + 1800])},
            })
        i += 1

    return blocks


def page_already_migrated(page_id: str) -> bool:
    data = notion_request("GET", f"https://api.notion.com/v1/blocks/{page_id}/children?page_size=50")
    for blk in data.get("results", []):
        if blk.get("type") == "callout":
            txt = "".join(t.get("plain_text", "") for t in blk.get("callout", {}).get("rich_text", []))
            if MARKER_TEXT in txt:
                return True
    return False


def append_blocks_batched(page_id: str, blocks: list[dict]) -> None:
    batch_size = 60
    for i in range(0, len(blocks), batch_size):
        notion_request(
            "PATCH",
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            {"children": blocks[i:i + batch_size]},
        )
        time.sleep(0.35)


def extract_bundle() -> None:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Bundle not found: {BUNDLE_PATH}")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE_PATH, "r") as zf:
        DATA_JSON_PATH.write_bytes(zf.read("migration_data.json"))
        img_cnt = 0
        for name in zf.namelist():
            if name.startswith("assets/") and not name.endswith("/"):
                (ASSETS_DIR / Path(name).name).write_bytes(zf.read(name))
                img_cnt += 1
    print(f"[EXTRACT OK] Extracted migration_data.json + {img_cnt} images into {ASSETS_DIR}")


def push_to_notion() -> None:
    if not DATA_JSON_PATH.exists():
        extract_bundle()
    payload = json.loads(DATA_JSON_PATH.read_text(encoding="utf-8"))
    asset_base = get_pages_asset_base()

    comp_db_id = clean_notion_id(COMPANIES_DB_ID)
    gics_db_id = clean_notion_id(GICS_DB_ID)

    # DB_Companies_Master의 Value_Chain 관계형 속성에서 DB_ValueChain_Themes ID 자동 탐색
    comp_schema = notion_request("GET", f"https://api.notion.com/v1/databases/{comp_db_id}")
    comp_props = comp_schema.get("properties", {})
    vc_rel = comp_props.get("Value_Chain", {}).get("relation", {}).get("database_id", "")
    themes_db_id = clean_notion_id(vc_rel) if vc_rel else None
    print(f"[INFO] DB IDs | GICS={gics_db_id} | Companies={comp_db_id} | Themes={themes_db_id}")

    theme_map: dict[str, str] = {}
    if themes_db_id:
        for p in query_all_pages(themes_db_id):
            tname = get_text(p["properties"], "Theme_Name")
            if tname:
                theme_map[tname] = p["id"]

        for th in payload.get("themes", []):
            tname = th["theme_name"]
            if tname in theme_map:
                print(f"[SKIP THEME] Already exists: {tname}")
                continue
            created = notion_request(
                "POST",
                "https://api.notion.com/v1/pages",
                {
                    "parent": {"database_id": themes_db_id},
                    "properties": {
                        "Theme_Name": {"title": [{"text": {"content": tname}}]},
                        "Status": {"select": {"name": th["status"]}},
                        "Key_Bottleneck": {"rich_text": [{"text": {"content": th["key_bottleneck"]}}]},
                    },
                },
            )
            theme_map[tname] = created["id"]
            print(f"[OK THEME] Created: {tname}")
            time.sleep(0.35)

    gics_by_code: dict[str, str] = {}
    gics_by_name: dict[str, str] = {}
    for p in query_all_pages(gics_db_id):
        code = get_text(p["properties"], "GICS_Code")
        name = get_text(p["properties"], "Sub-Industry")
        if code:
            gics_by_code[code] = p["id"]
        if name:
            gics_by_name[name.lower()] = p["id"]

    for gp in payload.get("gics_pages", []):
        code = gp["gics_code"]
        sname = gp["sub_industry"]
        pid = gics_by_code.get(code) or gics_by_name.get(sname.lower())
        if not pid:
            print(f"[WARN GICS] Not found in DB_GICS_Master: {code} {sname}")
            continue
        if page_already_migrated(pid):
            print(f"[SKIP GICS] Already migrated: {code} {sname}")
            continue
        blocks = markdown_to_notion_blocks(gp["markdown"], asset_base)
        append_blocks_batched(pid, blocks)
        print(f"[OK GICS] {code} {sname} | blocks={len(blocks)}")

    existing_comp_by_ticker: dict[str, str] = {}
    for p in query_all_pages(comp_db_id):
        tk = get_text(p["properties"], "Ticker").upper()
        if tk:
            existing_comp_by_ticker[tk] = p["id"]

    for cp in payload.get("companies", []):
        tk = cp["ticker"].upper()
        pid = existing_comp_by_ticker.get(tk)
        if not pid:
            props_payload = {
                "Company": {"title": [{"text": {"content": cp["company"]}}]},
                "Market": {"select": {"name": cp["market"]}},
                "Exchange": {"select": {"name": cp["exchange"]}},
                "Ticker": {"rich_text": [{"text": {"content": tk}}]},
                "Currency": {"select": {"name": cp["currency"]}},
            }
            if "BM_Type" in comp_props and cp.get("bm_type"):
                props_payload["BM_Type"] = {"select": {"name": cp["bm_type"]}}
            if "VC_Role" in comp_props and cp.get("vc_role"):
                props_payload["VC_Role"] = {"select": {"name": cp["vc_role"]}}
            if "Stage" in comp_props and cp.get("stage"):
                props_payload["Stage"] = {"select": {"name": cp["stage"]}}
            if "Val_Method" in comp_props and cp.get("val_method"):
                props_payload["Val_Method"] = {"select": {"name": cp["val_method"]}}

            gics_pid = gics_by_code.get(cp["gics_code"])
            if gics_pid and "GICS_SubIndustry" in comp_props:
                props_payload["GICS_SubIndustry"] = {"relation": [{"id": gics_pid}]}

            th_pid = theme_map.get(cp.get("theme", ""))
            if th_pid and "Value_Chain" in comp_props:
                props_payload["Value_Chain"] = {"relation": [{"id": th_pid}]}

            created = notion_request(
                "POST",
                "https://api.notion.com/v1/pages",
                {"parent": {"database_id": comp_db_id}, "properties": props_payload},
            )
            pid = created["id"]
            existing_comp_by_ticker[tk] = pid
            print(f"[OK COMP CREATED] {cp['company']} ({tk})")
            time.sleep(0.35)

        if page_already_migrated(pid):
            print(f"[SKIP COMP BODY] Already migrated: {cp['company']} ({tk})")
            continue
        blocks = markdown_to_notion_blocks(cp["markdown"], asset_base)
        append_blocks_batched(pid, blocks)
        print(f"[OK COMP BODY] {cp['company']} ({tk}) | blocks={len(blocks)}")

    print("[DONE] Archive migration finished cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--push-notion", action="store_true")
    args = parser.parse_args()

    if args.extract_only:
        extract_bundle()
    elif args.push_notion:
        push_to_notion()
    else:
        extract_bundle()
        push_to_notion()


if __name__ == "__main__":
    main()
