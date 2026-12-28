import argparse
import html as html_lib
import io
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
import warnings
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import yfinance as yf
except ImportError:
    yf = None

warnings.filterwarnings("ignore", category=DeprecationWarning)

NOTION_TOKEN = os.environ["NOTION_TOKEN"].strip()
COMPANIES_DB_ID = os.environ["NOTION_COMPANIES_DB_ID"].strip()
FINANCIALS_DB_ID = os.environ["NOTION_FINANCIALS_DB_ID"].strip()
DART_API_KEY = os.environ["DART_API_KEY"].strip()
SEC_USER_AGENT = os.environ["SEC_USER_AGENT"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY", "").strip()

NOTION_HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Notion-Version": "2022-06-28",
    "Content-Type": "application/json",
}
SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}
WEB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
}
KST = timezone(timedelta(hours=9))
SEG_DIR = Path("docs/segments")
SEG_DIR.mkdir(parents=True, exist_ok=True)

MARKER_START = "[AUTO_SEG_START]"
MARKER_END = "[AUTO_SEG_END]"


# ---------------------------------------------------------------------------
# 0. 공통 유틸 & Notion / Gemini 헬퍼
# ---------------------------------------------------------------------------
def clean_notion_id(raw_id: str) -> str:
    cleaned = raw_id.split("?")[0].replace("-", "")
    matches = re.findall(r"([0-9a-fA-F]{32})", cleaned)
    if not matches:
        raise ValueError(f"Invalid Notion ID: {raw_id}")
    return matches[-1]


def get_pages_base_url() -> str:
    if "/" in GITHUB_REPO:
        owner, repo = GITHUB_REPO.split("/", 1)
        return f"https://{owner}.github.io/{repo}"
    raise RuntimeError("GITHUB_REPOSITORY env var is required for GitHub Pages URLs.")


def notion_request(method: str, url: str, json_body: dict | None = None) -> dict:
    for attempt in range(5):
        resp = requests.request(method, url, headers=NOTION_HEADERS, json=json_body, timeout=30)
        if resp.status_code in (429, 502, 503, 529):
            time.sleep(int(resp.headers.get("Retry-After", 2 ** attempt)))
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"Notion {resp.status_code} {url}: {resp.text[:500]}")
        return resp.json()
    raise RuntimeError(f"Notion API failed after retries: {url}")


def query_all_pages(db_id: str, filter_obj: dict | None = None) -> list[dict]:
    url = f"https://api.notion.com/v1/databases/{db_id}/query"
    results = []
    payload: dict = {"page_size": 100}
    if filter_obj:
        payload["filter"] = filter_obj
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


def get_num(props: dict, key: str) -> float | None:
    prop = props.get(key, {})
    if prop.get("type") == "number":
        return prop.get("number")
    if prop.get("type") == "formula":
        f = prop.get("formula", {})
        if f.get("type") == "number":
            return f.get("number")
    return None


def safe_float(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if (math.isnan(val) or math.isinf(val)) else float(val)
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in ("-", "N/A", "null", "None"):
        return None
    try:
        v = float(s)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except ValueError:
        return None


def as_dict(obj) -> dict:
    """Gemini가 dict 대신 [dict] 리스트로 감싸 반환해도 안전하게 dict로 정규화."""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                return item
    return {}


def as_list(obj) -> list:
    if isinstance(obj, list):
        return obj
    return [obj] if obj is not None else []


def resolve_gemini_models() -> list[str]:
    """재무 표 정밀 추출을 위해 활성 표준 Flash / Pro 모델을 우선 배치하고 404 종료 모델은 영구 제외."""
    exclude = (
        "image", "tts", "audio", "live", "embedding",
        "aqa", "robotics", "computer-use", "veo", "imagen",
    )
    preferred = [
        "gemini-3.5-flash",
        "gemini-3-flash",
        "gemini-3-flash-preview",
        "gemini-3.5-pro",
        "gemini-3-pro-preview",
        "gemini-flash-latest",
        "gemini-3.5-flash-lite",
    ]
    cands: list[str] = []
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            cands = [
                m["name"].replace("models/", "").strip()
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
                and m.get("name", "").lower().startswith("models/gemini")
                and not any(ex in m.get("name", "").lower() for ex in exclude)
            ]
    except requests.exceptions.RequestException as e:
        print(f"[WARN] Gemini models list error ({e}); using defaults.")

    def sort_key(name: str):
        low = name.lower()
        nums = [int(x) for x in re.findall(r"\d+", low)[:2]]
        ver = tuple(nums + [0] * (2 - len(nums)))
        is_lite = 1 if "lite" in low else 0
        is_preview = 1 if ("preview" in low or "exp" in low) else 0
        return (1 - is_lite, ver, 1 if "flash" in low else 0, 1 - is_preview, name)

    ordered: list[str] = []
    for p in preferred:
        if (not cands or p in cands) and p not in ordered:
            ordered.append(p)
    for c in sorted(cands, key=sort_key, reverse=True):
        if c not in ordered:
            ordered.append(c)

    probe_body = {"contents": [{"parts": [{"text": "OK"}]}], "generationConfig": {"maxOutputTokens": 16}}
    healthy: list[str] = []
    failed_hard: set[str] = set()
    for m in ordered[:10]:
        probe_url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        try:
            r = requests.post(probe_url, json=probe_body, timeout=18)
            if r.status_code == 200:
                healthy.append(m)
                if len(healthy) >= 3:
                    break
            else:
                if r.status_code in (400, 403, 404):
                    failed_hard.add(m)
                print(f"[SKIP MODEL] {m} -> HTTP {r.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"[SKIP MODEL] {m} -> {type(e).__name__}: {e}")

    if healthy:
        return healthy
    fallback = [m for m in ordered[:8] if m not in failed_hard]
    return fallback or [
        "gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-flash-latest"
    ]


def call_gemini_json(prompt: str, model_candidates: list[str], label: str = "step") -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    last_err = ""
    for m in model_candidates[:4]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(2):
            try:
                resp = requests.post(url, json=body, timeout=90)
            except requests.exceptions.RequestException as e:
                last_err = f"{m} network/timeout error: {e}"
                print(f"  -> [RETRY {label}] {last_err}")
                time.sleep(5 * (attempt + 1))
                continue

            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE)
                print(f"  -> [GEMINI OK:{label}] via {m}")
                return as_dict(json.loads(txt))

            last_err = f"{m} HTTP {resp.status_code}: {resp.text[:250]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_sec = 8 * (attempt + 1)
                print(f"  -> [BUSY {label}] {m} returned {resp.status_code}, retry in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            print(f"  -> [FALLBACK {label}] {m} returned {resp.status_code}, switching model...")
            break
    raise RuntimeError(f"All Gemini models failed ({label}). Last error: {last_err}")


# ---------------------------------------------------------------------------
# 1. 공시 원문 추출 (공시 1건 단위 정밀 표 발췌) + 네이버 연간/분기 컨센서스
# ---------------------------------------------------------------------------
def html_to_structured_text(raw_html: str) -> str:
    txt = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw_html)
    txt = re.sub(r"(?i)</(?:td|th|te|tu)\s*>", " | ", txt)
    txt = re.sub(r"(?i)</tr\s*>", "\n", txt)
    txt = re.sub(r"(?i)<(?:br|p|div|li|h[1-6]|title|section)[^>]*>", "\n", txt)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html_lib.unescape(txt)
    txt = re.sub(r"[ \t\r\f\v]+", " ", txt)
    txt = re.sub(r" *\| *(?:\| *)+", " | ", txt)
    txt = re.sub(r"\n[ \t]*\|?[ \t]*\n", "\n", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def has_numeric_table(snippet: str) -> bool:
    return snippet.count("|") >= 6 and len(re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+", snippet)) >= 8


def slice_relevant_windows(
    full_text: str,
    table_keywords: list[str],
    prose_keywords: list[str] = (),
    table_window: int = 22000,
    prose_window: int = 8000,
    max_total: int = 42000,
    priority_terms: tuple[str, ...] = (),
) -> str:
    """
    공시 원문에서 '부문별 손익(매출+영업이익)' 표가 실제로 들어있는 구간을 우선 스코어링해 발췌.
    목차나 매출만 있는 단순 표에 예산이 먼저 소진되어 핵심 주석 표가 잘리는 문제를 방지한다.
    """
    lower_txt = full_text.lower()
    candidates: list[tuple[int, int, int, str]] = []  # (score, start, end, kw)

    for kw_rank, kw in enumerate(table_keywords):
        kw_l = kw.lower()
        pos = 0
        hits = 0
        while hits < 8:
            idx = lower_txt.find(kw_l, pos)
            if idx == -1:
                break
            pos = idx + len(kw_l)
            s = max(0, idx - 500)
            e = min(len(full_text), idx + table_window)
            snip = full_text[s:e]
            if not has_numeric_table(snip):
                continue
            snip_l = snip.lower()
            score = max(0, 20 - kw_rank * 2)
            # 핵심 손익/부문 동시 출현 가산점 (재무제표 주석 '부문별 보고' 표 최우선)
            for term, pts in priority_terms:
                if term.lower() in snip_l:
                    score += pts
            # 표 밀도 가산점
            num_cnt = len(re.findall(r"\d{1,3}(?:,\d{3})+", snip))
            score += min(20, num_cnt // 8)
            candidates.append((score, s, e, kw))
            hits += 1

    candidates.sort(key=lambda x: x[0], reverse=True)
    chunks: list[str] = []
    seen_ranges: list[tuple[int, int]] = []

    for score, s, e, kw in candidates:
        if any(not (e <= rs or s >= re_) for rs, re_ in seen_ranges):
            continue
        seen_ranges.append((s, e))
        chunks.append(f"\n--- [발췌: {kw} (score={score})] ---\n{full_text[s:e]}")
        if sum(len(c) for c in chunks) >= max_total:
            break

    if prose_keywords and sum(len(c) for c in chunks) < max_total:
        for kw in prose_keywords:
            idx = lower_txt.find(kw.lower())
            if idx == -1:
                continue
            s = max(0, idx - 300)
            e = min(len(full_text), idx + prose_window)
            if any(not (e <= rs or s >= re_) for rs, re_ in seen_ranges):
                continue
            seen_ranges.append((s, e))
            chunks.append(f"\n--- [서술 발췌: {kw}] ---\n{full_text[s:e]}")
            if sum(len(c) for c in chunks) >= max_total:
                break

    return ("\n".join(chunks) if chunks else full_text)[:max_total]


def fetch_dart_document_text(rcept_no: str) -> str:
    url = "https://opendart.fss.or.kr/api/document.xml"
    resp = requests.get(url, params={"crtfc_key": DART_API_KEY, "rcept_no": rcept_no}, timeout=90)
    resp.raise_for_status()
    if resp.content[:2] != b"PK":
        raise RuntimeError(f"DART document.xml non-ZIP for {rcept_no}: {resp.text[:200]}")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        xml_names = sorted(zf.namelist(), key=lambda n: zf.getinfo(n).file_size, reverse=True)
        raw = zf.read(xml_names[0])
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            return html_to_structured_text(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return html_to_structured_text(raw.decode("utf-8", errors="ignore"))


def parse_dart_fiscal_ym(report_nm: str, rcept_dt: str) -> tuple[int, int]:
    m = re.search(r"\((20\d{2})\.(\d{2})\)", report_nm)
    if m:
        return int(m.group(1)), int(m.group(2))
    yr = int(rcept_dt[:4]) - 1 if len(rcept_dt) >= 4 else 0
    return yr, 12


def collect_kr_filings(corp_code: str, start_year: int = 2020) -> tuple[list[dict], str, str]:
    """
    공시 1건씩 개별 추출(Map)할 수 있도록 리스트 형태로 반환.
    반환: (filings_list, drv_text, source_label)
    """
    bgn_de = f"{start_year}0101"
    url = "https://opendart.fss.or.kr/api/list.json"
    selected: list[tuple[dict, bool, str, int, int]] = []  # (item, include_drv, kind, fy, fm)

    for pblntf_ty in ("A", "C"):
        resp = requests.get(
            url,
            params={
                "crtfc_key": DART_API_KEY,
                "corp_code": corp_code.zfill(8),
                "bgn_de": bgn_de,
                "pblntf_ty": pblntf_ty,
                "page_count": 100,
            },
            timeout=30,
        )
        data = resp.json()
        if data.get("status") != "000":
            continue
        items = data.get("list", [])
        if pblntf_ty == "A":
            annual_by_yr: dict[int, dict] = {}
            interim_by_ym: dict[tuple[int, int], dict] = {}
            for x in items:
                rnm = x.get("report_nm", "")
                fy, fm = parse_dart_fiscal_ym(rnm, x.get("rcept_dt", ""))
                if "사업보고서" in rnm:
                    if fy >= start_year and fy not in annual_by_yr:
                        annual_by_yr[fy] = x
                elif any(k in rnm for k in ("분기보고서", "반기보고서")):
                    if (fy, fm) not in interim_by_ym:
                        interim_by_ym[(fy, fm)] = x

            yrs_desc = sorted(annual_by_yr.keys(), reverse=True)
            latest_fy = yrs_desc[0] if yrs_desc else 0

            # 1) 최신 연간 이후 FY1 분기·반기보고서 (최신순: 예 26.09 -> 26.06 -> 26.03)
            fy1_interims = sorted(
                [(ym, it) for ym, it in interim_by_ym.items() if ym[0] > latest_fy],
                key=lambda kv: kv[0],
                reverse=True,
            )
            for idx_i, ((fy, fm), it) in enumerate(fy1_interims[:3]):
                selected.append((it, idx_i == 0, "interim", fy, fm))

            # 2) 사업보고서 (당기+전기 2개년씩 커버, 최신순: 예 2025 -> 2023 -> 2021)
            covered: set[int] = set()
            ann_cnt = 0
            for idx_y, fy in enumerate(yrs_desc):
                if fy not in covered:
                    selected.append((annual_by_yr[fy], idx_y == 0, "annual", fy, 12))
                    covered.update({fy, fy - 1})
                    ann_cnt += 1
                if ann_cnt >= 4:
                    break
        elif not selected:
            ipo = next((x for x in items if "증권신고서" in x.get("report_nm", "")), None)
            if ipo:
                fy, fm = parse_dart_fiscal_ym(ipo.get("report_nm", ""), ipo.get("rcept_dt", ""))
                selected.append((ipo, True, "ipo", fy, fm))

    if not selected:
        raise RuntimeError(f"No DART periodic/IPO filings found for {corp_code}")

    # 주석의 '부문별 보고(매출 + 영업이익)' 표를 최우선 스코어링
    num_table_kw = [
        "부문별 보고", "부문별 정보", "부문손익", "영업부문", "보고부문",
        "부문별 매출", "주요 제품 및 서비스", "매출 및 수주상황", "연결손익계산서",
    ]
    kr_priority = (
        ("영업이익", 28),
        ("부문간", 18),
        ("내부거래", 14),
        ("연결", 10),
        ("총매출", 12),
        ("외부고객", 14),
        ("누적", 8),
        ("단위", 8),
    )
    drv_table_kw = [
        "생산능력 및 생산실적", "생산설비의 현황", "설비의 신설", "주요 원재료",
        "수주상황", "주요 제품 등의 가격변동추이", "이사의 경영진단",
    ]
    drv_prose_kw = ["사업의 개요", "이사의 경영진단", "시장위험과 위험관리", "연구개발활동"]

    filings_out: list[dict] = []
    drv_parts: list[str] = []
    labels: list[str] = []

    for item, include_drv, kind, fy, fm in selected[:6]:
        rno, rnm, rdt = item["rcept_no"], item["report_nm"], item["rcept_dt"]
        labels.append(f"{rnm}({rdt})")
        print(f"  -> Downloading DART {rnm} ({rno})...")
        txt = fetch_dart_document_text(rno)
        q_num = max(1, min(4, (fm - 1) // 3 + 1))
        num_slice = slice_relevant_windows(
            txt,
            table_keywords=num_table_kw,
            prose_keywords=["사업의 개요"] if include_drv else (),
            table_window=22000,
            prose_window=7000,
            max_total=46000,
            priority_terms=kr_priority,
        )
        filings_out.append({
            "kind": kind,
            "fy": fy,
            "fm": fm,
            "q": q_num,
            "report_nm": rnm,
            "rcept_dt": rdt,
            "text": f"=== DART 공시: {rnm} ({rdt}) ===\n{num_slice}",
        })

        if include_drv:
            drv_slice = slice_relevant_windows(
                txt,
                table_keywords=drv_table_kw,
                prose_keywords=drv_prose_kw,
                table_window=16000,
                prose_window=9000,
                max_total=45000,
            )
            drv_parts.append(f"=== DART 동인 발췌: {rnm} ({rdt}) ===\n{drv_slice}")
        time.sleep(0.2)

    return filings_out, "\n\n".join(drv_parts)[:85000], ", ".join(labels)


def _detect_6k_quarter_earnings(txt: str, filing_dt: str, target_fy: int) -> int | None:
    """6-K 본문에서 target_fy(FY1)의 1~3분기 실적 보도자료/재무제표 여부를 판별해 분기(1~3) 반환."""
    if not txt or len(txt) < 1200 or not has_numeric_table(txt):
        return None
    head = txt[:18000].lower()
    if "revenue" not in head:
        return None
    if not any(k in head for k in ("operating income", "operating loss", "adjusted ebitda", "net income", "net loss", "gross profit")):
        return None

    fy_s = str(target_fy)
    fy2 = fy_s[-2:]
    q_patterns = [
        (3, [
            rf"(?:three|nine)\s+months\s+ended\s+september\s+30,?\s*{fy_s}",
            rf"third\s+quarter\s+(?:of\s+)?{fy_s}",
            rf"\b(?:q3|3q)\s*['’]?{fy2}\b",
            rf"\b(?:q3|3q)\s+{fy_s}\b",
            rf"{fy_s}\s+third\s+quarter",
        ]),
        (2, [
            rf"(?:three|six)\s+months\s+ended\s+june\s+30,?\s*{fy_s}",
            rf"second\s+quarter\s+(?:of\s+)?{fy_s}",
            rf"\b(?:q2|2q)\s*['’]?{fy2}\b",
            rf"\b(?:q2|2q)\s+{fy_s}\b",
            rf"{fy_s}\s+second\s+quarter",
        ]),
        (1, [
            rf"three\s+months\s+ended\s+march\s+31,?\s*{fy_s}",
            rf"first\s+quarter\s+(?:of\s+)?{fy_s}",
            rf"\b(?:q1|1q)\s*['’]?{fy2}\b",
            rf"\b(?:q1|1q)\s+{fy_s}\b",
            rf"{fy_s}\s+first\s+quarter",
        ]),
    ]
    for qn, pats in q_patterns:
        if any(re.search(p, head) for p in pats):
            return qn
    return None


def _pick_6k_earnings_exhibit(cik_int: str, acc: str, primary_doc: str) -> str:
    """6-K 제출 폴더 index.json에서 실제 실적 발표 HTML(Ex-99.1 등) 문서를 우선 선택."""
    acc_nd = acc.replace("-", "")
    idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/index.json"
    try:
        r = requests.get(idx_url, headers=SEC_HEADERS, timeout=15)
        if r.status_code == 200:
            items = (r.json().get("directory") or {}).get("item") or []
            cands = []
            for it in items:
                nm = str(it.get("name", ""))
                low = nm.lower()
                if not low.endswith((".htm", ".html")):
                    continue
                if any(skip in low for skip in ("-index.htm", "xsl", "r1.htm", "r2.htm", "financial_report")):
                    continue
                sz = int(safe_float(it.get("size")) or 0)
                if sz < 6000 or sz > 12_000_000:
                    continue
                score = sz
                if any(k in low for k in ("99", "earn", "result", "release", "q1", "q2", "q3", "quarter", "fin")):
                    score += 5_000_000
                if nm == primary_doc:
                    score -= 1_000_000
                cands.append((score, nm))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                return cands[0][1]
    except Exception:
        pass
    return primary_doc


def collect_us_filings(cik: str, start_year: int = 2020) -> tuple[list[dict], str, str]:
    cik10 = cik.zfill(10)
    cik_int = str(int(cik10))
    url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
    recent = requests.get(url, headers=SEC_HEADERS, timeout=30).json()["filings"]["recent"]

    annual_by_yr: dict[int, tuple[str, str, str, str]] = {}
    quarterlies: list[tuple[str, str, str, str]] = []
    six_ks: list[tuple[str, str, str, str]] = []
    for form, dt, acc, doc in zip(
        recent.get("form", []),
        recent.get("filingDate", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
    ):
        if form in ("10-K", "20-F"):
            fy = int(dt[:4]) - 1 if len(dt) >= 4 else 0
            if fy >= start_year and fy not in annual_by_yr:
                annual_by_yr[fy] = (form, dt, acc, doc)
        elif form == "10-Q":
            quarterlies.append((form, dt, acc, doc))
        elif form == "6-K":
            six_ks.append((form, dt, acc, doc))

    yrs_desc = sorted(annual_by_yr.keys(), reverse=True)
    latest_ann_yr = yrs_desc[0] if yrs_desc else (datetime.now(KST).year - 1)
    latest_ann_dt = annual_by_yr[yrs_desc[0]][1] if yrs_desc else ""
    latest_ann_form = annual_by_yr[yrs_desc[0]][0] if yrs_desc else ""
    fy1 = latest_ann_yr + 1

    # (item_tuple, include_drv, kind, fy, q_num, preloaded_txt)
    chosen: list[tuple[tuple[str, str, str, str], bool, str, int, int, str | None]] = []

    recent_qs = [q for q in quarterlies if not latest_ann_dt or q[1] > latest_ann_dt][:3]
    for idx_q, q in enumerate(recent_qs):
        q_est = max(1, min(3, len(recent_qs) - idx_q))
        chosen.append((q, idx_q == 0, "interim", fy1, q_est, None))

    # 20-F 외국법인(FPI: NBIS, TSM, ASML 등)은 10-Q가 없으므로 6-K 분기 실적 공시를 자동 탐색
    if not recent_qs and (latest_ann_form == "20-F" or six_ks):
        fy1_six_ks = [x for x in six_ks if x[1] >= f"{fy1}-03-20"][:20]
        found_6k_by_q: dict[int, tuple[tuple[str, str, str, str], str]] = {}
        checked_cnt = 0
        for form, dt, acc, doc in fy1_six_ks:
            if len(found_6k_by_q) >= 3 or checked_cnt >= 12:
                break
            best_doc = _pick_6k_earnings_exhibit(cik_int, acc, doc)
            if not best_doc:
                continue
            checked_cnt += 1
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{best_doc}"
            try:
                r_doc = requests.get(doc_url, headers=SEC_HEADERS, timeout=25)
                if r_doc.status_code != 200 or len(r_doc.text) < 2000:
                    continue
                txt_6k = html_to_structured_text(r_doc.text)
                q_det = _detect_6k_quarter_earnings(txt_6k, dt, fy1)
                if q_det in (1, 2, 3) and q_det not in found_6k_by_q:
                    print(f"  -> [6-K Q{q_det} FOUND] SEC 6-K ({dt}, {best_doc})")
                    found_6k_by_q[q_det] = ((f"6-K Q{q_det}", dt, acc, best_doc), txt_6k)
            except Exception:
                continue
            time.sleep(0.15)
        for idx_q, qn in enumerate(sorted(found_6k_by_q.keys(), reverse=True)):
            item_6k, txt_6k = found_6k_by_q[qn]
            chosen.append((item_6k, idx_q == 0, "interim", fy1, qn, txt_6k))

    covered: set[int] = set()
    ann_cnt = 0
    for idx_y, fy in enumerate(yrs_desc):
        if fy not in covered:
            chosen.append((annual_by_yr[fy], idx_y == 0, "annual", fy, 4, None))
            covered.update({fy, fy - 1, fy - 2})
            ann_cnt += 1
        if ann_cnt >= 3:
            break

    if not chosen:
        raise RuntimeError(f"No SEC 10-K/10-Q/20-F/6-K found for CIK {cik10}")

    num_table_kw = [
        "segment information", "reportable segments", "operating segments",
        "disaggregation of revenue", "revenue by", "adjusted ebitda",
        "consolidated statements of operations", "three months ended",
    ]
    us_priority = (
        ("operating income", 28), ("operating loss", 24), ("adjusted ebitda", 22),
        ("segment", 16), ("total revenue", 14), ("three months", 10), ("nine months", 10),
    )
    drv_kw = [
        "results of operations", "gross margin", "purchase commitments",
        "customer concentration", "capital expenditures", "supply chain", "backlog",
    ]
    filings_out, drv_parts, labels = [], [], []
    for (form, dt, acc, doc), include_drv, kind, fy, q_num, pre_txt in chosen[:6]:
        if pre_txt is not None:
            txt = pre_txt
        else:
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
            print(f"  -> Downloading SEC {form} ({dt})...")
            txt = html_to_structured_text(requests.get(doc_url, headers=SEC_HEADERS, timeout=45).text)
        num_slice = slice_relevant_windows(
            txt,
            table_keywords=num_table_kw,
            prose_keywords=["item 1. business"] if include_drv else (),
            table_window=22000,
            prose_window=7000,
            max_total=46000,
            priority_terms=us_priority,
        )
        filings_out.append({
            "kind": kind,
            "fy": fy,
            "fm": q_num * 3,
            "q": q_num,
            "report_nm": f"{form}({dt})",
            "rcept_dt": dt,
            "text": f"=== SEC Filing: {form} ({dt}) ===\n{num_slice}",
        })
        if include_drv:
            drv_slice = slice_relevant_windows(
                txt,
                table_keywords=drv_kw,
                prose_keywords=["item 7. management", "item 1. business"],
                table_window=15000,
                prose_window=9000,
                max_total=45000,
            )
            drv_parts.append(f"=== SEC Driver Extract: {form} ({dt}) ===\n{drv_slice}")
        labels.append(f"{form}({dt})")
        time.sleep(0.2)

    return filings_out, "\n\n".join(drv_parts)[:85000], ", ".join(labels)


def fetch_naver_consensus(ticker: str) -> dict:
    """네이버 증권(모바일 API + PC cop_analysis)에서 연간 + 분기 실적/컨센서스를 함께 파싱."""
    res = {"annual": {}, "quarterly": {}, "target_price": None, "source": "Naver Finance"}
    code = re.sub(r"\D", "", ticker).zfill(6)
    if not code:
        return res

    try:
        r_int = requests.get(
            f"https://m.stock.naver.com/api/stock/{code}/integration",
            headers={**WEB_HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/total"},
            timeout=12,
        )
        if r_int.status_code == 200:
            cinfo = r_int.json().get("consensusInfo") or {}
            tp_v = safe_float(cinfo.get("priceTargetMean"))
            if tp_v and tp_v > 0:
                res["target_price"] = tp_v
    except Exception as e:
        print(f"  -> [WARN] Naver integration skipped for {code}: {e}")

    metric_map = {
        "매출액": "rev_eok",
        "영업이익": "op_eok",
        "당기순이익": "ni_eok",
        "지배주주순이익": "ctrl_ni_eok",
        "당기순이익(지배)": "ctrl_ni_eok",
        "EPS(원)": "eps",
        "EPS": "eps",
        "BPS(원)": "bps",
        "BPS": "bps",
    }
    for api_kind, bucket_key in (("annual", "annual"), ("quarter", "quarterly")):
        try:
            r_fin = requests.get(
                f"https://m.stock.naver.com/api/stock/{code}/finance/{api_kind}",
                headers={**WEB_HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/finance/{api_kind}"},
                timeout=12,
            )
            if r_fin.status_code != 200:
                continue
            finfo = r_fin.json().get("financeInfo") or {}
            titles = finfo.get("trTitleList") or []
            col_specs = []
            for t in titles:
                t_str = str(t.get("title", ""))
                m = re.search(r"(20\d{2})\.(\d{2})", t_str)
                if not m:
                    continue
                yr, mo = int(m.group(1)), int(m.group(2))
                is_est = str(t.get("isConsensus", "")).upper() == "Y" or "(E)" in t_str.upper()
                ckey = str(t.get("key", ""))
                if bucket_key == "annual":
                    col_specs.append((ckey, str(yr), yr, None, is_est))
                else:
                    qn = max(1, min(4, (mo - 1) // 3 + 1))
                    col_specs.append((ckey, f"{str(yr)[2:]}.{qn}Q", yr, qn, is_est))
            for row in finfo.get("rowList") or []:
                row_title = re.sub(r"\s+", "", str(row.get("title", "")))
                field = None
                for k, v in metric_map.items():
                    if row_title == k or row_title.startswith(k):
                        field = v
                        break
                if not field:
                    continue
                cols_map = row.get("columns") or {}
                for ckey, dkey, yr, qn, is_est in col_specs:
                    val = safe_float((cols_map.get(ckey) or {}).get("value"))
                    if val is None:
                        continue
                    b = res[bucket_key].setdefault(dkey, {"is_est": is_est, "year": yr})
                    if qn is not None:
                        b["q"] = qn
                    b[field] = val
        except Exception as e:
            print(f"  -> [WARN] Naver mobile {api_kind} skipped for {code}: {e}")

    if BeautifulSoup is not None:
        try:
            url = f"https://finance.naver.com/item/main.naver?code={code}"
            r = requests.get(url, headers=WEB_HEADERS, timeout=20)
            if r.status_code == 200:
                soup = BeautifulSoup(r.content, "html.parser")
                tbl = (
                    soup.select_one("div.section.cop_analysis table.tb_type1")
                    or soup.select_one("table.tb_type1.tb_num.tb_type1_ifrs")
                    or soup.select_one("div.section.cop_analysis table")
                )
                if tbl:
                    thead_rows = tbl.select("thead tr")
                    if len(thead_rows) >= 2:
                        n_ann = 4
                        for th in thead_rows[0].find_all("th"):
                            if "연간" in th.get_text(" ", strip=True):
                                n_ann = int(th.get("colspan", 4))
                                break
                        cols = []
                        for idx, th in enumerate(thead_rows[1].find_all("th")):
                            raw_lbl = th.get_text(" ", strip=True)
                            m = re.search(r"(20\d{2})\.(\d{2})", raw_lbl)
                            if not m:
                                cols.append({"kind": "skip"})
                                continue
                            yr, mo = int(m.group(1)), int(m.group(2))
                            is_est = "(E)" in raw_lbl.upper()
                            if idx < n_ann:
                                cols.append({"kind": "annual", "key": str(yr), "year": yr, "is_est": is_est})
                            else:
                                qn = max(1, min(4, (mo - 1) // 3 + 1))
                                cols.append({"kind": "quarterly", "key": f"{str(yr)[2:]}.{qn}Q", "year": yr, "q": qn, "is_est": is_est})
                        for tr in tbl.select("tbody tr"):
                            th = tr.find("th")
                            if not th:
                                continue
                            row_title = re.sub(r"\s+", "", th.get_text(strip=True))
                            field = None
                            for k, v in metric_map.items():
                                if row_title == k or row_title.startswith(k):
                                    field = v
                                    break
                            if not field:
                                continue
                            for c_info, td in zip(cols, tr.find_all("td")):
                                if c_info["kind"] == "skip":
                                    continue
                                val = safe_float(td.get_text(strip=True))
                                if val is None:
                                    continue
                                bucket = res[c_info["kind"]].setdefault(
                                    c_info["key"], {"is_est": c_info["is_est"], "year": c_info["year"]}
                                )
                                if "q" in c_info:
                                    bucket["q"] = c_info["q"]
                                bucket.setdefault(field, val)
        except Exception as e:
            print(f"  -> [WARN] Naver PC parse skipped for {code}: {e}")

    print(
        f"  -> [NAVER CONS] TP={res['target_price']} | annual={sorted(res['annual'].keys())} | "
        f"quarterly={sorted(res['quarterly'].keys())}"
    )
    return res


def fetch_company_financials_history(
    fin_db_id: str, company_page_id: str, currency: str, start_year: int = 2020
) -> dict:
    """DB_Financials_5Y에서 연간(Annual)과 분기(Quarterly) 실적 모두 조회."""
    pages = query_all_pages(
        fin_db_id,
        filter_obj={"property": "Company", "relation": {"contains": company_page_id}},
    )
    mult_base = 10.0 if currency == "KRW" else 1000.0  # _B -> 억원 / $M
    annual: list[dict] = []
    quarterly: list[dict] = []

    for p in pages:
        pr = p["properties"]
        ptype = get_text(pr, "Period_Type")
        yr = get_num(pr, "Year")
        q_str = get_text(pr, "Quarter").upper()
        rev_b = get_num(pr, "Revenue_B")
        op_b = get_num(pr, "OpIncome_B")
        ni_b = get_num(pr, "NetIncome_B")
        eq_b = get_num(pr, "Equity_B")
        eps = get_num(pr, "EPS")
        bps = get_num(pr, "BPS")
        if yr is None or rev_b is None:
            continue
        yr_i = int(yr)
        row_base = {
            "year": yr_i,
            "rev_b": rev_b,
            "op_b": op_b,
            "ni_b": ni_b,
            "eq_b": eq_b,
            "revenue": round(rev_b * mult_base, 2),
            "op": round(op_b * mult_base, 2) if op_b is not None else None,
            "ni": round(ni_b * mult_base, 2) if ni_b is not None else None,
            "eps": eps,
            "bps": bps,
        }
        if ptype == "Annual" and yr_i >= start_year:
            annual.append({"period": str(yr_i), **row_base})
        elif ptype == "Quarterly" and yr_i >= start_year - 1:
            m = re.search(r"Q?([1-4])", q_str)
            if m:
                qn = int(m.group(1))
                quarterly.append({"period": f"{str(yr_i)[2:]}.{qn}Q", "q": qn, **row_base})

    annual.sort(key=lambda x: x["year"])
    quarterly.sort(key=lambda x: (x["year"], x["q"]))
    ann_dedup = list({r["period"]: r for r in annual}.values())
    qtr_dedup = list({r["period"]: r for r in quarterly}.values())
    return {"annual": ann_dedup, "quarterly": qtr_dedup}


def fetch_yf_quarterly_fallback(
    ticker: str, currency: str, fin_hist: dict, start_year: int = 2020
) -> list[str]:
    """
    20-F 외국법인(NBIS, TSM, ASML 등)처럼 DB_Financials_5Y에 최신 분기 실적이 비어 있는 경우
    yfinance quarterly_income_stmt에서 확정 분기(매출·영업이익·순이익·EPS)를 보강한다.
    """
    if yf is None or not ticker:
        return []
    added: list[str] = []
    try:
        tk = yf.Ticker(ticker)
        qdf = getattr(tk, "quarterly_income_stmt", None)
        if qdf is None or getattr(qdf, "empty", True):
            qdf = getattr(tk, "quarterly_financials", None)
        if qdf is None or getattr(qdf, "empty", True):
            return []

        info = {}
        try:
            info = tk.info or {}
        except Exception:
            info = {}

        fin_ccy = str(info.get("financialCurrency") or currency).upper()
        fx_mult = 1.0
        if fin_ccy != currency.upper():
            fx_pair = f"{fin_ccy}{currency.upper()}=X"
            try:
                fx_hist = yf.Ticker(fx_pair).history(period="5d")
                if fx_hist is not None and not fx_hist.empty:
                    fx_val = safe_float(fx_hist["Close"].iloc[-1])
                    if fx_val and fx_val > 0:
                        fx_mult = fx_val
                if abs(fx_mult - 1.0) < 1e-9:
                    inv_pair = f"{currency.upper()}{fin_ccy}=X"
                    inv_hist = yf.Ticker(inv_pair).history(period="5d")
                    if inv_hist is not None and not inv_hist.empty:
                        inv_val = safe_float(inv_hist["Close"].iloc[-1])
                        if inv_val and inv_val > 0:
                            fx_mult = 1.0 / inv_val
            except Exception:
                pass
            if abs(fx_mult - 1.0) < 1e-9:
                print(f"  -> [YF QTR SKIP] Currency mismatch ({fin_ccy} vs {currency}) and FX unavailable")
                return []

        shares_out = safe_float(info.get("sharesOutstanding"))
        mult_base = 10.0 if currency.upper() == "KRW" else 1000.0  # _B -> 억원 / $M
        existing_periods = {r["period"] for r in fin_hist.get("quarterly", [])}

        idx_lookup = {str(idx).strip().lower(): idx for idx in qdf.index}

        def pick_val(col, names: tuple[str, ...]) -> float | None:
            for nm in names:
                key = idx_lookup.get(nm.lower())
                if key is not None:
                    v = safe_float(qdf.loc[key, col])
                    if v is not None:
                        return v
            return None

        for col in qdf.columns:
            try:
                yr_i = int(col.year)
                mo_i = int(col.month)
            except Exception:
                m_dt = re.search(r"(20\d{2})[-/](\d{1,2})", str(col))
                if not m_dt:
                    continue
                yr_i, mo_i = int(m_dt.group(1)), int(m_dt.group(2))
            if yr_i < start_year - 1:
                continue
            qn = max(1, min(4, (mo_i - 1) // 3 + 1))
            pk = f"{str(yr_i)[2:]}.{qn}Q"
            if pk in existing_periods:
                continue

            rev_raw = pick_val(col, ("Total Revenue", "Operating Revenue", "Revenue"))
            if rev_raw is None:
                continue
            op_raw = pick_val(col, ("Operating Income", "EBIT", "Operating Profit", "Total Operating Income As Reported"))
            ni_raw = pick_val(col, ("Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"))
            eps_raw = pick_val(col, ("Diluted EPS", "Basic EPS"))

            rev_b = (rev_raw * fx_mult) / 1e9
            op_b = ((op_raw * fx_mult) / 1e9) if op_raw is not None else None
            ni_b = ((ni_raw * fx_mult) / 1e9) if ni_raw is not None else None
            eps_v = (eps_raw * fx_mult) if eps_raw is not None else (
                ((ni_raw * fx_mult) / shares_out) if (ni_raw is not None and shares_out and shares_out > 1e4) else None
            )

            fin_hist.setdefault("quarterly", []).append({
                "period": pk,
                "year": yr_i,
                "q": qn,
                "rev_b": round(rev_b, 6),
                "op_b": round(op_b, 6) if op_b is not None else None,
                "ni_b": round(ni_b, 6) if ni_b is not None else None,
                "eq_b": None,
                "revenue": round(rev_b * mult_base, 2),
                "op": round(op_b * mult_base, 2) if op_b is not None else None,
                "ni": round(ni_b * mult_base, 2) if ni_b is not None else None,
                "eps": round(eps_v, 4) if eps_v is not None else None,
                "bps": None,
            })
            existing_periods.add(pk)
            added.append(pk)

        if added:
            fin_hist["quarterly"].sort(key=lambda x: (x["year"], x["q"]))
            print(f"  -> [YF QTR FALLBACK] Added {len(added)} quarter(s) for {ticker} ({fin_ccy}->{currency}): {sorted(added)}")
    except Exception as e:
        print(f"  -> [WARN] yfinance quarterly fallback skipped for {ticker}: {e}")
    return added


# ---------------------------------------------------------------------------
# 2. 공시별 분할 추출(Map) → 파이썬 교차검증 병합(Reduce) + Step 2 동인 추출
# ---------------------------------------------------------------------------
def _norm_key(s: str) -> str:
    return re.sub(r"[\s\(\)\[\]\-\_·,&/]", "", str(s or "")).lower()


def _scale_filing_extraction(ext: dict, factor: float) -> None:
    if abs(factor - 1.0) < 1e-9:
        return
    ext = as_dict(ext)
    for pk, pd in as_dict(ext.get("periods_data")).items():
        if not isinstance(pd, dict):
            continue
        for k in ("total_rev", "total_op"):
            if safe_float(pd.get(k)) is not None:
                pd[k] = round(safe_float(pd[k]) * factor, 2)
        for seg in as_list(pd.get("segments")):
            if not isinstance(seg, dict):
                continue
            for k in ("rev", "op"):
                if safe_float(seg.get(k)) is not None:
                    seg[k] = round(safe_float(seg[k]) * factor, 2)
            for sub in as_list(seg.get("sub_segments")):
                if not isinstance(sub, dict):
                    continue
                for k in ("rev", "op"):
                    if safe_float(sub.get(k)) is not None:
                        sub[k] = round(safe_float(sub[k]) * factor, 2)


def _check_single_filing_unit_scale(ext: dict, anchor_map: dict[str, dict]) -> None:
    """개별 공시 단위로 전사 매출 기준표와 비교해 10^k 단위 오차를 즉시 보정."""
    ext = as_dict(ext)
    ratios = []
    for pk, pd in as_dict(ext.get("periods_data")).items():
        if not isinstance(pd, dict):
            continue
        anc = anchor_map.get(pk)
        rev = safe_float(pd.get("total_rev"))
        if anc and anc.get("revenue") and rev and rev > 0:
            ratios.append(anc["revenue"] / rev)
    if not ratios:
        return
    med = statistics.median(ratios)
    if 0.65 <= med <= 1.55:
        return
    exp = round(math.log10(med))
    if exp != 0 and abs(exp) <= 4:
        factor = 10.0 ** exp
        if 0.65 <= (med / factor) <= 1.55:
            print(f"    -> [FILING SCALE FIX] 10^{exp} detected (med={med:.3f}); multiplying by {factor:g}")
            _scale_filing_extraction(ext, factor)


def extract_single_filing_with_gemini(
    company: str,
    market: str,
    currency: str,
    filing: dict,
    anchor_map: dict[str, dict],
    canonical_segs: list[str] | None,
    is_primary: bool,
    model_candidates: list[str],
    extra_warning: str = "",
) -> dict:
    """공시 1건만 집중 분석해 열 밀림·연도 복붙·단독/누적 혼동을 원천 차단."""
    unit_target = "억원" if currency == "KRW" else "$M"
    fy, qn, kind = filing["fy"], filing["q"], filing["kind"]

    if kind == "annual":
        target_keys = [str(fy), str(fy - 1)]
        if market == "US":
            target_keys.append(str(fy - 2))
        period_guide = (
            f"이 사업보고서에서 당기({fy})와 전기({fy-1}) 기간의 **연간(12개월)** 부문별 매출·영업이익을 각각 별도 열에서 정확히 읽어라. "
            f"절대 당기({fy}) 숫자를 전기({fy-1})에 그대로 복사하지 말라!"
        )
    elif kind == "interim":
        q_solo = f"{str(fy)[2:]}.{qn}Q"
        q_ytd = f"{fy}.{qn}Q누적"
        if qn == 1:
            target_keys = [q_solo]
            period_guide = f"이 1분기 보고서에서 당기 1분기({q_solo}, 3개월) 부문별 매출·영업이익을 추출하라."
        else:
            target_keys = [q_ytd, q_solo]
            period_guide = (
                f"이 보고서에는 **누적({q_ytd}, {qn*3}개월)** 표와 **당분기({q_solo}, 3개월 단독)** 표가 함께 실려 있다. "
                f"반드시 표 제목(3개월 vs 누적)을 확인해 `{q_ytd}`(누적)와 `{q_solo}`(당분기 단독)를 구분해 각각 추출하라. "
                f"당분기 단독 표가 공시에 없으면 `{q_solo}`는 생략하고 `{q_ytd}`만 정확히 추출하라."
            )
    else:
        target_keys = [str(fy), str(fy - 1)]
        period_guide = "이 증권신고서에서 최근 연간 및 누적 기간의 부문별 매출·영업이익을 추출하라."

    rel_anchors = {k: anchor_map[k] for k in target_keys if k in anchor_map}
    canon_rule = (
        f"- **표준 대분류 사업부명 (반드시 이 이름에 맞춰 매핑):** {json.dumps(canonical_segs, ensure_ascii=False)}\n"
        f"  (과거 공시에서 사업부명이 달랐다면 예: CE+IM → DX 부문처럼 합산/매핑하되, 존재하지 않으면 null)"
        if canonical_segs
        else "- 대분류 사업부는 최신 공시 재무제표 주석 '부문별 보고' 기준 2~5개로 정리하라."
    )
    meta_schema = (
        '  "business_summary": "1. 동사의 사업구조는 ... 로 구성된다.",\n'
        '  "segment_descriptions": {"사업부명": {"bullets": ["팩트 1", "팩트 2"], "sub_bullets": {"세부명": ["설명"]}}},\n'
        if is_primary
        else ""
    )

    prompt = f"""너는 기관 주식 리서치 애널리스트다. 아래 **단일 공시 1건**({filing['report_nm']})에서 '{company}'의 부문별 매출과 영업이익을 회계 감사 수준으로 정밀 추출하라.

[목표 기간 및 전사 교차검증 기준표 (단위: {unit_target})]
- 추출 대상 기간 키: {json.dumps(target_keys, ensure_ascii=False)}
- 전사 확정 실적 기준표 ({unit_target}): {json.dumps(rel_anchors, ensure_ascii=False)}
- {period_guide}
{canon_rule}

[필수 정확도 규칙 — 위반 시 실격]
1. **단위 엄수:** 공시 원문 표 상단의 `(단위: 백만원)`·`(단위: 천원)`·`(in millions)`을 반드시 확인하고, 모든 숫자를 **{unit_target}**으로 정확히 환산하라.
2. **행·열 밀림 절대 금지 (부문 OP 검증):**
   - 각 사업부의 `rev`(매출액)와 `op`(영업이익)는 반드시 해당 사업부 열과 정확히 일치하는 셀에서 읽어라.
   - **검산 필수:** 모든 대분류 사업부 `op`의 합계는 (부문간 조정 포함 시) 전사 확정 영업이익(`total_op`)과 거의 일치해야 한다! 만약 특정 완제품 사업부(예: DX)의 OPM이 40~50%처럼 비정상적으로 높거나, 사업부 OP 합계가 전사 OP와 크게 어긋나면 **열을 잘못 읽은 것**이므로 표 헤더를 다시 확인하라.
   - **외부고객 매출 vs 총매출(부문간 매출 포함):** 공시 주석 표에 총매출과 외부고객 매출이 둘 다 있으면 부문별 손익과 일관된 총매출(또는 부문매출 합계)을 사용하되, 전사 `total_rev`와 `total_op`는 반드시 연결 합계(부문간 제거 후) 값을 넣어라.
3. **하위 사업부(`sub_segments`) 규칙:** 타 대분류(예: SDC)를 다른 대분류(예: DS) 하위에 절대 중복 종속시키지 말라. 공시에 서로 다른 세부 항목이 2~3개 명확히 구분된 경우만 넣고 아니면 `[]`.
4. **추정·복사 금지:** 공시에 없는 기간이나 숫자는 절대 추정하거나 인접 연도 값을 복사하지 말고 `null`로 두라.
{extra_warning}

[반드시 출력할 JSON 스키마]
{{
  "unit": "{unit_target}",
{meta_schema}  "periods_data": {{
    "{target_keys[0]}": {{
      "total_rev": 100.0,
      "total_op": 15.0,
      "segments": [
        {{
          "name": "대분류 사업부명",
          "rev": 60.0,
          "op": 10.0,
          "sub_segments": [
            {{"name": "세부 항목명", "rev": 40.0, "op": null}}
          ]
        }}
      ]
    }}
  }},
  "notes": "단위 환산·부문 개편 특이사항 1줄"
}}

[공시 원문 발췌]
{filing['text']}
"""
    ext = call_gemini_json(prompt, model_candidates, label=f"seg:{filing['report_nm'][:18]}")
    _check_single_filing_unit_scale(ext, anchor_map)
    return ext


def _validate_period_op_sanity(pk: str, pd: dict, anchor_map: dict[str, dict]) -> list[str]:
    """단일 기간 추출결과의 치명적 열 밀림·OP 합계 불일치 감지 (초기 적자 성장주 오탐 방지)."""
    pd = as_dict(pd)
    issues = []
    segs = [s for s in as_list(pd.get("segments")) if isinstance(s, dict)]
    if not segs:
        return ["segments 비어있음"]
    anc = as_dict(anchor_map.get(pk))
    tot_rev = anc.get("revenue") if anc.get("revenue") is not None else safe_float(pd.get("total_rev"))
    tot_op = anc.get("op") if anc.get("op") is not None else safe_float(pd.get("total_op"))
    seg_ops = [safe_float(s.get("op")) for s in segs if safe_float(s.get("op")) is not None]
    if tot_op is not None and tot_op > 10.0 and len(seg_ops) >= 2:
        sum_op = sum(seg_ops)
        if abs(sum_op - tot_op) / max(abs(tot_op), 1.0) > 0.35:
            issues.append(f"{pk} 부문 OP 합({sum_op:,.1f}) vs 전사 OP({tot_op:,.1f}) 괴리 35% 초과")
    for s in segs:
        rv, ov = safe_float(s.get("rev")), safe_float(s.get("op"))
        if rv and rv > 0 and ov is not None:
            opm = (ov / rv) * 100.0
            if opm > 100.0:
                issues.append(f"{pk} {s.get('name')} 비정상 OPM({opm:.1f}%)")
            elif opm < -200.0 and tot_op is not None and tot_op > 0 and tot_rev and tot_rev > 0 and (rv / tot_rev) >= 0.15:
                issues.append(f"{pk} {s.get('name')} 비정상 적자 OPM({opm:.1f}%)")
    return issues


def extract_segments_map_reduce(
    company: str,
    market: str,
    currency: str,
    filings: list[dict],
    fin_hist: dict,
    model_candidates: list[str],
    start_year: int = 2020,
) -> dict:
    """
    공시 1건씩 개별 추출(Map) 후 정합성 검수·병합(Reduce)하여
    연도 복붙, DX OPM 52% 같은 열 밀림, 3Q누적 오추출을 구조적으로 차단한다.
    """
    unit_target = "억원" if currency == "KRW" else "$M"

    # 전사 기준표(연간 + 분기 단독 + 분기 누적) 사전 구축
    anchor_map: dict[str, dict] = {}
    for r in fin_hist.get("annual", []):
        anchor_map[str(r["year"])] = {"revenue": r["revenue"], "op": r["op"]}
    q_by_yr: dict[int, dict[int, dict]] = {}
    for r in fin_hist.get("quarterly", []):
        anchor_map[r["period"]] = {"revenue": r["revenue"], "op": r["op"]}
        q_by_yr.setdefault(r["year"], {})[r["q"]] = r
    for yr, qmap in q_by_yr.items():
        if 1 in qmap and 2 in qmap:
            anchor_map[f"{yr}.2Q누적"] = {
                "revenue": round(qmap[1]["revenue"] + qmap[2]["revenue"], 2),
                "op": round((qmap[1]["op"] or 0) + (qmap[2]["op"] or 0), 2)
                if (qmap[1]["op"] is not None and qmap[2]["op"] is not None) else None,
            }
        if 1 in qmap and 2 in qmap and 3 in qmap:
            anchor_map[f"{yr}.3Q누적"] = {
                "revenue": round(qmap[1]["revenue"] + qmap[2]["revenue"] + qmap[3]["revenue"], 2),
                "op": round((qmap[1]["op"] or 0) + (qmap[2]["op"] or 0) + (qmap[3]["op"] or 0), 2)
                if all(qmap[k]["op"] is not None for k in (1, 2, 3)) else None,
            }

    # 최신 연간 사업보고서를 기준(Primary)으로 먼저 추출해 표준 사업부 체계 확정, 없으면 첫 공시 사용
    sorted_filings = sorted(
        filings,
        key=lambda f: (0 if f["kind"] == "annual" else (1 if f["kind"] == "interim" else 2), -f["fy"], -f["fm"]),
    )
    canonical_segs: list[str] | None = None
    business_summary = ""
    seg_desc_map: dict[str, dict] = {}
    notes_list: list[str] = []

    merged_annual: dict[str, dict] = {}
    merged_ytd: dict[str, dict] = {}
    merged_q_solo: dict[str, dict] = {}

    # 사업부명 매칭 헬퍼 (과거 공시 단절 필터에서도 활용)
    def find_seg(pd: dict, target_name: str) -> dict | None:
        tk = _norm_key(target_name)
        for s in as_list(as_dict(pd).get("segments")):
            if not isinstance(s, dict):
                continue
            sk = _norm_key(s.get("name", ""))
            if sk == tk or (tk and sk and (tk in sk or sk in tk)):
                return s
        return None

    for idx_f, f in enumerate(sorted_filings):
        is_primary = idx_f == 0
        ext = as_dict(extract_single_filing_with_gemini(
            company, market, currency, f, anchor_map, canonical_segs, is_primary, model_candidates
        ))

        # 단일 공시 내부 OP 정합성 1차 체크 → 심각한 열 밀림 감지 시 경고 문구 추가해 1회 재추출
        p_issues = []
        for pk, pd in as_dict(ext.get("periods_data")).items():
            p_issues.extend(_validate_period_op_sanity(pk, pd, anchor_map))
        if p_issues:
            print(f"    -> [SANITY RETRY] {f['report_nm']}: {'; '.join(p_issues)}")
            retry_models = list(dict.fromkeys([m for m in model_candidates if "pro" in m.lower()] + model_candidates))
            try:
                ext_retry = as_dict(extract_single_filing_with_gemini(
                    company, market, currency, f, anchor_map, canonical_segs, is_primary, retry_models,
                    extra_warning=(
                        f"\n[⚠️ 이전 추출 오류 경고 — 반드시 수정]\n"
                        f"이전 시도에서 다음 오류가 감지되었다: {'; '.join(p_issues)}.\n"
                        f"재무제표 주석 '부문별 보고' 표의 열 헤더(사업부명)와 행(매출액·영업이익)을 한 칸씩 다시 대조해 정확히 읽어라."
                    ),
                ))
                retry_issues = []
                for pk, pd in as_dict(ext_retry.get("periods_data")).items():
                    retry_issues.extend(_validate_period_op_sanity(pk, pd, anchor_map))
                if len(retry_issues) <= len(p_issues):
                    ext = ext_retry
            except Exception as re_err:
                print(f"    -> [WARN] Retry skipped: {re_err}")

        if is_primary:
            business_summary = str(ext.get("business_summary", "")).strip()
            raw_desc = ext.get("segment_descriptions")
            if isinstance(raw_desc, dict):
                seg_desc_map = raw_desc
            elif isinstance(raw_desc, list):
                seg_desc_map = {
                    str(it.get("name", "")).strip(): it
                    for it in raw_desc
                    if isinstance(it, dict) and str(it.get("name", "")).strip()
                }
            else:
                seg_desc_map = {}
            # 표준 사업부명 확정
            for pd in as_dict(ext.get("periods_data")).values():
                if not isinstance(pd, dict):
                    continue
                names = [
                    str(s.get("name", "")).strip()
                    for s in as_list(pd.get("segments"))
                    if isinstance(s, dict) and str(s.get("name", "")).strip()
                ]
                if names:
                    canonical_segs = names
                    break
        if ext.get("notes"):
            notes_list.append(str(ext["notes"]).strip())

        # 추출 결과를 연간 / 누적 / 분기단독 버킷에 병합 (최신 공시 우선)
        for raw_pk, pd in as_dict(ext.get("periods_data")).items():
            if not isinstance(pd, dict):
                continue
            pk = str(raw_pk).strip()
            if re.fullmatch(r"20\d{2}", pk):
                # 과거 공시(예: 구 Yandex 20-F)에서 현재 표준 사업부와 1개도 매칭되지 않는 단절 연도 제외
                if not is_primary and canonical_segs:
                    has_match = any(
                        (so := find_seg(pd, cn)) is not None
                        and (safe_float(so.get("rev")) is not None or safe_float(so.get("op")) is not None)
                        for cn in canonical_segs
                    )
                    if not has_match:
                        continue
                if int(pk) >= start_year and pk not in merged_annual:
                    merged_annual[pk] = pd
            elif re.fullmatch(r"20\d{2}\.[1-3]Q누적", pk):
                if pk not in merged_ytd:
                    merged_ytd[pk] = pd
            else:
                m_q = re.search(r"(\d{2,4})[\.\-_]?Q?([1-4])Q?$", pk.upper())
                if m_q:
                    norm_qk = f"{m_q.group(1)[-2:]}.{m_q.group(2)}Q"
                    if norm_qk not in merged_q_solo:
                        merged_q_solo[norm_qk] = pd
        time.sleep(0.3)

    if not canonical_segs:
        raise RuntimeError(f"Failed to extract canonical segments for {company}")

    # FY1 누적에서 누락된 분기 단독 역산 (2Q단독 = 2Q누적 - 1Q, 3Q단독 = 3Q누적 - 2Q누적)
    ann_years_sorted = sorted(merged_annual.keys(), key=int)
    latest_ann_yr = int(ann_years_sorted[-1]) if ann_years_sorted else (start_year)
    fy1 = latest_ann_yr + 1
    y2 = str(fy1)[2:]

    def subtract_pd(pd_hi: dict, pd_lo: dict) -> dict:
        hi_rev, lo_rev = safe_float(pd_hi.get("total_rev")), safe_float(pd_lo.get("total_rev"))
        hi_op, lo_op = safe_float(pd_hi.get("total_op")), safe_float(pd_lo.get("total_op"))
        out_segs = []
        for cname in canonical_segs:
            sh, sl = find_seg(pd_hi, cname), find_seg(pd_lo, cname)
            rh, rl = (safe_float(sh.get("rev")) if sh else None), (safe_float(sl.get("rev")) if sl else None)
            oh, ol = (safe_float(sh.get("op")) if sh else None), (safe_float(sl.get("op")) if sl else None)
            out_segs.append({
                "name": cname,
                "rev": round(rh - rl, 2) if (rh is not None and rl is not None) else None,
                "op": round(oh - ol, 2) if (oh is not None and ol is not None) else None,
                "sub_segments": [],
            })
        return {
            "total_rev": round(hi_rev - lo_rev, 2) if (hi_rev is not None and lo_rev is not None) else None,
            "total_op": round(hi_op - lo_op, 2) if (hi_op is not None and lo_op is not None) else None,
            "segments": out_segs,
        }

    if f"{y2}.2Q" not in merged_q_solo and f"{fy1}.2Q누적" in merged_ytd and f"{y2}.1Q" in merged_q_solo:
        merged_q_solo[f"{y2}.2Q"] = subtract_pd(merged_ytd[f"{fy1}.2Q누적"], merged_q_solo[f"{y2}.1Q"])
    if f"{y2}.3Q" not in merged_q_solo and f"{fy1}.3Q누적" in merged_ytd and f"{fy1}.2Q누적" in merged_ytd:
        merged_q_solo[f"{y2}.3Q"] = subtract_pd(merged_ytd[f"{fy1}.3Q누적"], merged_ytd[f"{fy1}.2Q누적"])

    # 최종 periods 조합: 연간(오름차순) + 최신 FY1 누적(1개만)
    fy1_ytds = sorted([k for k in merged_ytd if k.startswith(f"{fy1}.")])
    latest_ytd_key = fy1_ytds[-1] if fy1_ytds else (f"{fy1}.1Q누적" if f"{y2}.1Q" in merged_q_solo else None)
    all_periods = list(ann_years_sorted)
    period_buckets: dict[str, dict] = dict(merged_annual)
    if latest_ytd_key:
        if latest_ytd_key in merged_ytd:
            all_periods.append(latest_ytd_key)
            period_buckets[latest_ytd_key] = merged_ytd[latest_ytd_key]
        elif f"{y2}.1Q" in merged_q_solo:
            all_periods.append(f"{fy1}.1Q")
            period_buckets[f"{fy1}.1Q"] = merged_q_solo[f"{y2}.1Q"]

    # 전사 매출/OP 시계열 조립 (DB_Financials_5Y 확정값 우선 교차보정)
    tot_rev_arr, tot_op_arr = [], []
    for pk in all_periods:
        anc = anchor_map.get(pk, {})
        pd = period_buckets[pk]
        r_v = anc.get("revenue") if anc.get("revenue") is not None else safe_float(pd.get("total_rev"))
        o_v = anc.get("op") if anc.get("op") is not None else safe_float(pd.get("total_op"))
        tot_rev_arr.append(round(r_v, 2) if r_v is not None else None)
        tot_op_arr.append(round(o_v, 2) if o_v is not None else None)

    # 대분류 및 하위 사업부 시계열 조립
    segments_out = []
    for cname in canonical_segs:
        raw_d = seg_desc_map.get(cname) or next(
            (v for k, v in seg_desc_map.items() if _norm_key(k) == _norm_key(cname)), {}
        )
        if isinstance(raw_d, list):
            desc_obj = {"bullets": raw_d, "sub_bullets": {}}
        elif isinstance(raw_d, str):
            desc_obj = {"bullets": [raw_d], "sub_bullets": {}}
        else:
            desc_obj = as_dict(raw_d)

        rev_arr, op_arr = [], []
        sub_names_order: list[str] = []
        sub_by_period: list[dict[str, dict]] = []

        for pk in all_periods:
            s_obj = find_seg(period_buckets[pk], cname)
            rev_arr.append(round(safe_float(s_obj.get("rev")), 2) if (s_obj and safe_float(s_obj.get("rev")) is not None) else None)
            op_arr.append(round(safe_float(s_obj.get("op")), 2) if (s_obj and safe_float(s_obj.get("op")) is not None) else None)
            s_map = {}
            for sub in as_list(s_obj.get("sub_segments") if s_obj else []):
                if not isinstance(sub, dict):
                    continue
                sn = str(sub.get("name", "")).strip()
                if sn:
                    if sn not in sub_names_order and len(sub_names_order) < 3:
                        sub_names_order.append(sn)
                    s_map[_norm_key(sn)] = sub
            sub_by_period.append(s_map)

        sub_out = []
        sub_desc_map = as_dict(desc_obj.get("sub_bullets"))
        for sn in sub_names_order:
            snk = _norm_key(sn)
            s_revs, s_ops = [], []
            for p_map in sub_by_period:
                so = p_map.get(snk)
                s_revs.append(round(safe_float(so.get("rev")), 2) if (so and safe_float(so.get("rev")) is not None) else None)
                s_ops.append(round(safe_float(so.get("op")), 2) if (so and safe_float(so.get("op")) is not None) else None)
            s_buls = sub_desc_map.get(sn) or next((v for k, v in sub_desc_map.items() if _norm_key(k) == snk), [])
            sub_out.append({
                "name": sn,
                "revenue": s_revs,
                "op": s_ops,
                "bullets": [str(x).strip() for x in as_list(s_buls) if str(x).strip()][:3],
            })

        segments_out.append({
            "name": cname,
            "revenue": rev_arr,
            "op": op_arr,
            "bullets": [str(x).strip() for x in as_list(desc_obj.get("bullets")) if str(x).strip()][:4],
            "sub_segments": sub_out,
        })

    # quarterly_segments 딕셔너리 변환
    q_seg_out = {}
    for qk, pd in merged_q_solo.items():
        anc = anchor_map.get(qk, {})
        smap = {}
        for cname in canonical_segs:
            so = find_seg(pd, cname)
            if so:
                smap[cname] = {"rev": safe_float(so.get("rev")), "op": safe_float(so.get("op"))}
        q_seg_out[qk] = {
            "total_rev": anc.get("revenue") if anc.get("revenue") is not None else safe_float(pd.get("total_rev")),
            "total_op": anc.get("op") if anc.get("op") is not None else safe_float(pd.get("total_op")),
            "segments": smap,
        }

    return {
        "unit": unit_target,
        "business_summary": business_summary or f"1. 동사의 사업구조는 {', '.join(canonical_segs)} 부문으로 구성된다.",
        "periods": all_periods,
        "total": {"revenue": tot_rev_arr, "op": tot_op_arr},
        "segments": segments_out,
        "quarterly_segments": q_seg_out,
        "notes": " / ".join(dict.fromkeys(n for n in notes_list if n))[:300],
    }


def extract_segment_drivers_with_gemini(
    company: str,
    market: str,
    bm_type: str,
    norm_data: dict,
    drv_text: str,
    model_candidates: list[str],
) -> dict:
    seg_names = [s["name"] for s in norm_data.get("segments", [])]
    prompt = f"""너는 기관 주식 리서치 애널리스트다. 아래 공시 원문(생산능력·가동률·설비투자·원재료·수주·MD&A)을 근거로 '{company}'(BM: {bm_type or '일반'})의 각 사업부별 매출·영업이익 변동 요인과 드라이버 라벨을 정리하라.

[대상 사업부 목록 (정확히 이 이름 사용)]
{json.dumps(seg_names, ensure_ascii=False)}

[작성 원칙]
1. 추상적 미사여구("높은 진입장벽", "강력한 경쟁력") 금지. 반드시 공시 원문에 나온 구체적 제품명·고객사·가동률(%)·원재료 단가 변동·투자액·계약 규모 등 **팩트 중심**으로 작성하라.
2. 공시에 기재되지 않은 항목은 지어내지 말고 간결히 생략하거나 "공시 미기재"로 처리하라.
3. 각 사업부별 시뮬레이터 드라이버 계산식(Q·P·C·F)용 짧은 한국어 라벨(6~12자 이내)과 추정 고정비 비중(fixed_cost_ratio: 0.15~0.75 사이 소수)을 제안하라.

[반드시 출력할 JSON 스키마]
{{
  "segments": [
    {{
      "name": "대상 사업부 목록의 정확한 이름",
      "key_checkpoint": "향후 추정 시 최우선 추적 선행 변수 1줄",
      "revenue_drivers": ["매출 변동 팩트 불릿 1", "팩트 불릿 2"],
      "margin_drivers": ["원가·고정비·가동률·환율 팩트 불릿 1", "팩트 불릿 2"],
      "capex_supply_risks": ["CAPEX·공급망·리스크 팩트 불릿 1"],
      "driver_labels": {{
        "q": "물량/가동률 라벨",
        "p": "판가/믹스 라벨",
        "c": "변동원가 라벨",
        "f": "고정비/감가 라벨"
      }},
      "fixed_cost_ratio": 0.45
    }}
  ]
}}

[공시 동인 원문 발췌]
{drv_text}
"""
    return call_gemini_json(prompt, model_candidates, label="drivers")


def merge_driver_insights(norm_data: dict, drv_json: dict) -> None:
    drv_json = as_dict(drv_json)
    by_name = {}
    for item in as_list(drv_json.get("segments")):
        if not isinstance(item, dict):
            continue
        k = _norm_key(item.get("name", ""))
        if k:
            by_name[k] = item

    for seg in as_list(as_dict(norm_data).get("segments")):
        if not isinstance(seg, dict):
            continue
        k = _norm_key(seg.get("name", ""))
        matched = by_name.get(k)
        if not matched:
            for mk, mv in by_name.items():
                if mk in k or k in mk:
                    matched = mv
                    break
        if matched:
            seg["key_checkpoint"] = str(matched.get("key_checkpoint", "")).strip()
            seg["revenue_drivers"] = [str(x).strip() for x in as_list(matched.get("revenue_drivers")) if str(x).strip()][:4]
            seg["margin_drivers"] = [str(x).strip() for x in as_list(matched.get("margin_drivers")) if str(x).strip()][:4]
            seg["capex_supply_risks"] = [str(x).strip() for x in as_list(matched.get("capex_supply_risks")) if str(x).strip()][:3]
            dl = as_dict(matched.get("driver_labels"))
            seg["driver_labels"] = {
                "q": str(dl.get("q") or "물량·가동률(Q)")[:18],
                "p": str(dl.get("p") or "판가·믹스(P)")[:18],
                "c": str(dl.get("c") or "원재료·변동비(C)")[:18],
                "f": str(dl.get("f") or "감가·고정비(F)")[:18],
            }
            fcr = safe_float(matched.get("fixed_cost_ratio"))
            seg["fixed_cost_ratio"] = round(max(0.10, min(0.80, fcr)), 2) if fcr is not None else 0.40


def reconcile_unit_scale(data: dict, annual_anchor: list[dict]) -> float:
    if not annual_anchor:
        return 1.0
    anchor_map = {str(r["period"]): r["revenue"] for r in annual_anchor if r.get("revenue") and r["revenue"] > 0}
    ratios = []
    for p, rev in zip(data.get("periods", []), data.get("total", {}).get("revenue", [])):
        if p in anchor_map and rev and rev > 0:
            ratios.append(anchor_map[p] / rev)
    if not ratios:
        return 1.0
    med = statistics.median(ratios)
    if 0.65 <= med <= 1.55:
        return 1.0
    exp = round(math.log10(med))
    if exp == 0 or abs(exp) > 4:
        return 1.0
    factor = 10.0 ** exp
    if 0.65 <= (med / factor) <= 1.55:
        print(f"  -> [SCALE FIX] Detected 10^{exp} unit mismatch (median ratio={med:.3f}); multiplying by {factor:g}")
        return factor
    return 1.0


def scale_all_numbers(data: dict, factor: float) -> None:
    if abs(factor - 1.0) < 1e-9:
        return

    def mul_arr(arr):
        return [round(v * factor, 2) if v is not None else None for v in arr]

    data["total"]["revenue"] = mul_arr(data["total"]["revenue"])
    data["total"]["op"] = mul_arr(data["total"]["op"])
    for seg in data.get("segments", []) or []:
        seg["revenue"] = mul_arr(seg["revenue"])
        seg["op"] = mul_arr(seg["op"])
        for sub in seg.get("sub_segments", []) or []:
            sub["revenue"] = mul_arr(sub["revenue"])
            sub["op"] = mul_arr(sub["op"])
    for qv in (data.get("quarterly_segments") or {}).values():
        if not isinstance(qv, dict):
            continue
        for k in ("total_rev", "total_op"):
            if qv.get(k) is not None:
                qv[k] = round(qv[k] * factor, 2)
        for sv in (qv.get("segments") or {}).values():
            if isinstance(sv, dict):
                for k in ("rev", "op"):
                    if sv.get(k) is not None:
                        sv[k] = round(sv[k] * factor, 2)


def dedupe_cross_segment_subs(segs: list[dict]) -> None:
    top_profiles = []
    for idx, s in enumerate(segs):
        nm = _norm_key(s.get("name", ""))
        vals = [v for v in s.get("revenue", []) if v is not None]
        top_profiles.append((idx, nm, vals[-1] if vals else None))

    for idx, seg in enumerate(segs):
        cleaned = []
        par_vals = [v for v in seg.get("revenue", []) if v is not None]
        par_last = par_vals[-1] if par_vals else None
        for sub in as_list(seg.get("sub_segments"))[:3]:
            if not isinstance(sub, dict):
                continue
            sub_nm = _norm_key(sub.get("name", ""))
            sub_rev_arr = sub.get("revenue", [])
            sub_vals = [v for v in sub_rev_arr if v is not None]
            sub_last = sub_vals[-1] if sub_vals else None
            if not sub_vals:
                continue
            # 최근 2개 기간 모두 null인 폐지·단종 하위 사업부 자동 제외
            if len(sub_rev_arr) >= 2 and all(v is None for v in sub_rev_arr[-2:]):
                continue
            is_dup_other = False
            for o_idx, o_nm, o_last in top_profiles:
                if o_idx == idx:
                    continue
                if o_nm and (o_nm in sub_nm or sub_nm in o_nm):
                    is_dup_other = True
                    break
                if (
                    sub_last is not None
                    and o_last is not None
                    and o_last > 0
                    and abs(sub_last - o_last) / o_last < 0.08
                    and ("디스플레이" in sub_nm or "display" in sub_nm or "sdc" in sub_nm or "harman" in sub_nm)
                ):
                    is_dup_other = True
                    break
            if not is_dup_other:
                cleaned.append(sub)
        if len(cleaned) == 1:
            sv = [v for v in cleaned[0]["revenue"] if v is not None]
            if sv and par_last and abs(sv[-1] - par_last) / max(abs(par_last), 1.0) < 0.12:
                cleaned = []
        seg["sub_segments"] = cleaned


def normalize_and_validate(data: dict, fin_hist: dict, currency: str, start_year: int = 2020) -> tuple[dict, str]:
    data = as_dict(data)
    raw_periods = [str(p).strip() for p in as_list(data.get("periods"))]
    raw_n = len(raw_periods)
    if raw_n == 0:
        raise RuntimeError("No periods extracted.")

    keep_idx = [
        i for i, p in enumerate(raw_periods)
        if not re.match(r"^(20\d{2})", p) or int(re.match(r"^(20\d{2})", p).group(1)) >= start_year
    ] or list(range(raw_n))

    periods = [raw_periods[i] for i in keep_idx]
    data["periods"] = periods
    n = len(periods)

    def pad_trim(arr):
        arr = arr if isinstance(arr, list) else []
        full = [safe_float(arr[i]) if i < len(arr) else None for i in range(raw_n)]
        return [round(full[i], 2) if full[i] is not None else None for i in keep_idx]

    tot = as_dict(data.get("total"))
    data["total"] = tot
    tot["revenue"] = pad_trim(tot.get("revenue"))
    tot["op"] = pad_trim(tot.get("op"))

    segs = [s for s in as_list(data.get("segments")) if isinstance(s, dict)]
    data["segments"] = segs
    for seg in segs:
        seg["revenue"] = pad_trim(seg.get("revenue"))
        seg["op"] = pad_trim(seg.get("op"))
        clean_subs = [sub for sub in as_list(seg.get("sub_segments")) if isinstance(sub, dict)][:3]
        seg["sub_segments"] = clean_subs
        for sub in clean_subs:
            sub["revenue"] = pad_trim(sub.get("revenue"))
            sub["op"] = pad_trim(sub.get("op"))

    # quarterly_segments 숫자 정제
    clean_qseg = {}
    for qk, qv in (data.get("quarterly_segments") or {}).items():
        if not isinstance(qv, dict):
            continue
        m = re.search(r"(\d{2,4})[\.\-_]?Q?([1-4])Q?", str(qk).upper())
        if not m:
            continue
        norm_qk = f"{m.group(1)[-2:]}.{m.group(2)}Q"
        smap = {}
        for sk, sv in (qv.get("segments") or {}).items():
            if isinstance(sv, dict):
                smap[str(sk).strip()] = {"rev": safe_float(sv.get("rev")), "op": safe_float(sv.get("op"))}
        clean_qseg[norm_qk] = {
            "total_rev": safe_float(qv.get("total_rev")),
            "total_op": safe_float(qv.get("total_op")),
            "segments": smap,
        }
    data["quarterly_segments"] = clean_qseg

    # 1) 10^k 단위 착오 자동 교정
    fix_factor = reconcile_unit_scale(data, fin_hist.get("annual", []))
    scale_all_numbers(data, fix_factor)

    # 2) 대형주 단위 자동 승격 (억원 -> 조원, $M -> $B)
    base_unit = "억원" if currency == "KRW" else "$M"
    data["unit"] = base_unit
    valid_revs = [v for v in tot["revenue"] if v is not None and v > 0]
    max_rev = max(valid_revs) if valid_revs else 0.0
    if currency == "KRW" and max_rev >= 100000.0:
        scale_all_numbers(data, 1.0 / 10000.0)
        data["unit"] = "조원"
    elif currency != "KRW" and max_rev >= 10000.0:
        scale_all_numbers(data, 1.0 / 1000.0)
        data["unit"] = "$B"

    # 2.5) 단일 연도 10배 자릿수 오타 보정 (예: Harman 2021년 94.2조 -> 9.42조, 초고성장주 최신연도 오탐 방지)
    def fix_isolated_10x(arr: list, is_top_seg: bool = False, parent_arr: list | None = None):
        valid_pts = [(idx, v) for idx, v in enumerate(arr) if v is not None and v > 0]
        if len(valid_pts) < 3:
            return
        vals_only = [v for _, v in valid_pts]
        med = statistics.median(vals_only)
        if med <= 0:
            return
        for pos, (idx, v) in enumerate(valid_pts):
            neighbors = []
            if pos > 0:
                neighbors.append(valid_pts[pos - 1][1])
            if pos + 1 < len(valid_pts):
                neighbors.append(valid_pts[pos + 1][1])
            ref = max(neighbors) if neighbors else med
            if not (ref > 0 and v >= ref * 4.5 and 0.45 * med <= (v / 10.0) <= 1.8 * med):
                continue
            if is_top_seg:
                # 1/10 축소 시 부문 합계와 전사 매출 괴리가 오히려 커지면 실제 초고성장(예: NBIS)이므로 보정 제외
                t_r = tot["revenue"][idx] if idx < len(tot["revenue"]) else None
                if t_r and t_r > 0:
                    s_sum = sum(s["revenue"][idx] for s in segs if s["revenue"][idx] is not None)
                    err_before = abs(s_sum - t_r)
                    err_after = abs((s_sum - v + v / 10.0) - t_r)
                    if err_after >= err_before * 0.7:
                        continue
            elif parent_arr is not None and idx < len(parent_arr):
                p_v = parent_arr[idx]
                if p_v is not None and p_v > 0 and v <= p_v * 1.15:
                    continue
            print(f"  -> [CELL SCALE FIX] Isolated 10x typo at idx={idx}: {v} -> {round(v / 10.0, 2)}")
            arr[idx] = round(v / 10.0, 2)

    for seg in segs:
        fix_isolated_10x(seg["revenue"], is_top_seg=True)
        for sub in seg.get("sub_segments") or []:
            fix_isolated_10x(sub["revenue"], is_top_seg=False, parent_arr=seg["revenue"])

    # 3) 타 사업부 중복 종속 제거
    dedupe_cross_segment_subs(segs)

    # 4) OPM & 매출 비중 계산 + 교차검증(부문 OP 합 vs 전사 OP / 인접 연도 중복 복사 감지)
    tot["opm"] = [
        round((o / r) * 100.0, 1) if (r and r > 0 and o is not None) else None
        for r, o in zip(tot["revenue"], tot["op"])
    ]
    seg_sums = [
        sum(s["revenue"][i] for s in segs if s["revenue"][i] is not None)
        if any(s["revenue"][i] is not None for s in segs) else None
        for i in range(n)
    ]
    seg_op_sums = [
        sum(s["op"][i] for s in segs if s["op"][i] is not None)
        if any(s["op"][i] is not None for s in segs) else None
        for i in range(n)
    ]
    denoms = [
        tot["revenue"][i] if (tot["revenue"][i] and tot["revenue"][i] > 0) else seg_sums[i]
        for i in range(n)
    ]
    for seg in segs:
        seg["share"] = [
            round((v / d) * 100.0, 1) if (v is not None and d and d > 0) else None
            for v, d in zip(seg["revenue"], denoms)
        ]
        seg["opm"] = [
            round((o / r) * 100.0, 1) if (r and r > 0 and o is not None) else None
            for r, o in zip(seg["revenue"], seg["op"])
        ]
        for sub in seg.get("sub_segments") or []:
            sub["share"] = [
                round((v / d) * 100.0, 1) if (v is not None and d and d > 0) else None
                for v, d in zip(sub["revenue"], denoms)
            ]

    warnings_list = []
    if seg_sums[-1] is not None and tot["revenue"][-1] and tot["revenue"][-1] > 0:
        rev_diff = abs(seg_sums[-1] - tot["revenue"][-1]) / tot["revenue"][-1] * 100.0
        if rev_diff > 18.0:
            warnings_list.append(f"매출 괴리 {rev_diff:.1f}%")
    if seg_op_sums[-1] is not None and tot["op"][-1] and abs(tot["op"][-1]) > 0.1:
        op_diff = abs(seg_op_sums[-1] - tot["op"][-1]) / abs(tot["op"][-1]) * 100.0
        if op_diff > 15.0:
            warnings_list.append(f"OP 합계 괴리 {op_diff:.1f}%")
    # 인접 연도 중복 복사 감지
    for i in range(1, n):
        if re.fullmatch(r"20\d{2}", periods[i]) and re.fullmatch(r"20\d{2}", periods[i - 1]):
            same_cnt = sum(
                1 for s in segs
                if s["revenue"][i] is not None and s["revenue"][i] == s["revenue"][i - 1]
            )
            if len(segs) >= 2 and same_cnt == len(segs):
                warnings_list.append(f"{periods[i-1]}/{periods[i]} 동일 복사 의심")

    if warnings_list:
        status = f"⚠️ 검수 권장 ({', '.join(warnings_list)})"
    else:
        rev_diff = (
            abs(seg_sums[-1] - tot["revenue"][-1]) / tot["revenue"][-1] * 100.0
            if (seg_sums[-1] is not None and tot["revenue"][-1]) else 0.0
        )
        op_diff = (
            abs(seg_op_sums[-1] - tot["op"][-1]) / abs(tot["op"][-1]) * 100.0
            if (seg_op_sums[-1] is not None and tot["op"][-1]) else 0.0
        )
        status = f"정합성 통과 (매출차이 {rev_diff:.1f}% · OP차이 {op_diff:.1f}%)"

    return data, status


# ---------------------------------------------------------------------------
# 3-1. 전사 2단 & 사업부 계층 차트 HTML 생성 (100vh 유동 맞춤, 스크롤바 0%)
# ---------------------------------------------------------------------------
COMMON_CHART_JS = r"""
function hexToRgba(hex, alpha) {
  const h = (hex || '#60a5fa').replace('#', '');
  return `rgba(${parseInt(h.substring(0,2),16)||96},${parseInt(h.substring(2,4),16)||165},${parseInt(h.substring(4,6),16)||250},${alpha})`;
}
function fmtVal(v, unit) {
  if (v === null || v === undefined) return "";
  const s = Math.abs(v) >= 1000
    ? v.toLocaleString('en-US', { maximumFractionDigits: 0 })
    : v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  return unit === "%" ? s + "%" : s;
}
function renderCardPlot(cardIdx, tabIdx) {
  document.querySelectorAll('.tab-btn[data-card="' + cardIdx + '"]').forEach(btn => {
    btn.classList.toggle('active', Number(btn.dataset.tab) === tabIdx);
  });
  const t = CARDS[cardIdx].tabs[tabIdx];
  const valid = t.values.filter(v => v !== null && v !== undefined);
  const minV = valid.length ? Math.min(0, ...valid) : 0;
  const maxV = valid.length ? Math.max(...valid) : 10;
  const span = Math.max(Math.abs(maxV - minV), 1);
  const trace = {
    x: X_IDX, y: t.values, type: 'scatter', mode: 'lines+markers+text',
    text: t.values.map(v => fmtVal(v, t.unit)), textposition: 'top center',
    textfont: { size: 10.5, color: '#e5e7eb' }, cliponaxis: false,
    fill: 'tozeroy', fillcolor: hexToRgba(t.color, 0.13),
    line: { color: t.color, width: 2.2, shape: 'linear' },
    marker: { size: 5.5, color: t.color, line: { color: '#1d1d1d', width: 1.5 } },
    customdata: PERIODS,
    hovertemplate: '%{customdata}<br><b>' + t.label + '</b>: %{y:,.1f} ' + t.unit + '<extra></extra>'
  };
  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 46, r: 28, t: 18, b: 26 },
    xaxis: {
      tickmode: 'array', tickvals: X_IDX, ticktext: PERIODS,
      range: [-0.45, Math.max(PERIODS.length - 0.55, 0.55)],
      showgrid: false, zeroline: false, tickfont: { size: 10, color: '#9ca3af' },
      linecolor: 'rgba(156,163,175,0.2)'
    },
    yaxis: {
      range: [minV < 0 ? minV - span * 0.22 : 0, maxV + span * 0.28],
      showgrid: true, gridcolor: 'rgba(156,163,175,0.11)',
      zeroline: true, zerolinecolor: 'rgba(156,163,175,0.26)',
      tickfont: { size: 10, color: '#9ca3af' }, ticksuffix: t.unit === '%' ? '%' : ''
    },
    showlegend: false
  };
  Plotly.react('plot-' + cardIdx, [trace], layout, { displayModeBar: false, responsive: true });
}
CARDS.forEach((_, i) => renderCardPlot(i, 0));
window.addEventListener('resize', () => CARDS.forEach((_, i) => Plotly.Plots.resize('plot-' + i)));
"""


def card_markup(card_idx: int, card: dict, extra_cls: str = "") -> str:
    safe_title = html_lib.escape(str(card["title"]))
    btns = "".join(
        f'<button class="tab-btn{" active" if ti == 0 else ""}" data-card="{card_idx}" data-tab="{ti}" '
        f'onclick="renderCardPlot({card_idx},{ti})">{html_lib.escape(t["label"])}</button>'
        for ti, t in enumerate(card["tabs"])
    )
    return (
        f'<div class="card {extra_cls}"><div class="hdr">'
        f'<div class="title-wrap"><span class="title">{safe_title}</span></div>'
        f'<div class="tabs">{btns}</div></div>'
        f'<div class="plot" id="plot-{card_idx}"></div></div>'
    )


def render_overview_html(cards: list[dict], periods: list[str], out_path: Path, ts_ver: str) -> None:
    page_html = f"""<!doctype html><!-- ver:{ts_ver} --><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>
*{{box-sizing:border-box;}} html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#191919;color:#e5e7eb;font-family:Inter,-apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo','Malgun Gothic',sans-serif;}}
.row{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;width:100%;height:100vh;padding:8px 10px;}}
.card{{background:#1e1e1e;border:1px solid #2b2b2b;border-radius:10px;padding:10px 12px 6px 12px;display:flex;flex-direction:column;min-height:0;}}
.hdr{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:2px;flex-shrink:0;}}
.title-wrap{{display:flex;align-items:baseline;gap:6px;min-width:0;}}
.title{{font-size:13.5px;font-weight:700;color:#f3f4f6;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.tabs{{display:flex;gap:5px;flex-shrink:0;}}
.tab-btn{{background:#262626;color:#9ca3af;border:1px solid #374151;border-radius:6px;padding:2px 9px;font-size:11px;font-weight:600;cursor:pointer;}}
.tab-btn.active{{background:#334155;color:#f8fafc;border-color:#60a5fa;}}
.plot{{flex:1;width:100%;min-height:0;}}
</style></head><body><div class="row">{"".join(card_markup(i, c) for i, c in enumerate(cards))}</div>
<script>const PERIODS={json.dumps(periods,ensure_ascii=False)};const CARDS={json.dumps(cards,ensure_ascii=False)};const X_IDX=PERIODS.map((_,i)=>i);{COMMON_CHART_JS}</script></body></html>"""
    out_path.write_text(page_html, encoding="utf-8")


def render_segment_hierarchy_html(
    parent_card: dict, child_cards: list[dict], periods: list[str], out_path: Path, ts_ver: str
) -> None:
    all_cards = [parent_card] + child_cards
    sub_html = ""
    if child_cards:
        inner = "".join(card_markup(i + 1, c, "child-card") for i, c in enumerate(child_cards))
        sub_html = (
            f'<div class="sub-wrap"><div class="sub-hdr">└ 하위 세부 사업부문</div>'
            f'<div class="sub-grid" style="grid-template-columns:repeat({len(child_cards)},minmax(0,1fr));">{inner}</div></div>'
        )
    page_html = f"""<!doctype html><!-- ver:{ts_ver} --><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>
*{{box-sizing:border-box;}} html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#191919;color:#e5e7eb;font-family:Inter,-apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo','Malgun Gothic',sans-serif;}}
.page{{display:flex;flex-direction:column;gap:8px;width:100%;height:100vh;padding:8px 10px;}}
.card{{background:#1e1e1e;border:1px solid #2b2b2b;border-radius:10px;padding:9px 12px 5px 12px;display:flex;flex-direction:column;min-height:0;}}
.parent-card{{flex:1.05;}} .sub-wrap{{flex:1;min-height:0;display:flex;flex-direction:column;margin-left:12px;padding-left:12px;border-left:2px solid #3f3f46;}}
.sub-hdr{{font-size:11px;font-weight:600;color:#9ca3af;margin-bottom:5px;flex-shrink:0;}}
.sub-grid{{flex:1;min-height:0;display:grid;gap:10px;}} .child-card{{background:#1b1b1b;border-color:#27272a;}}
.hdr{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:2px;flex-shrink:0;}}
.title-wrap{{display:flex;align-items:baseline;gap:6px;min-width:0;}}
.title{{font-size:13px;font-weight:700;color:#f3f4f6;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.tabs{{display:flex;gap:5px;flex-shrink:0;}}
.tab-btn{{background:#262626;color:#9ca3af;border:1px solid #374151;border-radius:6px;padding:2px 8px;font-size:10.5px;font-weight:600;cursor:pointer;}}
.tab-btn.active{{background:#334155;color:#f8fafc;border-color:#60a5fa;}}
.plot{{flex:1;width:100%;min-height:0;}}
</style></head><body><div class="page">{card_markup(0, parent_card, "parent-card")}{sub_html}</div>
<script>const PERIODS={json.dumps(periods,ensure_ascii=False)};const CARDS={json.dumps(all_cards,ensure_ascii=False)};const X_IDX=PERIODS.map((_,i)=>i);{COMMON_CHART_JS}</script></body></html>"""
    out_path.write_text(page_html, encoding="utf-8")


# ---------------------------------------------------------------------------
# 3-2. 하이브리드 분기-연간 이익 추정 시뮬레이터 (Payload 빌더 + HTML 템플릿)
# ---------------------------------------------------------------------------
def build_forecast_payload(
    name: str,
    market: str,
    ticker: str,
    currency: str,
    company_props: dict,
    data: dict,
    fin_hist: dict,
    naver_cons: dict | None = None,
) -> dict:
    naver_cons = naver_cons or {"annual": {}, "quarterly": {}}
    unit = data.get("unit", "억원" if currency == "KRW" else "$M")
    unit_mult_map = {"억원": 1e8, "조원": 1e12, "$M": 1e6, "$B": 1e9}
    unit_mult = unit_mult_map.get(unit, 1e8 if currency == "KRW" else 1e6)

    def from_b(val_b: float | None) -> float | None:
        return round(val_b * 1e9 / unit_mult, 2) if val_b is not None else None

    def from_eok(val_eok: float | None) -> float | None:
        return round(val_eok * 1e8 / unit_mult, 2) if val_eok is not None else None

    # 1) 과거 연간 실적 시계열 정리
    periods = data["periods"]
    ann_indices = [i for i, p in enumerate(periods) if re.fullmatch(r"20\d{2}", p)]
    base_year = int(periods[ann_indices[-1]]) if ann_indices else (
        fin_hist["annual"][-1]["year"] if fin_hist["annual"] else datetime.now(KST).year - 1
    )
    fy1, fy2, fy3 = base_year + 1, base_year + 2, base_year + 3

    hist_ann_map = {str(r["year"]): r for r in fin_hist.get("annual", [])}
    hist_annual = []
    for i in ann_indices:
        yr_s = periods[i]
        hr = hist_ann_map.get(yr_s, {})
        rev = data["total"]["revenue"][i] if data["total"]["revenue"][i] is not None else from_b(hr.get("rev_b"))
        op = data["total"]["op"][i] if data["total"]["op"][i] is not None else from_b(hr.get("op_b"))
        eps = hr.get("eps")
        hist_annual.append({"period": yr_s, "rev": rev, "op": op, "eps": round(eps, 2) if eps is not None else None})

    # 2) 주식수 · 주가 · 밸류에이션 기준 추정
    price = get_num(company_props, "Price") or 0.0
    mcap_b = get_num(company_props, "Market_Cap_B") or get_num(company_props, "Market_Cap_USD_B")
    shares = None
    for r in reversed(fin_hist.get("annual", [])):
        if r.get("ni_b") and r.get("eps") and abs(r["eps"]) > 1e-6:
            cand = abs(r["ni_b"] * 1e9 / r["eps"])
            if cand > 1e4:
                shares = cand
                break
    if shares is None and mcap_b and price > 0:
        shares = (mcap_b * 1e9) / price
    if shares is None:
        shares = 1e8

    # 유효세율 (최근 흑자 연도 기준, 15~28% 범위)
    tax_rate = 22.0
    for r in reversed(fin_hist.get("annual", [])):
        if r.get("op_b") and r["op_b"] > 0 and r.get("ni_b") is not None:
            implied = (1.0 - r["ni_b"] / r["op_b"]) * 100.0
            if 10.0 <= implied <= 35.0:
                tax_rate = round(max(15.0, min(28.0, implied)), 1)
                break

    # 내부거래/기타 매출 조정비율 (%)
    segs = data.get("segments", []) or []
    base_idx = ann_indices[-1] if ann_indices else len(periods) - 1
    base_tot_rev = data["total"]["revenue"][base_idx] or 0.0
    if not segs:
        segs = [{
            "name": "전사 합계",
            "revenue": data["total"]["revenue"],
            "op": data["total"]["op"],
        }]
    base_seg_sum = sum((s["revenue"][base_idx] or 0.0) for s in segs)
    elim_pct = 0.0
    if base_seg_sum > 0 and base_tot_rev > 0:
        elim_pct = round(max(-35.0, min(10.0, ((base_tot_rev - base_seg_sum) / base_seg_sum) * 100.0)), 1)

    # 3) 과거 분기 실적 + FY1 확정 분기 파악
    qtr_map: dict[str, dict] = {}
    for r in fin_hist.get("quarterly", []):
        qtr_map[r["period"]] = {
            "period": r["period"],
            "year": r["year"],
            "q": r["q"],
            "rev": from_b(r["rev_b"]),
            "op": from_b(r["op_b"]),
            "eps": round(r["eps"], 2) if r.get("eps") is not None else None,
            "is_actual": True,
        }
    for qk, qv in (naver_cons.get("quarterly") or {}).items():
        if not qv.get("is_est") and qk not in qtr_map and qv.get("rev_eok") is not None:
            qtr_map[qk] = {
                "period": qk,
                "year": qv["year"],
                "q": qv["q"],
                "rev": from_eok(qv.get("rev_eok")),
                "op": from_eok(qv.get("op_eok")),
                "eps": round(qv["eps"], 2) if qv.get("eps") is not None else None,
                "is_actual": True,
            }

    fy1_max_q = 0
    for qd in qtr_map.values():
        if qd["year"] == fy1 and qd.get("rev") is not None:
            fy1_max_q = max(fy1_max_q, qd["q"])
    for p in periods:
        m = re.match(rf"^{fy1}\.([1-4])Q", p)
        if m:
            fy1_max_q = max(fy1_max_q, int(m.group(1)))
    if fy1_max_q >= 4:
        fy1_max_q = 3

    locked_q_keys = [f"{str(fy1)[2:]}.{q}Q" for q in range(1, fy1_max_q + 1)]
    forecast_q_keys = (
        [f"{str(fy1)[2:]}.{q}Q" for q in range(fy1_max_q + 1, 5)]
        + [f"{str(fy2)[2:]}.{q}Q" for q in range(1, 5)]
    )

    prev_q_keys = [f"{str(base_year)[2:]}.{q}Q" for q in range(1, 5)]
    hist_quarters = []
    for qk in prev_q_keys + locked_q_keys:
        if qk in qtr_map:
            hist_quarters.append(qtr_map[qk])

    prev_q_revs = [qtr_map[k]["rev"] for k in prev_q_keys if k in qtr_map and (qtr_map[k]["rev"] or 0) > 0]
    if len(prev_q_revs) == 4 and sum(prev_q_revs) > 0:
        seasonality = [round(v / sum(prev_q_revs), 4) for v in prev_q_revs]
    else:
        seasonality = [0.25, 0.25, 0.25, 0.25]

    seg_meta = []
    latest_seg_revs = []
    for s in segs:
        r_latest = next((v for v in reversed(s["revenue"]) if v is not None and v > 0), 1.0)
        r_base = s["revenue"][base_idx] if (base_idx < len(s["revenue"]) and s["revenue"][base_idx] is not None) else r_latest
        op_latest = next((v for v in reversed(s["op"]) if v is not None), None)
        op_base = s["op"][base_idx] if (base_idx < len(s["op"]) and s["op"][base_idx] is not None) else op_latest
        opm_def = round((op_latest / r_latest) * 100.0, 1) if (op_latest is not None and r_latest > 0) else (
            round((op_base / r_base) * 100.0, 1) if (op_base is not None and r_base > 0) else 10.0
        )
        opm_def = max(-40.0, min(75.0, opm_def))
        latest_seg_revs.append(r_latest)
        seg_meta.append({
            "name": s["name"],
            "base_annual_rev": round(r_base, 2),
            "base_annual_op": round(op_base, 2) if op_base is not None else round(r_base * opm_def / 100.0, 2),
            "default_opm": opm_def,
            "checkpoint": s.get("key_checkpoint", ""),
            "labels": s.get("driver_labels") or {
                "q": "물량·가동률(Q)", "p": "판가·믹스(P)", "c": "원재료·변동비(C)", "f": "감가·고정비(F)"
            },
            "fixed_cost_ratio": s.get("fixed_cost_ratio", 0.40),
        })
    sum_latest_seg = sum(latest_seg_revs) or 1.0
    seg_weights = [r / sum_latest_seg for r in latest_seg_revs]

    # 4) 분기별 사업부 Baseline (전년 4개 분기 + FY1 확정 분기) 생성
    q_seg_extracted = data.get("quarterly_segments") or {}
    elim_factor = 1.0 + elim_pct / 100.0

    def match_qseg_entry(q_dict: dict, seg_name: str) -> dict | None:
        if not q_dict:
            return None
        target = re.sub(r"\s+", "", seg_name).lower()
        for k, v in (q_dict.get("segments") or {}).items():
            kn = re.sub(r"\s+", "", k).lower()
            if kn == target or kn in target or target in kn:
                return v
        return None

    def make_quarter_seg_rows(qk: str, is_locked: bool) -> dict:
        tot_info = qtr_map.get(qk, {})
        ext_q = q_seg_extracted.get(qk, {})
        tot_rev = tot_info.get("rev") or ext_q.get("total_rev")
        tot_op = tot_info.get("op") if tot_info.get("op") is not None else ext_q.get("total_op")

        if tot_rev is None:
            q_idx = int(qk.split(".")[1][0]) - 1
            tot_rev = round((base_tot_rev or sum_latest_seg) * seasonality[q_idx], 2)
        if tot_op is None:
            tot_op = round(tot_rev * 0.12, 2)

        rows = []
        used_extracted = 0
        for s_idx, sm in enumerate(seg_meta):
            ent = match_qseg_entry(ext_q, sm["name"]) if is_locked else None
            if ent and ent.get("rev") is not None and ent["rev"] > 0:
                rv = round(ent["rev"], 2)
                op_v = round(ent["op"], 2) if ent.get("op") is not None else round(rv * sm["default_opm"] / 100.0, 2)
                opm_v = round((op_v / rv) * 100.0, 1) if rv > 0 else 0.0
                used_extracted += 1
            else:
                gross_tot = tot_rev / max(0.5, elim_factor)
                rv = round(gross_tot * seg_weights[s_idx], 2)
                opm_v = sm["default_opm"]
                op_v = round(rv * opm_v / 100.0, 2)
            rows.append({"rev": rv, "op": op_v, "opm": opm_v})

        if used_extracted < len(seg_meta) and tot_op is not None and sum(r["rev"] for r in rows) > 0:
            cur_op = sum(r["op"] for r in rows)
            delta_op = tot_op - cur_op
            for s_idx, r in enumerate(rows):
                r["op"] = round(r["op"] + delta_op * seg_weights[s_idx], 2)
                r["opm"] = round((r["op"] / r["rev"]) * 100.0, 1) if r["rev"] > 0 else 0.0

        return {
            "period": qk,
            "locked": is_locked,
            "split_estimated": used_extracted < len(seg_meta),
            "actual_tot_rev": tot_rev,
            "actual_tot_op": tot_op,
            "segments": rows,
        }

    prior_q_baseline = {qk: make_quarter_seg_rows(qk, is_locked=False) for qk in prev_q_keys}
    locked_q_data = {qk: make_quarter_seg_rows(qk, is_locked=True) for qk in locked_q_keys}

    # 5) 컨센서스 데이터 취합 (DB_Companies_Master + 네이버 연간/분기)
    cons_eps_fy1 = get_num(company_props, "Cons_EPS_FY1")
    cons_eps_fy2 = get_num(company_props, "Cons_EPS_FY2")
    cons_rev_g = get_num(company_props, "Cons_Rev_Growth")
    cons_tp = naver_cons.get("target_price") or get_num(company_props, "Cons_TP")
    fwd_per = get_num(company_props, "Fwd_PER")
    bps_cur = get_num(company_props, "My_BPS_FY1") or (fin_hist["annual"][-1].get("bps") if fin_hist["annual"] else None)

    nav_ann = naver_cons.get("annual") or {}
    cons_annual = {}
    for idx_y, yr in enumerate((fy1, fy2, fy3)):
        ys = str(yr)
        nv = nav_ann.get(ys, {})
        c_rev = from_eok(nv.get("rev_eok"))
        c_op = from_eok(nv.get("op_eok"))
        c_eps = nv.get("eps")
        if idx_y == 0:
            if c_eps is None and cons_eps_fy1 is not None:
                c_eps = cons_eps_fy1
            if c_rev is None and cons_rev_g is not None and base_tot_rev > 0:
                c_rev = round(base_tot_rev * (1.0 + cons_rev_g), 2)
            if c_op is None and c_eps is not None and shares > 0:
                tax_div = max(0.5, 1.0 - tax_rate / 100.0) if c_eps >= 0 else 1.0
                c_op = round((c_eps * shares / tax_div) / unit_mult, 2)
        elif idx_y == 1:
            if c_eps is None and cons_eps_fy2 is not None:
                c_eps = cons_eps_fy2
            if c_op is None and c_eps is not None and shares > 0:
                tax_div = max(0.5, 1.0 - tax_rate / 100.0) if c_eps >= 0 else 1.0
                c_op = round((c_eps * shares / tax_div) / unit_mult, 2)
            if c_rev is None and c_op is not None and cons_annual.get(str(fy1), {}).get("rev") and cons_annual[str(fy1)].get("op"):
                prev_opm = cons_annual[str(fy1)]["op"] / max(0.01, cons_annual[str(fy1)]["rev"])
                if prev_opm > 0.03:
                    c_rev = round(c_op / prev_opm, 2)
        cons_annual[ys] = {
            "rev": c_rev,
            "op": c_op,
            "opm": round((c_op / c_rev) * 100.0, 1) if (c_rev and c_rev > 0 and c_op is not None) else None,
            "eps": round(c_eps, 2) if c_eps is not None else None,
        }

    cons_quarterly = {}
    for qk, qv in (naver_cons.get("quarterly") or {}).items():
        if qv.get("is_est") or qk in forecast_q_keys:
            r_v = from_eok(qv.get("rev_eok"))
            o_v = from_eok(qv.get("op_eok"))
            cons_quarterly[qk] = {
                "rev": r_v,
                "op": o_v,
                "opm": round((o_v / r_v) * 100.0, 1) if (r_v and r_v > 0 and o_v is not None) else None,
                "eps": round(qv["eps"], 2) if qv.get("eps") is not None else None,
            }

    raw_val_method = get_text(company_props, "Val_Method") or "Fwd PER"
    if raw_val_method in ("Fwd PER", "Fwd PBR", "Fwd PSR"):
        val_method = raw_val_method
    elif raw_val_method == "Manual TP" and (cons_eps_fy1 is None or cons_eps_fy1 <= 0.5):
        val_method = "Fwd PSR"
    else:
        val_method = "Fwd PER"

    def_mult = get_num(company_props, "Target_Multiple")
    if not def_mult or def_mult <= 0:
        if val_method == "Fwd PSR":
            base_sps = (base_tot_rev * unit_mult / shares) if (base_tot_rev > 0 and shares > 0) else 0.0
            cand_psr = round(price / base_sps, 1) if (price > 0 and base_sps > 0) else None
            def_mult = cand_psr if (cand_psr and 0.5 <= cand_psr <= 30.0) else 8.0
        else:
            cand_m = None
            if cons_tp and cons_eps_fy1 and cons_eps_fy1 > 0:
                ratio_m = round(cons_tp / cons_eps_fy1, 1)
                if 2.0 <= ratio_m <= 80.0:
                    cand_m = ratio_m
            if cand_m is None and fwd_per and 2.0 <= fwd_per <= 80.0:
                cand_m = round(fwd_per, 1)
            def_mult = cand_m if cand_m is not None else (12.0 if currency == "KRW" else 20.0)

    last_actual_q = locked_q_data[locked_q_keys[-1]] if locked_q_keys else prior_q_baseline[prev_q_keys[-1]]
    init_forecast_q = {}
    for qk in forecast_q_keys:
        init_forecast_q[qk] = [
            {
                "rev": r["rev"],
                "opm": r["opm"],
                "q": 0.0,
                "p": 0.0,
                "c": 0.0,
                "f": 0.0,
                "fixedRatio": round(seg_meta[i]["fixed_cost_ratio"] * 100.0, 0),
            }
            for i, r in enumerate(last_actual_q["segments"])
        ]

    init_fy3 = [
        {
            "rev": round(last_actual_q["segments"][i]["rev"] * 4.0 * 1.05, 2),
            "opm": last_actual_q["segments"][i]["opm"],
            "q": 3.0,
            "p": 2.0,
            "c": 1.0,
            "f": 2.0,
            "fixedRatio": round(seg_meta[i]["fixed_cost_ratio"] * 100.0, 0),
        }
        for i in range(len(seg_meta))
    ]

    return {
        "name": name,
        "market": market,
        "ticker": ticker,
        "currency": currency,
        "unit": unit,
        "unitMult": unit_mult,
        "price": price,
        "shares": shares,
        "bps": bps_cur,
        "taxRate": tax_rate,
        "elimPct": elim_pct,
        "valMethod": val_method,
        "defaultMultiple": round(def_mult, 2),
        "consTP": cons_tp,
        "baseYear": base_year,
        "fy1": fy1,
        "fy2": fy2,
        "fy3": fy3,
        "histAnnual": hist_annual,
        "histQuarters": hist_quarters,
        "lockedQKeys": locked_q_keys,
        "forecastQKeys": forecast_q_keys,
        "fy3Key": f"{fy3}E",
        "seasonality": seasonality,
        "segments": seg_meta,
        "priorQBaseline": prior_q_baseline,
        "lockedQData": locked_q_data,
        "initForecastQ": init_forecast_q,
        "initFy3": init_fy3,
        "consAnnual": cons_annual,
        "consQuarterly": cons_quarterly,
    }


FORECAST_HTML_TEMPLATE = r"""<!doctype html>
<!-- ver:__TS_VER__ -->
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; min-height: 100%; overflow-x: hidden;
    background: #191919; color: #e5e7eb;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
  }
  .wrap { display: flex; flex-direction: column; gap: 10px; padding: 10px 12px 14px 12px; width: 100%; }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding-bottom: 6px; border-bottom: 1px solid #2b2b2b; }
  .tb-left { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .tb-title { font-size: 14px; font-weight: 700; color: #f8fafc; }
  .tb-sub { font-size: 11px; color: #9ca3af; }
  .tb-actions { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .seg-switch { display: inline-flex; background: #141414; border: 1px solid #374151; border-radius: 7px; padding: 2px; gap: 2px; }
  .mode-btn { background: transparent; color: #9ca3af; border: none; border-radius: 5px; padding: 4px 11px; font-size: 11.5px; font-weight: 700; cursor: pointer; }
  .mode-btn.active.cons { background: #064e3b; color: #6ee7b7; }
  .mode-btn.active.cust { background: #1e3a5f; color: #93c5fd; }
  .sub-switch { display: inline-flex; background: #141414; border: 1px solid #374151; border-radius: 6px; padding: 2px; gap: 2px; }
  .sub-btn { background: transparent; color: #9ca3af; border: none; border-radius: 4px; padding: 3px 9px; font-size: 11px; font-weight: 600; cursor: pointer; }
  .sub-btn.active { background: #334155; color: #f8fafc; }
  .btn { background: #262626; color: #d1d5db; border: 1px solid #374151; border-radius: 6px; padding: 4px 9px; font-size: 11px; font-weight: 600; cursor: pointer; }
  .btn:hover { background: #303030; color: #fff; border-color: #6b7280; }
  .btn.accent { background: #132a23; color: #6ee7b7; border-color: #10b981; }
  .btn.accent:hover { background: #065f46; color: #fff; }
  .btn.copy { background: #1e3a5f; color: #dbeafe; border-color: #3b82f6; }
  .btn.copy:hover { background: #2563eb; color: #fff; }
  .btn.warn { background: #3b2a14; color: #fcd34d; border-color: #d97706; }
  .hidden { display: none !important; }
  .kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }
  @media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi { background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px; padding: 8px 11px; display: flex; flex-direction: column; gap: 2px; }
  .kpi-lbl { font-size: 10.5px; color: #9ca3af; font-weight: 600; }
  .kpi-val { font-size: 15.5px; font-weight: 700; color: #f8fafc; }
  .kpi-sub { font-size: 10.5px; color: #9ca3af; }
  .pos { color: #34d399; font-weight: 600; } .neg { color: #f87171; font-weight: 600; }
  .mint { color: #6ee7b7; font-weight: 600; } .sky { color: #93c5fd; font-weight: 600; } .amber { color: #fbbf24; font-weight: 600; }
  .charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }
  @media (max-width: 720px) { .charts { grid-template-columns: 1fr; } }
  .card { background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px; padding: 9px 11px 6px 11px; display: flex; flex-direction: column; }
  .card-hdr { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 3px; flex-wrap: wrap; }
  .card-title { font-size: 12.5px; font-weight: 700; color: #f3f4f6; }
  .tabs { display: flex; gap: 4px; align-items: center; }
  .tab-btn { background: #262626; color: #9ca3af; border: 1px solid #374151; border-radius: 5px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer; }
  .tab-btn.active { background: #334155; color: #f8fafc; border-color: #60a5fa; }
  .plot { width: 100%; height: 198px; }
  .panel { background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px; padding: 10px 12px; display: flex; flex-direction: column; gap: 9px; }
  .ctrl-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 11px; color: #d1d5db; padding-bottom: 8px; border-bottom: 1px solid #2b2b2b; }
  .ctrl-item { display: inline-flex; align-items: center; gap: 5px; }
  .ctrl-item select, .ctrl-item input {
    background: #141414; color: #f3f4f6; border: 1px solid #374151; border-radius: 5px;
    padding: 3px 6px; font-size: 11px; font-weight: 600;
  }
  .ctrl-item input { width: 58px; text-align: right; }
  .slot-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .slot-groups { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
  .slot-sep { color: #4b5563; font-weight: 700; margin: 0 2px; }
  .slot-btn {
    background: #232323; color: #9ca3af; border: 1px solid #374151; border-radius: 6px;
    padding: 3px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .slot-btn.locked { background: #1a1d24; color: #94a3b8; border-style: dashed; }
  .slot-btn.fy3 { border-color: #6d28d9; color: #c4b5fd; }
  .slot-btn.active { background: #1e3a5f; color: #f8fafc; border-color: #60a5fa; border-style: solid; }
  .rollup-bar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 11px;
    background: #161616; border: 1px solid #2b2b2b; border-radius: 7px; padding: 6px 10px; color: #cbd5e1;
  }
  .table-wrap { width: 100%; overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { padding: 6px 7px; border-bottom: 1px solid #2a2a2a; text-align: right; white-space: nowrap; }
  th { color: #9ca3af; font-weight: 600; font-size: 10.5px; background: #181818; }
  th:first-child, td:first-child { text-align: left; }
  tr.tot-row td { font-weight: 700; background: #171d26; color: #f8fafc; border-top: 1px solid #3b82f6; }
  .seg-name { font-weight: 700; color: #f3f4f6; }
  .seg-hint { font-size: 10px; color: #9ca3af; max-width: 240px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .num-in {
    width: 72px; background: #141414; color: #f8fafc; border: 1px solid #3f3f46; border-radius: 5px;
    padding: 3px 6px; font-size: 11.5px; font-weight: 600; text-align: right;
  }
  .num-in:focus { outline: none; border-color: #60a5fa; background: #111827; }
  .num-in:disabled { opacity: 0.55; cursor: not-allowed; background: #1c1c1c; }
  .drv-in { width: 58px; }
  .drv-lbl { display: block; font-size: 9.5px; color: #93c5fd; margin-bottom: 2px; font-weight: 500; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }
  .b-lock { background: #27272a; color: #cbd5e1; }
  .b-est { background: #1e3a5f; color: #93c5fd; }
  .toast { position: fixed; bottom: 14px; right: 14px; background: #065f46; color: #ecfdf5; border: 1px solid #10b981; border-radius: 7px; padding: 7px 12px; font-size: 11.5px; font-weight: 600; opacity: 0; pointer-events: none; transition: opacity 0.2s; }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="tb-left">
      <span class="tb-title" id="hdr-title"></span>
      <span class="tb-sub" id="hdr-sub"></span>
    </div>
    <div class="tb-actions">
      <div class="seg-switch">
        <button class="mode-btn cons" id="btn-mode-cons" onclick="setMode('cons')">📊 컨센서스</button>
        <button class="mode-btn cust active" id="btn-mode-cust" onclick="setMode('cust')">✏️ 커스텀</button>
      </div>
      <button class="btn accent" onclick="applyConsensusFill()">⚡ 컨센서스 기준 채우기</button>
      <button class="btn copy" onclick="copyNotionMarkdown()">📋 노션 표 복사</button>
      <button class="btn" onclick="resetState()">↺ 초기화</button>
    </div>
  </div>

  <div class="kpis" id="kpi-grid"></div>

  <div class="charts">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title" id="left-chart-title">전사 매출 추이 & 추정</span>
        <div class="sub-switch">
          <button class="sub-btn active" id="scope-ann-l" onclick="setChartScope('annual')">연간</button>
          <button class="sub-btn" id="scope-qtr-l" onclick="setChartScope('quarterly')">분기</button>
        </div>
      </div>
      <div class="plot" id="plot-rev"></div>
    </div>
    <div class="card">
      <div class="card-hdr">
        <span class="card-title" id="right-chart-title">전사 수익성 & EPS 추정</span>
        <div class="tabs">
          <button class="tab-btn active" id="rm-op" onclick="setRightMetric('op')">OP</button>
          <button class="tab-btn" id="rm-opm" onclick="setRightMetric('opm')">OPM</button>
          <button class="tab-btn" id="rm-eps" onclick="setRightMetric('eps')">EPS</button>
          <div class="sub-switch" style="margin-left:4px;">
            <button class="sub-btn active" id="scope-ann-r" onclick="setChartScope('annual')">연간</button>
            <button class="sub-btn" id="scope-qtr-r" onclick="setChartScope('quarterly')">분기</button>
          </div>
        </div>
      </div>
      <div class="plot" id="plot-prof"></div>
    </div>
  </div>

  <!-- 컨센서스 요약 뷰 -->
  <div class="panel hidden" id="panel-cons">
    <div class="card-hdr">
      <span class="card-title">📊 시장 컨센서스 vs 내 커스텀 합산 비교</span>
      <span class="tb-sub" id="cons-source-note"></span>
    </div>
    <div class="table-wrap" id="cons-table-wrap"></div>
  </div>

  <!-- 커스텀 분기-연간 입력 뷰 -->
  <div class="panel" id="panel-cust">
    <div class="ctrl-row">
      <div class="ctrl-item"><span>평가방식</span>
        <select id="in-val-method" onchange="onGlobalChange()">
          <option value="Fwd PER">Fwd PER</option>
          <option value="Fwd PBR">Fwd PBR</option>
          <option value="Fwd PSR">Fwd PSR</option>
        </select>
      </div>
      <div class="ctrl-item"><span>기준연도</span>
        <select id="in-target-fy" onchange="onGlobalChange()"></select>
      </div>
      <div class="ctrl-item"><span>적용배수(x)</span>
        <input type="number" step="0.1" id="in-mult" onchange="onGlobalChange()">
      </div>
      <div class="ctrl-item"><span>유효세율(%)</span>
        <input type="number" step="0.5" id="in-tax" onchange="onGlobalChange()">
      </div>
      <div class="ctrl-item"><span>내부거래조정(%)</span>
        <input type="number" step="0.5" id="in-elim" onchange="onGlobalChange()">
      </div>
      <div style="margin-left:auto; display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <div class="sub-switch">
          <button class="sub-btn active" id="sub-simple" onclick="setCustSub('simple')">⚡ 간편 입력</button>
          <button class="sub-btn" id="sub-driver" onclick="setCustSub('driver')">🧮 드라이버 계산식 (Q·P·C·F)</button>
        </div>
        <div class="sub-switch hidden" id="drv-basis-wrap">
          <button class="sub-btn active" id="basis-qoq" onclick="setDriverBasis('qoq')">QoQ 기준</button>
          <button class="sub-btn" id="basis-yoy" onclick="setDriverBasis('yoy')">YoY 기준</button>
        </div>
      </div>
    </div>

    <div class="slot-bar">
      <div class="slot-groups" id="slot-buttons"></div>
      <button class="btn" id="btn-unlock-actuals" onclick="toggleUnlockActuals()">🔓 확정치 보정</button>
    </div>

    <div class="rollup-bar" id="rollup-bar"></div>
    <div class="table-wrap" id="cust-table-wrap"></div>
  </div>
</div>
<div class="toast" id="toast"></div>

<script>
const P = __PAYLOAD_JSON__;
const STORAGE_KEY = `eq_sim_hybrid_v1_${P.market}_${P.ticker}_${P.fy1}`;
const ALL_SLOTS = [...P.lockedQKeys, ...P.forecastQKeys, P.fy3Key];
const Q_SLOTS = [...P.lockedQKeys, ...P.forecastQKeys];

let state = loadState();
let computed = null;

function escHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function defaultState() {
  const slots = {};
  P.lockedQKeys.forEach(qk => {
    const ld = P.lockedQData[qk];
    slots[qk] = ld.segments.map((r, i) => ({
      rev: r.rev, opm: r.opm, q: 0, p: 0, c: 0, f: 0,
      fixedRatio: Math.round((P.segments[i].fixed_cost_ratio || 0.4) * 100)
    }));
  });
  P.forecastQKeys.forEach(qk => {
    slots[qk] = P.initForecastQ[qk].map(r => ({ ...r }));
  });
  slots[P.fy3Key] = P.initFy3.map(r => ({ ...r }));
  return {
    mode: 'cust',
    chartScope: 'annual',
    rightMetric: 'op',
    custSub: 'simple',
    driverBasis: 'qoq',
    activeSlot: P.forecastQKeys[0] || P.fy3Key,
    actualsUnlocked: false,
    valMethod: P.valMethod || 'Fwd PER',
    targetFy: String(P.fy1),
    multiple: P.defaultMultiple || 12.0,
    taxRate: P.taxRate || 22.0,
    elimPct: P.elimPct || 0.0,
    slots
  };
}

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      const def = defaultState();
      if (parsed && parsed.slots && ALL_SLOTS.every(k => Array.isArray(parsed.slots[k]) && parsed.slots[k].length === P.segments.length)) {
        return { ...def, ...parsed };
      }
    }
  } catch (e) {}
  return defaultState();
}

function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) {}
}

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2200);
}

function fmtNum(v, dec = 1) {
  if (v === null || v === undefined || isNaN(v)) return '-';
  const d = Math.abs(v) >= 1000 ? 0 : dec;
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}
function fmtPrice(v) {
  if (v === null || v === undefined || isNaN(v)) return '-';
  return P.currency === 'KRW'
    ? Math.round(v).toLocaleString('en-US') + '원'
    : '$' + v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
function fmtPct(v, signed = true) {
  if (v === null || v === undefined || isNaN(v)) return '-';
  return (signed && v > 0 ? '+' : '') + v.toFixed(1) + '%';
}

function getPrevQKey(qk) {
  const m = qk.match(/^(\d{2})\.([1-4])Q$/);
  if (!m) return null;
  const y = parseInt(m[1], 10), q = parseInt(m[2], 10);
  if (q > 1) return `${String(y).padStart(2,'0')}.${q-1}Q`;
  return `${String(y-1).padStart(2,'0')}.4Q`;
}
function getYoYQKey(qk) {
  const m = qk.match(/^(\d{2})\.([1-4])Q$/);
  if (!m) return null;
  return `${String(parseInt(m[1],10)-1).padStart(2,'0')}.${m[2]}Q`;
}

function getSlotBaseSeg(slotKey, segIdx, basis, calcSlots, rollups) {
  if (slotKey === P.fy3Key) {
    const fy2Seg = rollups[String(P.fy2)].seg[segIdx];
    return { rev: fy2Seg.rev, op: fy2Seg.op };
  }
  const refKey = basis === 'yoy' ? getYoYQKey(slotKey) : getPrevQKey(slotKey);
  if (refKey && calcSlots[refKey]) {
    return { rev: calcSlots[refKey].seg[segIdx].rev, op: calcSlots[refKey].seg[segIdx].op };
  }
  if (refKey && P.priorQBaseline[refKey]) {
    const r = P.priorQBaseline[refKey].segments[segIdx];
    return { rev: r.rev, op: r.op };
  }
  const fallbackPrev = getPrevQKey(slotKey);
  if (fallbackPrev && calcSlots[fallbackPrev]) {
    return { rev: calcSlots[fallbackPrev].seg[segIdx].rev, op: calcSlots[fallbackPrev].seg[segIdx].op };
  }
  const lastPrev = P.priorQBaseline[`${String(P.baseYear).slice(-2)}.4Q`];
  if (lastPrev) return { rev: lastPrev.segments[segIdx].rev, op: lastPrev.segments[segIdx].op };
  return { rev: P.segments[segIdx].base_annual_rev / 4, op: P.segments[segIdx].base_annual_op / 4 };
}

function computeModel() {
  const elimMult = 1 + (Number(state.elimPct) || 0) / 100;
  const taxMult = 1 - (Number(state.taxRate) || 22) / 100;
  const calcSlots = {};

  function evalSlot(slotKey) {
    const rows = state.slots[slotKey];
    let segSumRev = 0, segSumOp = 0;
    const segOut = rows.map(r => {
      const rev = Math.max(0, Number(r.rev) || 0);
      const opm = Number(r.opm) || 0;
      const op = rev * (opm / 100);
      segSumRev += rev;
      segSumOp += op;
      return { rev, op, opm };
    });
    const totRev = segSumRev * elimMult;
    const totOp = segSumOp;
    const totOpm = totRev > 0 ? (totOp / totRev) * 100 : 0;
    const ni = totOp * taxMult;
    const eps = P.shares > 0 ? (ni * P.unitMult) / P.shares : 0;
    calcSlots[slotKey] = { seg: segOut, segSumRev, totRev, totOp, totOpm, ni, eps };
  }

  Q_SLOTS.forEach(evalSlot);

  function rollupYear(yr) {
    const y2 = String(yr).slice(-2);
    const qs = [1, 2, 3, 4].map(q => calcSlots[`${y2}.${q}Q`]);
    const seg = P.segments.map((_, i) => {
      const r = qs.reduce((a, c) => a + (c ? c.seg[i].rev : 0), 0);
      const o = qs.reduce((a, c) => a + (c ? c.seg[i].op : 0), 0);
      return { rev: r, op: o, opm: r > 0 ? (o / r) * 100 : 0 };
    });
    const totRev = qs.reduce((a, c) => a + (c ? c.totRev : 0), 0);
    const totOp = qs.reduce((a, c) => a + (c ? c.totOp : 0), 0);
    const totOpm = totRev > 0 ? (totOp / totRev) * 100 : 0;
    const ni = totOp * taxMult;
    const eps = P.shares > 0 ? (ni * P.unitMult) / P.shares : 0;
    return { seg, totRev, totOp, totOpm, ni, eps };
  }

  const rollups = {};
  rollups[String(P.fy1)] = rollupYear(P.fy1);
  rollups[String(P.fy2)] = rollupYear(P.fy2);

  evalSlot(P.fy3Key);
  rollups[String(P.fy3)] = {
    seg: calcSlots[P.fy3Key].seg,
    totRev: calcSlots[P.fy3Key].totRev,
    totOp: calcSlots[P.fy3Key].totOp,
    totOpm: calcSlots[P.fy3Key].totOpm,
    ni: calcSlots[P.fy3Key].ni,
    eps: calcSlots[P.fy3Key].eps
  };

  const tFy = state.targetFy || String(P.fy1);
  const tAnn = rollups[tFy] || rollups[String(P.fy1)];
  const mult = Number(state.multiple) || 0;
  let tp = 0;
  if (state.valMethod === 'Fwd PBR') {
    const bpsBase = P.bps || (P.price > 0 ? P.price / 1.5 : 0);
    tp = bpsBase * mult;
  } else if (state.valMethod === 'Fwd PSR') {
    const sps = P.shares > 0 ? (tAnn.totRev * P.unitMult) / P.shares : 0;
    tp = sps * mult;
  } else {
    tp = tAnn.eps * mult;
  }
  const upside = P.price > 0 ? ((tp - P.price) / P.price) * 100 : null;
  const consFy = P.consAnnual[tFy] || {};
  const consGap = (consFy.eps && Math.abs(consFy.eps) > 1e-6)
    ? ((tAnn.eps - consFy.eps) / Math.abs(consFy.eps)) * 100
    : (P.consTP && P.consTP > 0 ? ((tp - P.consTP) / P.consTP) * 100 : null);

  return { calcSlots, rollups, tp, upside, consGap, targetAnn: tAnn };
}

function renderKPIs() {
  const c = computed;
  const fy1A = c.rollups[String(P.fy1)];
  const fy2A = c.rollups[String(P.fy2)];
  const upCls = c.upside === null ? '' : (c.upside >= 0 ? 'pos' : 'neg');
  const gapCls = c.consGap === null ? '' : (c.consGap >= 0 ? 'pos' : 'neg');
  const fwdPerCur = (P.price > 0 && fy1A.eps > 0) ? (P.price / fy1A.eps).toFixed(1) + 'x' : '-';
  document.getElementById('kpi-grid').innerHTML = `
    <div class="kpi">
      <span class="kpi-lbl">내 목표주가 (${escHtml(state.valMethod)} ${state.multiple}x · ${state.targetFy}E)</span>
      <span class="kpi-val">${fmtPrice(c.tp)}</span>
      <span class="kpi-sub">현재가 대비 <span class="${upCls}">${fmtPct(c.upside)}</span>${P.consTP ? ` · 시장TP ${fmtPrice(P.consTP)}` : ''}</span>
    </div>
    <div class="kpi">
      <span class="kpi-lbl">추정 EPS (${P.fy1}E / ${P.fy2}E 합산)</span>
      <span class="kpi-val">${fmtPrice(fy1A.eps)} <span style="font-size:12px;color:#9ca3af;">/ ${fmtPrice(fy2A.eps)}</span></span>
      <span class="kpi-sub">현재가 기준 ${P.fy1}E PER <span class="sky">${fwdPerCur}</span></span>
    </div>
    <div class="kpi">
      <span class="kpi-lbl">시장 컨센서스 괴리율 (${state.targetFy}E)</span>
      <span class="kpi-val"><span class="${gapCls}">${fmtPct(c.consGap)}</span></span>
      <span class="kpi-sub">컨센 EPS ${fmtPrice((P.consAnnual[state.targetFy]||{}).eps)}</span>
    </div>
    <div class="kpi">
      <span class="kpi-lbl">${P.fy1}E 합산 매출 · 영업이익 (${escHtml(P.unit)})</span>
      <span class="kpi-val">${fmtNum(fy1A.totRev)} / ${fmtNum(fy1A.totOp)}</span>
      <span class="kpi-sub">OPM <span class="amber">${fy1A.totOpm.toFixed(1)}%</span> · ${P.fy2}E OP ${fmtNum(fy2A.totOp)} (${fy2A.totOpm.toFixed(1)}%)</span>
    </div>
  `;
}

function renderCharts() {
  const c = computed;
  const isQ = state.chartScope === 'quarterly';
  document.getElementById('left-chart-title').textContent = `전사 매출 추이 & 추정 (${P.unit} · ${isQ ? '분기' : '연간'})`;
  document.getElementById('right-chart-title').textContent = `전사 ${state.rightMetric.toUpperCase()} 추이 & 추정 (${isQ ? '분기' : '연간'})`;

  let xLabels = [], actRev = [], custRev = [], consRev = [];
  let actR = [], custR = [], consR = [];
  const metric = state.rightMetric;

  if (!isQ) {
    const hLen = P.histAnnual.length;
    const fYears = [String(P.fy1), String(P.fy2), String(P.fy3)];
    xLabels = [...P.histAnnual.map(h => h.period), ...fYears.map(y => y + 'E')];
    P.histAnnual.forEach(h => {
      actRev.push(h.rev);
      actR.push(metric === 'op' ? h.op : (metric === 'opm' ? (h.rev > 0 && h.op !== null ? (h.op / h.rev) * 100 : null) : h.eps));
      custRev.push(null); consRev.push(null); custR.push(null); consR.push(null);
    });
    if (hLen > 0) {
      custRev[hLen - 1] = actRev[hLen - 1];
      consRev[hLen - 1] = actRev[hLen - 1];
      custR[hLen - 1] = actR[hLen - 1];
      consR[hLen - 1] = actR[hLen - 1];
    }
    fYears.forEach(y => {
      const a = c.rollups[y];
      const cs = P.consAnnual[y] || {};
      actRev.push(null); actR.push(null);
      custRev.push(a.totRev);
      custR.push(metric === 'op' ? a.totOp : (metric === 'opm' ? a.totOpm : a.eps));
      consRev.push(cs.rev ?? null);
      consR.push(metric === 'op' ? (cs.op ?? null) : (metric === 'opm' ? (cs.opm ?? null) : (cs.eps ?? null)));
    });
  } else {
    const histPrior = P.histQuarters.filter(h => !P.lockedQKeys.includes(h.period));
    const actKeys = [...histPrior.map(h => h.period), ...P.lockedQKeys];
    xLabels = [...actKeys, ...P.forecastQKeys];
    histPrior.forEach(h => {
      const opm = (h.rev > 0 && h.op !== null) ? (h.op / h.rev) * 100 : null;
      actRev.push(h.rev);
      actR.push(metric === 'op' ? h.op : (metric === 'opm' ? opm : h.eps));
      custRev.push(null); consRev.push(null); custR.push(null); consR.push(null);
    });
    P.lockedQKeys.forEach(qk => {
      const s = c.calcSlots[qk];
      actRev.push(s.totRev);
      actR.push(metric === 'op' ? s.totOp : (metric === 'opm' ? s.totOpm : s.eps));
      custRev.push(null); consRev.push(null); custR.push(null); consR.push(null);
    });
    const bridgeIdx = actKeys.length - 1;
    if (bridgeIdx >= 0) {
      custRev[bridgeIdx] = actRev[bridgeIdx];
      consRev[bridgeIdx] = actRev[bridgeIdx];
      custR[bridgeIdx] = actR[bridgeIdx];
      consR[bridgeIdx] = actR[bridgeIdx];
    }
    P.forecastQKeys.forEach(qk => {
      const s = c.calcSlots[qk];
      const cs = P.consQuarterly[qk] || {};
      actRev.push(null); actR.push(null);
      custRev.push(s.totRev);
      custR.push(metric === 'op' ? s.totOp : (metric === 'opm' ? s.totOpm : s.eps));
      consRev.push(cs.rev ?? null);
      consR.push(metric === 'op' ? (cs.op ?? null) : (metric === 'opm' ? (cs.opm ?? null) : (cs.eps ?? null)));
    });
  }

  const baseLayout = (unitSuffix) => ({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 48, r: 18, t: 16, b: 28 },
    hovermode: 'x unified',
    hoverlabel: { bgcolor: '#1f2937', bordercolor: '#4b5563', font: { size: 11, color: '#f3f4f6' } },
    xaxis: {
      type: 'category',
      categoryorder: 'array',
      categoryarray: xLabels,
      showgrid: false,
      tickfont: { size: 10, color: '#9ca3af' },
      linecolor: 'rgba(156,163,175,0.2)'
    },
    yaxis: {
      showgrid: true,
      gridcolor: 'rgba(156,163,175,0.11)',
      zeroline: true,
      zerolinecolor: 'rgba(156,163,175,0.25)',
      tickfont: { size: 10, color: '#9ca3af' },
      ticksuffix: unitSuffix
    },
    legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 10, color: '#cbd5e1' } }
  });

  const revTraces = [
    { x: xLabels, y: actRev, name: '확정', type: 'scatter', mode: 'lines+markers', line: { color: '#e07a5f', width: 2.3 }, marker: { size: 5 } },
    { x: xLabels, y: consRev, name: '컨센서스', type: 'scatter', mode: 'lines+markers', line: { color: '#34d399', width: 2, dash: 'dot' }, marker: { size: 5, symbol: 'diamond' } },
    { x: xLabels, y: custRev, name: '커스텀', type: 'scatter', mode: 'lines+markers', line: { color: '#60a5fa', width: 2.3, dash: 'dash' }, marker: { size: 5.5 } }
  ];
  Plotly.react('plot-rev', revTraces, baseLayout(''), { displayModeBar: false, responsive: true });

  const rSuffix = metric === 'opm' ? '%' : '';
  const profTraces = [
    { x: xLabels, y: actR, name: '확정', type: 'scatter', mode: 'lines+markers', line: { color: '#f2cc8f', width: 2.3 }, marker: { size: 5 } },
    { x: xLabels, y: consR, name: '컨센서스', type: 'scatter', mode: 'lines+markers', line: { color: '#34d399', width: 2, dash: 'dot' }, marker: { size: 5, symbol: 'diamond' } },
    { x: xLabels, y: custR, name: '커스텀', type: 'scatter', mode: 'lines+markers', line: { color: '#60a5fa', width: 2.3, dash: 'dash' }, marker: { size: 5.5 } }
  ];
  Plotly.react('plot-prof', profTraces, baseLayout(rSuffix), { displayModeBar: false, responsive: true });
}

function renderSlotBar() {
  const wrap = document.getElementById('slot-buttons');
  let html = '';
  if (P.lockedQKeys.length) {
    P.lockedQKeys.forEach(qk => {
      const act = state.activeSlot === qk ? 'active' : '';
      const icon = state.actualsUnlocked ? '🔓' : '🔒';
      html += `<button class="slot-btn locked ${act}" onclick="setActiveSlot('${qk}')">${qk} ${icon}</button>`;
    });
    html += `<span class="slot-sep">|</span>`;
  }
  P.forecastQKeys.forEach(qk => {
    const act = state.activeSlot === qk ? 'active' : '';
    html += `<button class="slot-btn ${act}" onclick="setActiveSlot('${qk}')">${qk}</button>`;
  });
  html += `<span class="slot-sep">|</span>`;
  html += `<button class="slot-btn fy3 ${state.activeSlot === P.fy3Key ? 'active' : ''}" onclick="setActiveSlot('${P.fy3Key}')">${P.fy3Key} (연간)</button>`;
  wrap.innerHTML = html;

  const btnU = document.getElementById('btn-unlock-actuals');
  btnU.textContent = state.actualsUnlocked ? '🔒 확정치 다시 잠금' : '🔓 확정치 보정';
  btnU.classList.toggle('warn', state.actualsUnlocked);
  btnU.classList.toggle('hidden', P.lockedQKeys.length === 0);
}

function renderRollupBar() {
  const r1 = computed.rollups[String(P.fy1)];
  const r2 = computed.rollups[String(P.fy2)];
  const r3 = computed.rollups[String(P.fy3)];
  document.getElementById('rollup-bar').innerHTML = `
    <span><b>연간 자동 합산</b></span>
    <span><span class="sky">${P.fy1}E</span>: 매출 <b>${fmtNum(r1.totRev)}</b> · OP <b>${fmtNum(r1.totOp)}</b> (${r1.totOpm.toFixed(1)}%)</span>
    <span><span class="mint">${P.fy2}E</span>: 매출 <b>${fmtNum(r2.totRev)}</b> · OP <b>${fmtNum(r2.totOp)}</b> (${r2.totOpm.toFixed(1)}%)</span>
    <span><span class="amber">${P.fy3}E</span>: 매출 <b>${fmtNum(r3.totRev)}</b> · OP <b>${fmtNum(r3.totOp)}</b> (${r3.totOpm.toFixed(1)}%)</span>
  `;
}

function renderCustTable() {
  const sk = state.activeSlot;
  const isLocked = P.lockedQKeys.includes(sk) && !state.actualsUnlocked;
  const rows = state.slots[sk];
  const calc = computed.calcSlots[sk];
  const isFy3 = sk === P.fy3Key;
  const revStep = (P.unit === '조원' || P.unit === '$B') ? '0.1' : '10';

  if (state.custSub === 'simple') {
    let html = `<table><thead><tr>
      <th>사업부문 (${escHtml(sk)} ${isLocked ? '<span class="badge b-lock">확정 잠금</span>' : '<span class="badge b-est">편집 가능</span>'})</th>
      <th>매출 (${escHtml(P.unit)})</th>
      <th>OPM (%)</th>
      <th>영업이익 (${escHtml(P.unit)})</th>
      <th>${isFy3 ? '직전연도 대비' : 'QoQ (%)'}</th>
      <th>YoY (%)</th>
    </tr></thead><tbody>`;

    P.segments.forEach((sm, i) => {
      const r = rows[i];
      const cur = calc.seg[i];
      const baseQoq = getSlotBaseSeg(sk, i, 'qoq', computed.calcSlots, computed.rollups);
      const baseYoy = getSlotBaseSeg(sk, i, 'yoy', computed.calcSlots, computed.rollups);
      const qoq = baseQoq.rev > 0 ? ((cur.rev - baseQoq.rev) / baseQoq.rev) * 100 : null;
      const yoy = baseYoy.rev > 0 ? ((cur.rev - baseYoy.rev) / baseYoy.rev) * 100 : null;
      html += `<tr>
        <td><div class="seg-name">${escHtml(sm.name)}</div>${sm.checkpoint ? `<div class="seg-hint" title="${escHtml(sm.checkpoint)}">🔎 ${escHtml(sm.checkpoint)}</div>` : ''}</td>
        <td><input class="num-in" type="number" step="${revStep}" value="${Number(r.rev).toFixed(2)}" ${isLocked ? 'disabled' : ''} onchange="onSimpleEdit(${i},'rev',this.value)"></td>
        <td><input class="num-in" type="number" step="0.5" value="${Number(r.opm).toFixed(1)}" ${isLocked ? 'disabled' : ''} onchange="onSimpleEdit(${i},'opm',this.value)"></td>
        <td><b>${fmtNum(cur.op)}</b></td>
        <td class="${qoq === null ? '' : (qoq >= 0 ? 'pos' : 'neg')}">${fmtPct(qoq)}</td>
        <td class="${yoy === null ? '' : (yoy >= 0 ? 'pos' : 'neg')}">${fmtPct(yoy)}</td>
      </tr>`;
    });

    let prevTotRev = null, yoyTotRev = null;
    if (isFy3) {
      prevTotRev = computed.rollups[String(P.fy2)].totRev;
      yoyTotRev = prevTotRev;
    } else {
      const pq = getPrevQKey(sk);
      const yq = getYoYQKey(sk);
      prevTotRev = (computed.calcSlots[pq] && computed.calcSlots[pq].totRev) ?? (P.priorQBaseline[pq] && P.priorQBaseline[pq].actual_tot_rev) ?? null;
      yoyTotRev = (computed.calcSlots[yq] && computed.calcSlots[yq].totRev) ?? (P.priorQBaseline[yq] && P.priorQBaseline[yq].actual_tot_rev) ?? null;
    }
    const totQoq = prevTotRev > 0 ? ((calc.totRev - prevTotRev) / prevTotRev) * 100 : null;
    const totYoy = yoyTotRev > 0 ? ((calc.totRev - yoyTotRev) / yoyTotRev) * 100 : null;

    html += `<tr class="tot-row">
      <td>전사 합계 (내부거래 ${state.elimPct}% 반영)</td>
      <td>${fmtNum(calc.totRev)}</td>
      <td>${calc.totOpm.toFixed(1)}%</td>
      <td>${fmtNum(calc.totOp)}</td>
      <td class="${totQoq === null ? '' : (totQoq >= 0 ? 'pos' : 'neg')}">${fmtPct(totQoq)}</td>
      <td class="${totYoy === null ? '' : (totYoy >= 0 ? 'pos' : 'neg')}">${fmtPct(totYoy)}</td>
    </tr></tbody></table>`;
    document.getElementById('cust-table-wrap').innerHTML = html;
  } else {
    const basis = isFy3 ? 'yoy' : state.driverBasis;
    const basisLbl = basis === 'yoy' ? 'YoY' : 'QoQ';
    let html = `<table><thead><tr>
      <th>사업부문 (${escHtml(sk)} · ${basisLbl} 기준)</th>
      <th>Q% (물량)</th>
      <th>P% (판가)</th>
      <th>C% (변동비)</th>
      <th>F% (고정비)</th>
      <th>고정비%</th>
      <th>산출 매출</th>
      <th>산출 OP (OPM)</th>
    </tr></thead><tbody>`;

    P.segments.forEach((sm, i) => {
      const r = rows[i];
      const cur = calc.seg[i];
      const lb = sm.labels || {};
      html += `<tr>
        <td><div class="seg-name">${escHtml(sm.name)}</div>${sm.checkpoint ? `<div class="seg-hint" title="${escHtml(sm.checkpoint)}">🔎 ${escHtml(sm.checkpoint)}</div>` : ''}</td>
        <td><span class="drv-lbl">${escHtml(lb.q || '물량')}</span><input class="num-in drv-in" type="number" step="0.5" value="${Number(r.q||0).toFixed(1)}" ${isLocked ? 'disabled' : ''} onchange="onDriverEdit(${i},'q',this.value)"></td>
        <td><span class="drv-lbl">${escHtml(lb.p || '판가')}</span><input class="num-in drv-in" type="number" step="0.5" value="${Number(r.p||0).toFixed(1)}" ${isLocked ? 'disabled' : ''} onchange="onDriverEdit(${i},'p',this.value)"></td>
        <td><span class="drv-lbl">${escHtml(lb.c || '변동비')}</span><input class="num-in drv-in" type="number" step="0.5" value="${Number(r.c||0).toFixed(1)}" ${isLocked ? 'disabled' : ''} onchange="onDriverEdit(${i},'c',this.value)"></td>
        <td><span class="drv-lbl">${escHtml(lb.f || '고정비')}</span><input class="num-in drv-in" type="number" step="0.5" value="${Number(r.f||0).toFixed(1)}" ${isLocked ? 'disabled' : ''} onchange="onDriverEdit(${i},'f',this.value)"></td>
        <td><input class="num-in drv-in" type="number" step="5" value="${Number(r.fixedRatio||40).toFixed(0)}" ${isLocked ? 'disabled' : ''} onchange="onDriverEdit(${i},'fixedRatio',this.value)"></td>
        <td><b>${fmtNum(cur.rev)}</b></td>
        <td><b>${fmtNum(cur.op)}</b> <span class="tb-sub">(${cur.opm.toFixed(1)}%)</span></td>
      </tr>`;
    });

    html += `<tr class="tot-row">
      <td colspan="6">전사 합계 (내부거래 ${state.elimPct}% 반영)</td>
      <td>${fmtNum(calc.totRev)}</td>
      <td>${fmtNum(calc.totOp)} (${calc.totOpm.toFixed(1)}%)</td>
    </tr></tbody></table>`;
    document.getElementById('cust-table-wrap').innerHTML = html;
  }
}

function renderConsTable() {
  const yrs = [String(P.fy1), String(P.fy2), String(P.fy3)];
  let html = `<table><thead><tr>
    <th>구분 (${escHtml(P.unit)})</th>
    ${yrs.map(y => `<th>${y}E 컨센서스</th><th>${y}E 내 커스텀</th>`).join('')}
  </tr></thead><tbody>`;
  const rowDefs = [
    ['매출액', cs => fmtNum(cs.rev), a => fmtNum(a.totRev)],
    ['영업이익', cs => fmtNum(cs.op), a => fmtNum(a.totOp)],
    ['OPM (%)', cs => cs.opm !== null && cs.opm !== undefined ? cs.opm.toFixed(1) + '%' : '-', a => a.totOpm.toFixed(1) + '%'],
    ['EPS', cs => fmtPrice(cs.eps), a => fmtPrice(a.eps)]
  ];
  rowDefs.forEach(([lbl, fC, fM]) => {
    html += `<tr><td><b>${lbl}</b></td>${yrs.map(y => `<td>${fC(P.consAnnual[y]||{})}</td><td class="sky">${fM(computed.rollups[y])}</td>`).join('')}</tr>`;
  });
  html += `</tbody></table>`;

  const qKeys = Object.keys(P.consQuarterly);
  if (qKeys.length) {
    html += `<div style="margin-top:10px;font-size:11.5px;font-weight:700;color:#d1d5db;">📅 분기 컨센서스 vs 내 분기 추정</div>
    <table style="margin-top:4px;"><thead><tr><th>분기</th><th>컨센 매출</th><th>내 매출</th><th>컨센 OP</th><th>내 OP</th></tr></thead><tbody>`;
    P.forecastQKeys.forEach(qk => {
      const cq = P.consQuarterly[qk] || {};
      const mq = computed.calcSlots[qk];
      html += `<tr><td><b>${qk}</b></td><td>${fmtNum(cq.rev)}</td><td class="sky">${fmtNum(mq.totRev)}</td><td>${fmtNum(cq.op)}</td><td class="sky">${fmtNum(mq.totOp)}</td></tr>`;
    });
    html += `</tbody></table>`;
  }
  document.getElementById('cons-table-wrap').innerHTML = html;
  document.getElementById('cons-source-note').textContent = `출처: DB_Companies_Master${P.market === 'KR' ? ' + Naver Finance(FnGuide)' : ' (yfinance)'}`;
}

function onSimpleEdit(segIdx, field, val) {
  const num = parseFloat(val);
  if (isNaN(num)) return;
  const r = state.slots[state.activeSlot][segIdx];
  r[field] = num;
  const base = getSlotBaseSeg(state.activeSlot, segIdx, state.activeSlot === P.fy3Key ? 'yoy' : state.driverBasis, computed.calcSlots, computed.rollups);
  if (field === 'rev' && base.rev > 0) {
    const g = ((num / base.rev) - 1) * 100;
    r.q = Number((g * 0.5).toFixed(1));
    r.p = Number((((1 + g/100) / Math.max(0.1, 1 + r.q/100) - 1) * 100).toFixed(1));
  }
  refreshAll();
}

function onDriverEdit(segIdx, field, val) {
  const num = parseFloat(val);
  if (isNaN(num)) return;
  const sk = state.activeSlot;
  const r = state.slots[sk][segIdx];
  r[field] = num;
  const basis = sk === P.fy3Key ? 'yoy' : state.driverBasis;
  const base = getSlotBaseSeg(sk, segIdx, basis, computed.calcSlots, computed.rollups);
  const qM = 1 + (Number(r.q) || 0) / 100;
  const pM = 1 + (Number(r.p) || 0) / 100;
  const cM = 1 + (Number(r.c) || 0) / 100;
  const fM = 1 + (Number(r.f) || 0) / 100;
  const fRatio = Math.max(0.05, Math.min(0.95, (Number(r.fixedRatio) || 40) / 100));
  const newRev = Math.max(0, base.rev * qM * pM);
  const baseCost = Math.max(0, base.rev - base.op);
  const baseFixed = baseCost * fRatio;
  const baseVar = baseCost - baseFixed;
  const newOp = newRev - (baseVar * qM * cM) - (baseFixed * fM);
  r.rev = Number(newRev.toFixed(2));
  r.opm = newRev > 0 ? Number(((newOp / newRev) * 100).toFixed(1)) : 0;
  refreshAll();
}

function onGlobalChange() {
  state.valMethod = document.getElementById('in-val-method').value;
  state.targetFy = document.getElementById('in-target-fy').value;
  state.multiple = parseFloat(document.getElementById('in-mult').value) || state.multiple;
  const taxVal = parseFloat(document.getElementById('in-tax').value);
  if (!isNaN(taxVal)) state.taxRate = taxVal;
  const elimVal = parseFloat(document.getElementById('in-elim').value);
  if (!isNaN(elimVal)) state.elimPct = elimVal;
  refreshAll();
}

function applyConsensusFill() {
  const elimMult = 1 + (Number(state.elimPct) || 0) / 100;
  const c1 = P.consAnnual[String(P.fy1)] || {};
  const c2 = P.consAnnual[String(P.fy2)] || {};
  const c3 = P.consAnnual[String(P.fy3)] || {};

  const refQKey = P.lockedQKeys[P.lockedQKeys.length - 1];
  const refSegs = refQKey ? state.slots[refQKey] : P.segments.map(s => ({ rev: s.base_annual_rev / 4, opm: s.default_opm }));
  const refSumRev = refSegs.reduce((a, r) => a + (Number(r.rev) || 0), 0) || 1;
  const segW = refSegs.map(r => (Number(r.rev) || 0) / refSumRev);

  function fillQuarterFromTot(qk, targetTotRev, targetTotOp) {
    const grossRev = Math.max(0.1, targetTotRev / Math.max(0.5, elimMult));
    const curRows = state.slots[qk];
    const revs = segW.map(w => grossRev * w);
    const baseOps = revs.map((rv, i) => rv * ((Number(refSegs[i].opm) || 10) / 100));
    const baseOpSum = baseOps.reduce((a, b) => a + b, 0);
    const deltaOp = (targetTotOp !== null && targetTotOp !== undefined) ? (targetTotOp - baseOpSum) : 0;
    revs.forEach((rv, i) => {
      const op_i = baseOps[i] + deltaOp * segW[i];
      curRows[i].rev = Number(rv.toFixed(2));
      curRows[i].opm = rv > 0 ? Number(Math.max(-50, Math.min(85, (op_i / rv) * 100)).toFixed(1)) : 0;
    });
  }

  const fy1RemKeys = P.forecastQKeys.filter(k => k.startsWith(String(P.fy1).slice(-2) + '.'));
  if (fy1RemKeys.length && c1.rev) {
    let lockedRev = 0, lockedOp = 0;
    P.lockedQKeys.forEach(qk => {
      const s = computed.calcSlots[qk];
      lockedRev += s.totRev;
      lockedOp += s.totOp;
    });
    const remRev = Math.max(0.1, c1.rev - lockedRev);
    const remOp = c1.op !== null && c1.op !== undefined ? (c1.op - lockedOp) : null;
    const wArr = fy1RemKeys.map(qk => (P.consQuarterly[qk]?.rev) || P.seasonality[parseInt(qk.split('.')[1][0],10)-1] || 0.25);
    const wSum = wArr.reduce((a, b) => a + b, 0) || 1;
    fy1RemKeys.forEach((qk, idx) => {
      const f = wArr[idx] / wSum;
      fillQuarterFromTot(qk, remRev * f, remOp !== null ? remOp * f : null);
    });
  }

  const fy2Keys = P.forecastQKeys.filter(k => k.startsWith(String(P.fy2).slice(-2) + '.'));
  if (fy2Keys.length && (c2.rev || c1.rev)) {
    const fy2TotRev = c2.rev || (c1.rev * 1.12);
    const fy2TotOp = c2.op !== null && c2.op !== undefined ? c2.op : (c1.op ? c1.op * 1.15 : null);
    const wArr = fy2Keys.map((qk, idx) => (P.consQuarterly[qk]?.rev) || P.seasonality[idx] || 0.25);
    const wSum = wArr.reduce((a, b) => a + b, 0) || 1;
    fy2Keys.forEach((qk, idx) => {
      const f = wArr[idx] / wSum;
      fillQuarterFromTot(qk, fy2TotRev * f, fy2TotOp !== null ? fy2TotOp * f : null);
    });
  }

  const fy3TotRev = c3.rev || ((c2.rev || c1.rev || 100) * 1.05);
  const fy3TotOp = c3.op !== null && c3.op !== undefined ? c3.op : ((c2.op || c1.op || 10) * 1.03);
  fillQuarterFromTot(P.fy3Key, fy3TotRev, fy3TotOp);

  refreshAll();
  showToast('⚡ 확정 분기는 유지하고 잔여 분기·연간을 컨센서스 기준으로 채웠습니다.');
}

function copyNotionMarkdown() {
  const c = computed;
  const r1 = c.rollups[String(P.fy1)], r2 = c.rollups[String(P.fy2)], r3 = c.rollups[String(P.fy3)];
  const lines = [
    `### 📈 ${P.name} (${P.ticker}) 이익 추정 요약 (단위: ${P.unit})`,
    `- **상단 DB 입력값:** \`Val_Method=${state.valMethod}\` | \`My_EPS_FY1=${P.currency === 'KRW' ? Math.round(r1.eps) : r1.eps.toFixed(2)}\` | \`Target_Multiple=${state.multiple}\` | **목표주가 ${fmtPrice(c.tp)}** (상승여력 ${fmtPct(c.upside)}, Cons Gap ${fmtPct(c.consGap)})`,
    ``,
    `| 연간 합산 | ${P.fy1}E (합산) | ${P.fy2}E (합산) | ${P.fy3}E |`,
    `| :--- | :---: | :---: | :---: |`,
    `| **전사 매출** | ${fmtNum(r1.totRev)} | ${fmtNum(r2.totRev)} | ${fmtNum(r3.totRev)} |`,
    `| **전사 영업이익 (OPM)** | ${fmtNum(r1.totOp)} (${r1.totOpm.toFixed(1)}%) | ${fmtNum(r2.totOp)} (${r2.totOpm.toFixed(1)}%) | ${fmtNum(r3.totOp)} (${r3.totOpm.toFixed(1)}%) |`,
    `| **추정 EPS** | ${fmtPrice(r1.eps)} | ${fmtPrice(r2.eps)} | ${fmtPrice(r3.eps)} |`,
    ``,
    `| 분기 추이 | ${Q_SLOTS.map(k => P.lockedQKeys.includes(k) ? k+'(A)' : k+'(E)').join(' | ')} |`,
    `| :--- | ${Q_SLOTS.map(() => ':---:').join(' | ')} |`,
    `| **전사 매출** | ${Q_SLOTS.map(k => fmtNum(c.calcSlots[k].totRev)).join(' | ')} |`,
    `| **전사 OP** | ${Q_SLOTS.map(k => fmtNum(c.calcSlots[k].totOp)).join(' | ')} |`,
    `| **OPM(%)** | ${Q_SLOTS.map(k => c.calcSlots[k].totOpm.toFixed(1)+'%').join(' | ')} |`
  ];
  const mdText = lines.join('\n');
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(mdText).then(() => {
      showToast('📋 노션 표(연간 합산 + 분기 추이)가 클립보드에 복사되었습니다!');
    }).catch(() => fallbackCopy(mdText));
  } else {
    fallbackCopy(mdText);
  }
}

function fallbackCopy(text) {
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    showToast('📋 노션 표가 클립보드에 복사되었습니다!');
  } catch (e) {
    showToast('브라우저 클립보드 권한이 차단되었습니다.');
  }
}

function setMode(m) { state.mode = m; refreshAll(); }
function setChartScope(s) { state.chartScope = s; refreshAll(); }
function setRightMetric(m) { state.rightMetric = m; refreshAll(); }
function setCustSub(s) { state.custSub = s; refreshAll(); }
function setDriverBasis(b) { state.driverBasis = b; refreshAll(); }
function setActiveSlot(sk) { state.activeSlot = sk; refreshAll(); }
function toggleUnlockActuals() { state.actualsUnlocked = !state.actualsUnlocked; refreshAll(); }
function resetState() {
  localStorage.removeItem(STORAGE_KEY);
  state = defaultState();
  syncControlsFromState();
  refreshAll();
  showToast('↺ 공시 초기값으로 복원했습니다.');
}

function syncControlsFromState() {
  document.getElementById('hdr-title').textContent = `📈 ${P.name} (${P.ticker}) 향후 이익 추정 시뮬레이터`;
  document.getElementById('hdr-sub').textContent = `현재가 ${fmtPrice(P.price)} · 단위 ${P.unit} · 확정분기 ${P.lockedQKeys.join(', ') || '없음'}`;
  const selFy = document.getElementById('in-target-fy');
  selFy.innerHTML = [P.fy1, P.fy2, P.fy3].map(y => `<option value="${y}">${y}E</option>`).join('');
  document.getElementById('in-val-method').value = state.valMethod;
  selFy.value = state.targetFy;
  document.getElementById('in-mult').value = state.multiple;
  document.getElementById('in-tax').value = state.taxRate;
  document.getElementById('in-elim').value = state.elimPct;
}

function refreshAll() {
  saveState();
  computed = computeModel();

  document.getElementById('btn-mode-cons').classList.toggle('active', state.mode === 'cons');
  document.getElementById('btn-mode-cust').classList.toggle('active', state.mode === 'cust');
  document.getElementById('panel-cons').classList.toggle('hidden', state.mode !== 'cons');
  document.getElementById('panel-cust').classList.toggle('hidden', state.mode !== 'cust');

  ['l', 'r'].forEach(side => {
    document.getElementById(`scope-ann-${side}`).classList.toggle('active', state.chartScope === 'annual');
    document.getElementById(`scope-qtr-${side}`).classList.toggle('active', state.chartScope === 'quarterly');
  });
  ['op', 'opm', 'eps'].forEach(m => {
    document.getElementById(`rm-${m}`).classList.toggle('active', state.rightMetric === m);
  });
  document.getElementById('sub-simple').classList.toggle('active', state.custSub === 'simple');
  document.getElementById('sub-driver').classList.toggle('active', state.custSub === 'driver');
  document.getElementById('drv-basis-wrap').classList.toggle('hidden', state.custSub !== 'driver' || state.activeSlot === P.fy3Key);
  document.getElementById('basis-qoq').classList.toggle('active', state.driverBasis === 'qoq');
  document.getElementById('basis-yoy').classList.toggle('active', state.driverBasis === 'yoy');

  renderKPIs();
  renderCharts();
  renderSlotBar();
  renderRollupBar();
  renderCustTable();
  renderConsTable();
}

try {
  syncControlsFromState();
  refreshAll();
} catch (err) {
  console.error(err);
  const el = document.getElementById('hdr-title');
  if (el) el.textContent = '시뮬레이터 초기화 오류: ' + (err && err.message ? err.message : String(err));
}
window.addEventListener('resize', () => {
  Plotly.Plots.resize('plot-rev');
  Plotly.Plots.resize('plot-prof');
});
</script>
</body>
</html>
"""


def render_forecast_html(payload: dict, out_path: Path, ts_ver: str) -> None:
    html_out = (
        FORECAST_HTML_TEMPLATE
        .replace("__TS_VER__", ts_ver)
        .replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    )
    out_path.write_text(html_out, encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. 노션 블록 조립 & 배포 확인 후 안전 교체
# ---------------------------------------------------------------------------
def b_heading(level: int, text: str) -> dict:
    key = f"heading_{level}"
    return {
        "object": "block",
        "type": key,
        key: {"rich_text": [{"type": "text", "text": {"content": str(text or "")[:1800]}}], "color": "default"},
    }


def b_para(text: str, color: str = "default", italic: bool = False, bold: bool = False) -> dict:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {
            "rich_text": [{
                "type": "text",
                "text": {"content": str(text or "")[:1800]},
                "annotations": {"italic": italic, "bold": bold, "color": color},
            }]
        },
    }


def b_bullet(text: str) -> dict:
    return {
        "object": "block",
        "type": "bulleted_list_item",
        "bulleted_list_item": {"rich_text": [{"type": "text", "text": {"content": str(text or "")[:1800]}}]},
    }


def b_toggle(title: str, children: list[dict]) -> dict:
    return {
        "object": "block",
        "type": "toggle",
        "toggle": {
            "rich_text": [{"type": "text", "text": {"content": str(title or "")[:1800]}}],
            "children": children[:95],
        },
    }


def b_divider() -> dict:
    return {"object": "block", "type": "divider", "divider": {}}


def b_embed(url: str) -> dict:
    return {"object": "block", "type": "embed", "embed": {"url": url}}


def b_columns(cols: list[list[dict]]) -> dict:
    return {
        "object": "block",
        "type": "column_list",
        "column_list": {
            "children": [{"object": "block", "type": "column", "column": {"children": c}} for c in cols]
        },
    }


def b_raw_table(periods: list[str], data: dict) -> dict:
    unit = data.get("unit", "")
    header = [f"구분 ({unit})"] + periods
    rows = [header]
    rows.append(["전사 매출"] + [str(v) if v is not None else "-" for v in data["total"]["revenue"]])
    if any(v is not None for v in data["total"]["op"]):
        rows.append(["전사 영업이익"] + [str(v) if v is not None else "-" for v in data["total"]["op"]])
    for seg in data.get("segments", []) or []:
        rows.append([f"[대] {seg['name']} 매출"] + [str(v) if v is not None else "-" for v in seg["revenue"]])
        if any(v is not None for v in seg.get("op", [])):
            rows.append([f"[대] {seg['name']} OP"] + [str(v) if v is not None else "-" for v in seg["op"]])
        for sub in seg.get("sub_segments", []) or []:
            rows.append([f"  └ {sub['name']}"] + [str(v) if v is not None else "-" for v in sub["revenue"]])

    width = len(header)
    table_rows = []
    for r in rows[:95]:
        padded = (r + ["-"] * width)[:width]
        table_rows.append({
            "object": "block",
            "type": "table_row",
            "table_row": {"cells": [[{"type": "text", "text": {"content": str(cell)[:120]}}] for cell in padded]},
        })
    return {
        "object": "block",
        "type": "table",
        "table": {"table_width": width, "has_column_header": True, "has_row_header": True, "children": table_rows},
    }


def block_plain_text(blk: dict) -> str:
    btype = blk.get("type")
    if not btype or btype not in blk:
        return ""
    return "".join(t.get("plain_text", "") for t in blk[btype].get("rich_text", []))


def replace_auto_segment_section(
    page_id: str,
    main_blocks: list[dict],
    toggle_title: str,
    raw_table_block: dict,
    end_marker_block: dict,
) -> None:
    children = []
    cursor = None
    while True:
        q = f"?page_size=100{f'&start_cursor={cursor}' if cursor else ''}"
        res = notion_request("GET", f"https://api.notion.com/v1/blocks/{page_id}/children{q}")
        children.extend(res.get("results", []))
        if not res.get("has_more"):
            break
        cursor = res.get("next_cursor")

    start_idx = next((i for i, b in enumerate(children) if MARKER_START in block_plain_text(b)), None)
    end_idx = next((i for i, b in enumerate(children) if MARKER_END in block_plain_text(b)), None)

    if start_idx is not None and end_idx is not None and end_idx >= start_idx:
        for b in children[start_idx : end_idx + 1]:
            notion_request("DELETE", f"https://api.notion.com/v1/blocks/{b['id']}")
            time.sleep(0.15)

    for i in range(0, len(main_blocks), 50):
        notion_request(
            "PATCH",
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            {"children": main_blocks[i : i + 50]},
        )
        time.sleep(0.25)

    tail_res = notion_request(
        "PATCH",
        f"https://api.notion.com/v1/blocks/{page_id}/children",
        {
            "children": [
                {
                    "object": "block",
                    "type": "toggle",
                    "toggle": {"rich_text": [{"type": "text", "text": {"content": toggle_title[:1800]}}]},
                },
                end_marker_block,
            ]
        },
    )
    toggle_id = tail_res["results"][0]["id"]
    notion_request(
        "PATCH",
        f"https://api.notion.com/v1/blocks/{toggle_id}/children",
        {"children": [raw_table_block]},
    )


def wait_for_pages_live(urls: list[str], ts_ver: str, timeout_sec: int = 120) -> None:
    check_urls = [u for u in urls if u]
    if not check_urls:
        return
    print(f"[WAIT] Checking GitHub Pages live ({len(check_urls)} file(s))...")
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        all_ok = True
        for u in check_urls:
            try:
                r = requests.get(u, timeout=10, headers={"Cache-Control": "no-cache"})
                if not (r.status_code == 200 and f"ver:{ts_ver}" in r.text):
                    all_ok = False
                    break
            except Exception:
                all_ok = False
                break
        if all_ok:
            print("[WAIT] GitHub Pages deployment confirmed (200 OK for all charts).")
            return
        time.sleep(5)
    print("[WARN] GitHub Pages wait timed out; proceeding with Notion update.")


def build_company_artifacts(
    name: str,
    market: str,
    ticker: str,
    currency: str,
    company_props: dict,
    data: dict,
    fin_hist: dict,
    naver_cons: dict | None,
    source_label: str,
    val_status: str,
    pages_base: str,
) -> dict:
    periods = data["periods"]
    unit = data.get("unit", "")
    prefix = f"{market}_{ticker}"
    ts_ver = datetime.now(KST).strftime("%Y%m%d%H%M%S")
    palette = ["#e07a5f", "#81b29a", "#f2cc8f", "#60a5fa", "#c084fc", "#f472b6"]
    probe_urls: list[str] = []

    # 1) 전사 2단 차트
    op_tabs = [{"label": "OP", "values": data["total"]["op"], "unit": unit, "color": "#f2cc8f"}]
    if any(v is not None for v in data["total"]["opm"]):
        op_tabs.append({"label": "OPM", "values": data["total"]["opm"], "unit": "%", "color": "#81b29a"})
    overview_cards = [
        {"title": f"전사 매출 ({unit})", "tabs": [{"label": "Rev", "values": data["total"]["revenue"], "unit": unit, "color": "#e07a5f"}]},
        {"title": f"전사 영업이익 ({unit} / %)", "tabs": op_tabs},
    ]
    render_overview_html(overview_cards, periods, SEG_DIR / f"{prefix}_overview.html", ts_ver)
    overview_url = f"{pages_base}/segments/{prefix}_overview.html?v={ts_ver}"
    probe_urls.append(overview_url)

    blocks: list[dict] = [
        b_para(f"⚙️ 사업구조 자동분석 {MARKER_START}", color="gray", italic=True),
        b_heading(2, "• 기업 개요"),
        b_heading(3, "• 사업구조"),
        b_para(data.get("business_summary", "")),
        b_embed(overview_url),
    ]

    # 2) 사업부별 계층 차트 + 해설 불릿 + 공시 P&L 동인 토글
    for idx, seg in enumerate(data.get("segments", []) or []):
        col = palette[idx % len(palette)]
        p_tabs = [
            {"label": "Rev", "values": seg["revenue"], "unit": unit, "color": col},
            {"label": "비중", "values": seg["share"], "unit": "%", "color": "#94a3b8"},
        ]
        if any(v is not None for v in seg.get("op", [])):
            p_tabs.append({"label": "OP", "values": seg["op"], "unit": unit, "color": "#f2cc8f"})
        if any(v is not None for v in seg.get("opm", [])):
            p_tabs.append({"label": "OPM", "values": seg["opm"], "unit": "%", "color": "#81b29a"})
        parent_card = {"title": f"{seg['name']} ({unit})", "tabs": p_tabs}

        child_cards = []
        subs = seg.get("sub_segments") or []
        for j, sub in enumerate(subs):
            s_tabs = [
                {"label": "Rev", "values": sub["revenue"], "unit": unit, "color": palette[(idx + j + 2) % len(palette)]},
                {"label": "비중", "values": sub["share"], "unit": "%", "color": "#94a3b8"},
            ]
            if any(v is not None for v in sub.get("op", [])):
                s_tabs.append({"label": "OP", "values": sub["op"], "unit": unit, "color": "#f2cc8f"})
            child_cards.append({"title": f"{sub['name']} ({unit})", "tabs": s_tabs})

        seg_fname = f"{prefix}_seg_{idx}.html"
        render_segment_hierarchy_html(parent_card, child_cards, periods, SEG_DIR / seg_fname, ts_ver)
        seg_url = f"{pages_base}/segments/{seg_fname}?v={ts_ver}"
        probe_urls.append(seg_url)

        blocks.append(b_divider())
        blocks.append(b_heading(3, f"{idx + 1}. {seg['name']}"))
        blocks.append(b_embed(seg_url))

        for b_txt in (seg.get("bullets") or [])[:4]:
            blocks.append(b_bullet(b_txt))

        if len(subs) >= 2:
            sub_cols = []
            for sub in subs:
                cell = [b_para(f"└ {sub['name']}", bold=True)]
                cell.extend([b_bullet(t) for t in (sub.get("bullets") or [])[:3]] or [b_bullet("공시 세부 항목 참고")])
                sub_cols.append(cell)
            blocks.append(b_columns(sub_cols))
        elif len(subs) == 1:
            sub = subs[0]
            blocks.append(b_para(f"└ {sub['name']}", bold=True))
            for t in (sub.get("bullets") or [])[:3]:
                blocks.append(b_bullet(t))

        if seg.get("key_checkpoint"):
            blocks.append(b_para(f"🔎 핵심 체크포인트: {seg['key_checkpoint']}", color="blue", bold=True))

        drv_children: list[dict] = []
        if seg.get("revenue_drivers"):
            drv_children.append(b_para("📈 매출 변동 요인 (P × Q · 제품믹스 · 가격/수요 · 수주/Capa)", bold=True))
            drv_children.extend(b_bullet(t) for t in seg["revenue_drivers"])
        if seg.get("margin_drivers"):
            drv_children.append(b_para("💰 영업이익 · 마진 변동 요인 (원가 · 고정비 · 가동률 · 판관비/R&D · 환율)", bold=True))
            drv_children.extend(b_bullet(t) for t in seg["margin_drivers"])
        if seg.get("capex_supply_risks"):
            drv_children.append(b_para("🏭 투자(CAPEX) · 공급망 · 주요 리스크", bold=True))
            drv_children.extend(b_bullet(t) for t in seg["capex_supply_risks"])
        if drv_children:
            blocks.append(b_toggle(f"🔍 {seg['name']} 매출 · 영업이익 핵심 동인 상세 (공시 기반)", drv_children))

    # 3) 하이브리드 분기-연간 이익 추정 시뮬레이터
    forecast_payload = build_forecast_payload(
        name, market, ticker, currency, company_props, data, fin_hist, naver_cons
    )
    forecast_fname = f"{prefix}_forecast.html"
    render_forecast_html(forecast_payload, SEG_DIR / forecast_fname, ts_ver)
    forecast_url = f"{pages_base}/segments/{forecast_fname}?v={ts_ver}"
    probe_urls.append(forecast_url)

    blocks.append(b_divider())
    blocks.append(b_heading(2, "• 향후 이익 추정 시뮬레이터 (분기-연간 하이브리드)"))
    blocks.append(b_embed(forecast_url))
    blocks.append(b_divider())

    toggle_title = f"📊 사업부별 원천 수치 표 ({val_status})"
    raw_table = b_raw_table(periods, data)
    note_str = f" | 메모: {data.get('notes', '')}" if data.get("notes") else ""
    end_marker = b_para(
        f"자동 갱신: {datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')} | 출처: {source_label}{note_str} {MARKER_END}",
        color="gray",
        italic=True,
    )
    return {
        "ts_ver": ts_ver,
        "probe_urls": probe_urls,
        "main_blocks": blocks,
        "toggle_title": toggle_title,
        "raw_table": raw_table,
        "end_marker": end_marker,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-build segment charts, P&L drivers & hybrid quarterly-annual simulator.")
    parser.add_argument("--ticker", default="", help="특정 티커만 실행 (예: 005930 또는 NVDA)")
    parser.add_argument("--stage", default="Research", help="티커 미지정 시 대상 Stage (기본: Research)")
    parser.add_argument("--start-year", type=int, default=2020, help="시계열 시작 연도 (기본: 2020)")
    parser.add_argument("--prepare-manifest", default="", help="HTML 생성 후 노션 반영 대기 매니페스트 경로 저장")
    parser.add_argument("--apply-manifest", default="", help="GitHub Pages 배포 확인 후 매니페스트를 노션에 반영")
    args = parser.parse_args()

    if args.apply_manifest:
        mpath = Path(args.apply_manifest)
        if not mpath.exists():
            print("[INFO] No manifest file found; nothing to apply.")
            return
        items = json.loads(mpath.read_text(encoding="utf-8"))
        if not items:
            print("[INFO] Manifest is empty.")
            return
        all_urls = [u for it in items for u in it.get("probe_urls", [])]
        wait_for_pages_live(all_urls, items[-1]["ts_ver"], timeout_sec=120)
        for it in items:
            replace_auto_segment_section(
                it["page_id"], it["main_blocks"], it["toggle_title"], it["raw_table"], it["end_marker"]
            )
            print(f"[NOTION OK] {it['name']} ({it['ticker']})")
            time.sleep(0.4)
        return

    comp_db_id = clean_notion_id(COMPANIES_DB_ID)
    fin_db_id = clean_notion_id(FINANCIALS_DB_ID)
    pages_base = get_pages_base_url()
    gemini_models = resolve_gemini_models()

    companies = query_all_pages(comp_db_id)
    target_ticker = args.ticker.strip().upper()
    targets = []
    for p in companies:
        pr = p["properties"]
        tk = get_text(pr, "Ticker").upper()
        stg = get_text(pr, "Stage")
        if target_ticker:
            if tk == target_ticker or (tk.isdigit() and target_ticker.isdigit() and tk.zfill(6) == target_ticker.zfill(6)):
                targets.append(p)
        elif stg == args.stage:
            targets.append(p)

    print(f"[INFO] Hybrid Segment+Forecast (Map-Reduce) targets={len(targets)} | StartYear={args.start_year} | Models={gemini_models[:4]}")
    if not targets:
        print(f"[ERROR] No matching company found (ticker='{target_ticker}', stage='{args.stage}')")
        sys.exit(1)

    manifest_items = []
    errors = 0

    for p in targets:
        pid = p["id"]
        pr = p["properties"]
        name = get_text(pr, "Company")
        market = get_text(pr, "Market").upper()
        ticker = get_text(pr, "Ticker").strip()
        filing_id = get_text(pr, "Filing_ID").strip()
        bm_type = get_text(pr, "BM_Type").strip()
        currency = get_text(pr, "Currency").upper() or ("KRW" if market == "KR" else "USD")

        if not filing_id or market not in ("KR", "US"):
            print(f"[SKIP] {name}: Filing_ID or Market missing")
            continue

        try:
            print(f"[RUN] {name} ({market}:{ticker}) | Filing_ID={filing_id} | BM={bm_type or 'N/A'}")
            if market == "KR":
                filings, drv_text, source_label = collect_kr_filings(filing_id, start_year=args.start_year)
                naver_cons = fetch_naver_consensus(ticker)
            else:
                filings, drv_text, source_label = collect_us_filings(filing_id, start_year=args.start_year)
                naver_cons = None

            fin_hist = fetch_company_financials_history(fin_db_id, pid, currency, start_year=args.start_year)
            if market == "US":
                fetch_yf_quarterly_fallback(ticker, currency, fin_hist, start_year=args.start_year)
            raw_json = extract_segments_map_reduce(
                name, market, currency, filings, fin_hist, gemini_models, start_year=args.start_year
            )
            norm_data, val_status = normalize_and_validate(raw_json, fin_hist, currency, start_year=args.start_year)

            if drv_text.strip():
                try:
                    drv_json = extract_segment_drivers_with_gemini(
                        name, market, bm_type, norm_data, drv_text, gemini_models
                    )
                    merge_driver_insights(norm_data, drv_json)
                except Exception as drv_e:
                    print(f"  -> [WARN] Step 2 driver deep-dive skipped for {name}: {drv_e}")

            art = build_company_artifacts(
                name, market, ticker, currency, pr, norm_data, fin_hist, naver_cons, source_label, val_status, pages_base
            )
            art.update({"page_id": pid, "name": name, "ticker": ticker})

            if args.prepare_manifest:
                manifest_items.append(art)
                print(
                    f"[PREPARED] {name} | Unit={norm_data['unit']} | Periods={norm_data['periods']} | "
                    f"Segments={len(norm_data.get('segments', []))} | {val_status}"
                )
            else:
                replace_auto_segment_section(
                    pid, art["main_blocks"], art["toggle_title"], art["raw_table"], art["end_marker"]
                )
                print(
                    f"[OK] {name} | Unit={norm_data['unit']} | Periods={norm_data['periods']} | "
                    f"Segments={len(norm_data.get('segments', []))} | {val_status}"
                )
            time.sleep(0.5)
        except Exception as e:
            errors += 1
            traceback.print_exc()
            print(f"[ERROR] {name} ({ticker}): {e}")

    if args.prepare_manifest:
        Path(args.prepare_manifest).write_text(json.dumps(manifest_items, ensure_ascii=False), encoding="utf-8")

    if errors > 0:
        print(f"[FAIL] Completed with {errors} error(s).")
        sys.exit(1)


if __name__ == "__main__":
    main()
