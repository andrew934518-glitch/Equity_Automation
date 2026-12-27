import argparse
import html as html_lib
import io
import json
import os
import re
import statistics
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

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
KST = timezone(timedelta(hours=9))
SEG_DIR = Path("docs/segments")
SEG_DIR.mkdir(parents=True, exist_ok=True)

MARKER_START = "[AUTO_SEG_START]"
MARKER_END = "[AUTO_SEG_END]"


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
    return None


def resolve_gemini_models() -> list[str]:
    exclude = (
        "image", "tts", "audio", "live", "embedding",
        "aqa", "robotics", "computer-use", "veo", "imagen",
    )
    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3-flash",
        "gemini-3-flash-preview",
        "gemini-flash-latest",
        "gemini-3.5-pro",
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
        else:
            print(f"[WARN] Gemini models list HTTP {resp.status_code}, using default fallback order.")
    except requests.exceptions.RequestException as e:
        print(f"[WARN] Gemini models list network error ({e}), using default fallback order.")

    def sort_key(name: str):
        low = name.lower()
        nums = [int(x) for x in re.findall(r"\d+", low)[:2]]
        ver = tuple(nums + [0] * (2 - len(nums)))
        is_flash = 1 if "flash" in low else 0
        is_stable = 0 if ("preview" in low or "exp" in low) else 1
        return (ver, is_flash, is_stable, name)

    ordered: list[str] = []
    for p in preferred:
        if (not cands or p in cands) and p not in ordered:
            ordered.append(p)
    for c in sorted(cands, key=sort_key, reverse=True):
        if c not in ordered:
            ordered.append(c)

    probe_body = {
        "contents": [{"parts": [{"text": "OK"}]}],
        "generationConfig": {"maxOutputTokens": 16},
    }
    healthy: list[str] = []
    for m in ordered[:8]:
        probe_url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        try:
            r = requests.post(probe_url, json=probe_body, timeout=12)
            if r.status_code == 200:
                healthy.append(m)
                break
            print(f"[SKIP MODEL] {m} -> HTTP {r.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"[SKIP MODEL] {m} -> {type(e).__name__}: {e}")

    final_list = healthy + [m for m in ordered[:6] if m not in healthy]
    return final_list or ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"]


# ---------------------------------------------------------------------------
# 1. 공시 원문 추출 (2020년~최신 커버 + 목차 자동 스킵 + 당기/전기 표 통째 발췌)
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
    pipes = snippet.count("|")
    nums = len(re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+", snippet))
    return pipes >= 6 and nums >= 8


def slice_relevant_windows(
    full_text: str,
    table_keywords: list[str],
    prose_keywords: list[str] = (),
    table_window: int = 26000,
    prose_window: int = 8000,
    max_total: int = 44000,
) -> str:
    chunks: list[str] = []
    seen_ranges: list[tuple[int, int]] = []
    lower_txt = full_text.lower()

    def collect(kw_list, window, require_table: bool, max_hits: int):
        for kw in kw_list:
            start_search = 0
            hits = 0
            while hits < max_hits:
                idx = lower_txt.find(kw.lower(), start_search)
                if idx == -1:
                    break
                start_search = idx + len(kw)
                s = max(0, idx - 600)
                e = min(len(full_text), idx + window)
                if any(not (e <= rs or s >= re_) for rs, re_ in seen_ranges):
                    continue
                snippet = full_text[s:e]
                if require_table and not has_numeric_table(snippet):
                    continue
                seen_ranges.append((s, e))
                chunks.append(f"\n--- [발췌: {kw}] ---\n{snippet}")
                hits += 1
                if sum(len(c) for c in chunks) >= max_total:
                    return

    collect(table_keywords, table_window, require_table=True, max_hits=2)
    if prose_keywords and sum(len(c) for c in chunks) < max_total:
        collect(prose_keywords, prose_window, require_table=False, max_hits=1)

    if not chunks:
        collect(table_keywords, table_window, require_table=False, max_hits=2)

    if not chunks:
        return full_text[:max_total]
    return "\n".join(chunks)[:max_total]


def fetch_dart_document_text(rcept_no: str) -> str:
    url = "https://opendart.fss.or.kr/api/document.xml"
    resp = requests.get(url, params={"crtfc_key": DART_API_KEY, "rcept_no": rcept_no}, timeout=90)
    resp.raise_for_status()
    if resp.content[:2] != b"PK":
        raise RuntimeError(f"DART document.xml returned non-ZIP for {rcept_no}: {resp.text[:200]}")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        xml_names = sorted(zf.namelist(), key=lambda n: zf.getinfo(n).file_size, reverse=True)
        raw = zf.read(xml_names[0])
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            decoded = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        decoded = raw.decode("utf-8", errors="ignore")
    return html_to_structured_text(decoded)


def parse_dart_fiscal_year(report_nm: str, rcept_dt: str) -> int:
    m = re.search(r"\((20\d{2})\.\d{2}\)", report_nm)
    if m:
        return int(m.group(1))
    return int(rcept_dt[:4]) - 1 if len(rcept_dt) >= 4 else 0


def collect_kr_filing_context(corp_code: str, start_year: int = 2020) -> tuple[str, str]:
    bgn_de = f"{start_year}0101"
    url = "https://opendart.fss.or.kr/api/list.json"
    selected: list[tuple[dict, bool]] = []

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
            for x in items:
                rnm = x.get("report_nm", "")
                if "사업보고서" in rnm:
                    fy = parse_dart_fiscal_year(rnm, x.get("rcept_dt", ""))
                    if fy >= start_year and fy not in annual_by_yr:
                        annual_by_yr[fy] = x

            yrs_desc = sorted(annual_by_yr.keys(), reverse=True)
            latest_ann_dt = annual_by_yr[yrs_desc[0]]["rcept_dt"] if yrs_desc else ""

            interim = next(
                (x for x in items if any(k in x.get("report_nm", "") for k in ("분기보고서", "반기보고서"))),
                None,
            )
            if interim and (not latest_ann_dt or interim["rcept_dt"] > latest_ann_dt):
                selected.append((interim, True))

            covered: set[int] = set()
            for idx_y, fy in enumerate(yrs_desc):
                if fy not in covered:
                    selected.append((annual_by_yr[fy], idx_y == 0))
                    covered.add(fy)
                    covered.add(fy - 1)
                if len(selected) >= 5:
                    break
        elif not selected:
            ipo = next((x for x in items if "증권신고서" in x.get("report_nm", "")), None)
            if ipo:
                selected.append((ipo, True))

    if not selected:
        raise RuntimeError(f"No DART periodic/IPO filings found for {corp_code}")

    table_keywords = [
        "부문별 정보",
        "영업부문",
        "부문별 매출",
        "주요 제품 및 서비스",
        "매출 및 수주상황",
        "연결손익계산서",
    ]
    prose_keywords = ["사업의 개요"]

    parts, labels = [], []
    for item, include_prose in selected[:5]:
        rno, rnm, rdt = item["rcept_no"], item["report_nm"], item["rcept_dt"]
        labels.append(f"{rnm}({rdt})")
        print(f"  -> Downloading DART {rnm} ({rno})...")
        txt = fetch_dart_document_text(rno)
        sliced = slice_relevant_windows(
            txt,
            table_keywords=table_keywords,
            prose_keywords=prose_keywords if include_prose else (),
            table_window=26000,
            prose_window=8000,
            max_total=42000 if include_prose else 34000,
        )
        parts.append(f"=== DART 공시: {rnm} ({rdt}) ===\n{sliced}")
        time.sleep(0.2)

    return "\n\n".join(parts)[:165000], ", ".join(labels)


def collect_us_filing_context(cik: str, start_year: int = 2020) -> tuple[str, str]:
    cik10 = cik.zfill(10)
    cik_int = str(int(cik10))
    url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
    recent = requests.get(url, headers=SEC_HEADERS, timeout=30).json()["filings"]["recent"]

    annual_by_yr: dict[int, tuple[str, str, str, str]] = {}
    quarterly = None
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
        elif form == "10-Q" and quarterly is None:
            quarterly = (form, dt, acc, doc)

    yrs_desc = sorted(annual_by_yr.keys(), reverse=True)
    chosen: list[tuple[tuple[str, str, str, str], bool]] = []
    if quarterly and (not yrs_desc or quarterly[1] > annual_by_yr[yrs_desc[0]][1]):
        chosen.append((quarterly, True))

    covered: set[int] = set()
    for idx_y, fy in enumerate(yrs_desc):
        if fy not in covered:
            chosen.append((annual_by_yr[fy], idx_y == 0))
            covered.add(fy)
            covered.add(fy - 1)
            covered.add(fy - 2)
        if len(chosen) >= 4:
            break

    if not chosen:
        raise RuntimeError(f"No SEC 10-K/10-Q/20-F found for CIK {cik10}")

    table_keywords = [
        "segment information",
        "reportable segments",
        "disaggregation of revenue",
        "revenue by",
        "operating segments",
    ]
    prose_keywords = ["item 1. business"]

    parts, labels = [], []
    for (form, dt, acc, doc), include_prose in chosen[:4]:
        doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
        print(f"  -> Downloading SEC {form} ({dt})...")
        html = requests.get(doc_url, headers=SEC_HEADERS, timeout=45).text
        txt = html_to_structured_text(html)
        sliced = slice_relevant_windows(
            txt,
            table_keywords=table_keywords,
            prose_keywords=prose_keywords if include_prose else (),
            table_window=26000,
            prose_window=8000,
            max_total=42000 if include_prose else 34000,
        )
        parts.append(f"=== SEC Filing: {form} ({dt}) ===\n{sliced}")
        labels.append(f"{form}({dt})")
        time.sleep(0.2)

    return "\n\n".join(parts)[:165000], ", ".join(labels)


def fetch_company_financials_history(
    fin_db_id: str, company_page_id: str, currency: str, start_year: int = 2020
) -> list[dict]:
    pages = query_all_pages(
        fin_db_id,
        filter_obj={
            "and": [
                {"property": "Company", "relation": {"contains": company_page_id}},
                {"property": "Period_Type", "select": {"equals": "Annual"}},
            ]
        },
    )
    rows = []
    for p in pages:
        pr = p["properties"]
        yr = get_num(pr, "Year")
        rev_b = get_num(pr, "Revenue_B")
        op_b = get_num(pr, "OpIncome_B")
        ni_b = get_num(pr, "NetIncome_B")
        eq_b = get_num(pr, "Equity_B")
        eps = get_num(pr, "EPS")
        bps = get_num(pr, "BPS")
        if yr is not None and int(yr) >= start_year and rev_b is not None:
            # DB_Financials_5Y 단위: 십억 현지통화(B) -> KRW: 억원(*10) / USD: $M(*1000)
            mult = 10.0 if currency == "KRW" else 1000.0
            rows.append({
                "period": str(int(yr)),
                "revenue": round(rev_b * mult, 2),
                "op": round(op_b * mult, 2) if op_b is not None else None,
                "ni": round(ni_b * mult, 2) if ni_b is not None else None,
                "equity_b": eq_b,
                "ni_b": ni_b,
                "eps": eps,
                "bps": bps,
            })
    rows.sort(key=lambda x: x["period"])
    return rows


# ---------------------------------------------------------------------------
# 2. Gemini 구조화 추출 + 단위 10배 자동 보정 + 사업부 중복 종속 제거
# ---------------------------------------------------------------------------
def extract_segments_with_gemini(
    company: str,
    market: str,
    currency: str,
    filing_text: str,
    total_anchor: list[dict],
    model_candidates: list[str],
    start_year: int = 2020,
) -> dict:
    unit_target = "억원" if currency == "KRW" else "$M"
    anchor_brief = [
        {"period": r["period"], "revenue": r["revenue"], "op": r["op"]}
        for r in total_anchor
    ]
    anchor_str = json.dumps(anchor_brief, ensure_ascii=False)

    prompt = f"""너는 기관 주식 리서치 애널리스트다. 아래 여러 해의 공시 원문을 통합하여 '{company}'의 사업구조와 {start_year}년 이후 모든 기간의 부문별 매출/영업이익 시계열을 정밀 추출하라.

[기준 정보]
- 시장: {market} / 목표 통화 단위: {unit_target}
  * 한국(KRW): 원문 단위가 백만원이면 100으로 나누고, 천원이면 100,000으로 나누어 반드시 **억원**으로 정확히 환산하라. (절대 십억원으로 적지 말 것)
  * 미국(USD): 원문 단위가 $K면 1,000으로 나누고, $B면 1,000을 곱해 반드시 **$M**으로 환산하라.
- 시작 연도 목표: {start_year}년 이후 전체 ({start_year} ~ 최신 연간 + 최신 분기/반기 누적)
- 전사 연간 실적 기준표 (단위: {unit_target}, **이 자릿수와 반드시 일치시킬 것**): {anchor_str}

[추출 규칙]
1. **기간(periods) 완전성:** {start_year}년부터 공시에 존재하는 모든 연간 기간과 최신 분기/반기 누적 기간을 오름차순으로 빠짐없이 구성하라(예: ["2020", "2021", "2022", "2023", "2024", "2025", "2026.3Q누적"]).
2. **당기 + 전기 표 모두 추출:** 한국 사업보고서의 '부문별 정보' 주석은 한 공시에 당기와 전기(2개년) 표가 각각 따로 적혀 있다. 첨부된 모든 사업보고서의 당기·전기 표를 모두 대조하여 {start_year}년부터 최신까지 빈칸이 없도록 채워라.
3. **과거 사업부 명칭 개편 대응:** 과거 연도에 사업부가 통합/개편된 경우(예: 삼성전자 CE+IM → DX 통합), 재작성된 비교표 수치를 우선 사용하고, 재작성 전 공시라면 통합 대상 부문을 합산해 최신 사업부 시계열에 연결한 뒤 `notes`에 개편 사실을 1줄로 명시하라.
4. **절대 추정하거나 직전 연도 숫자를 복사하지 말라.** 어떤 공시에도 존재하지 않는 연도만 null로 표기하라.
5. 대분류 사업부(segments)는 최신 공시 기준 2~4개로 정리하고, 공시 주석에 부문별 영업이익(op)이 기재되어 있으면 반드시 빠짐없이 추출하라.
6. **하위 사업부(sub_segments) 종속 규칙 (엄격 준수):**
   - 해당 대분류 **내부에 실제로 속하는** 세부 제품/매출 분류만 `sub_segments`에 넣어라.
   - **다른 대분류 사업부(예: SDC/디스플레이 패널을 DS 부문 하위에 넣는 것)를 중복 종속시키지 마라.**
   - 대분류와 매출이 사실상 동일한 단일 항목(예: SDC 아래 '디스플레이 패널' 1개)은 중복이므로 반드시 `sub_segments: []`로 비워라.
7. 각 대분류·세부 사업부의 bullets는 2~3개 한국어 핵심 문장으로 작성하라(수익인식·과금 방식, 핵심 제품/고객사, 마진/진입장벽, 성장 드라이버).
8. 비중(%)이나 OPM(%)은 계산하지 말고 매출(revenue)과 영업이익(op, 미공시 시 null) 숫자만 정확히 추출하라.

[반드시 출력할 JSON 스키마]
{{
  "unit": "{unit_target}",
  "business_summary": "1. 동사의 사업구조는 ... 로 구성된다.",
  "periods": ["2020", "2021", "2022", "2023", "2024", "2025", "2026.3Q누적"],
  "total": {{
    "revenue": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 130.0],
    "op": [10.0, 12.0, 14.0, 8.0, 15.0, 22.0, 19.0]
  }},
  "segments": [
    {{
      "name": "대분류 사업부명",
      "revenue": [50.0, 55.0, 60.0, 65.0, 75.0, 95.0, 80.0],
      "op": [5.0, 6.0, 7.0, 4.0, 8.0, 12.0, 10.0],
      "bullets": ["핵심 특성 1", "핵심 특성 2"],
      "sub_segments": [
        {{
          "name": "세부 항목 1",
          "revenue": [30.0, 35.0, 40.0, 42.0, 50.0, 65.0, 55.0],
          "op": [null, null, null, null, null, null, null],
          "bullets": ["세부 설명 1", "세부 설명 2"]
        }}
      ]
    }}
  ],
  "notes": "내부거래 제거, 단위 환산, 사업부 개편 등 특이사항 1줄"
}}

[공시 원문 발췌]
{filing_text}
"""
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }

    last_err = ""
    for m in model_candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(3):
            try:
                resp = requests.post(url, json=body, timeout=150)
            except requests.exceptions.RequestException as e:
                last_err = f"{m} network/timeout error: {e}"
                print(f"  -> [RETRY] {last_err}")
                time.sleep(6 * (attempt + 1))
                continue

            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE)
                print(f"  -> [GEMINI OK] extracted via {m}")
                return json.loads(txt)

            last_err = f"{m} HTTP {resp.status_code}: {resp.text[:250]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_sec = 8 * (attempt + 1)
                print(f"  -> [BUSY] {m} returned {resp.status_code}, retry in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            print(f"  -> [FALLBACK] {m} returned {resp.status_code}, switching model...")
            break

    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")


def rescale_all_money(data: dict, factor: float) -> None:
    if abs(factor - 1.0) < 1e-9:
        return

    def mul_arr(arr):
        return [round(v * factor, 2) if v is not None else None for v in arr]

    data["total"]["revenue"] = mul_arr(data["total"]["revenue"])
    data["total"]["op"] = mul_arr(data["total"]["op"])
    for seg in data.get("segments", []) or []:
        seg["revenue"] = mul_arr(seg["revenue"])
        seg["op"] = mul_arr(seg["op"])
        for sub in seg.get("sub_segments") or []:
            sub["revenue"] = mul_arr(sub["revenue"])
            sub["op"] = mul_arr(sub["op"])


def reconcile_unit_scale(data: dict, anchor: list[dict]) -> None:
    """DB_Financials_5Y 확정 매출과 비교해 10x/100x/1000x 단위 오차를 자동 보정."""
    if not anchor:
        return
    anchor_map = {str(r["period"]): float(r["revenue"]) for r in anchor if r.get("revenue") and r["revenue"] > 0}
    if not anchor_map:
        return

    periods = data["periods"]
    tot_rev = data["total"]["revenue"]
    ratios = []
    for p, v in zip(periods, tot_rev):
        if p in anchor_map and v is not None and v > 0:
            ratios.append(anchor_map[p] / v)
    if not ratios:
        return

    med_r = statistics.median(ratios)
    for p10 in (0.0001, 0.001, 0.01, 0.1, 10.0, 100.0, 1000.0, 10000.0):
        if 0.80 <= (med_r / p10) <= 1.25:
            print(f"  -> [UNIT FIX] Detected {med_r:.2f}x mismatch vs DB_Financials_5Y; rescaling by x{p10}")
            rescale_all_money(data, p10)
            return


def dedupe_cross_segment_subs(segs: list[dict]) -> None:
    """타 대분류 사업부와 매출이 사실상 동일한 중복 하위 항목 및 대분류 100% 중복 단일 항목 제거."""
    def series_matches(a: list, b: list, tol: float = 0.12) -> bool:
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and abs(y) > 0]
        if not pairs:
            return False
        matched = sum(1 for x, y in pairs if abs(x - y) / abs(y) <= tol)
        return matched >= max(1, int(len(pairs) * 0.7))

    for i, seg in enumerate(segs):
        cleaned = []
        for sub in (seg.get("sub_segments") or [])[:3]:
            sub_rev = sub.get("revenue") or []
            if not any(v is not None for v in sub_rev):
                continue
            # 다른 대분류 사업부(j != i)의 매출 시계열과 동일하면 잘못 종속된 항목으로 간주해 제거
            is_other_top = any(
                series_matches(sub_rev, other.get("revenue") or [], tol=0.12)
                for j, other in enumerate(segs)
                if j != i
            )
            if is_other_top:
                print(f"  -> [SUB FIX] Removed cross-segment duplicate '{sub.get('name')}' from '{seg.get('name')}'")
                continue
            cleaned.append(sub)

        # 단일 하위 항목이 소속 대분류 전체와 사실상 동일(<=8% 차이)하면 중복 제거
        if len(cleaned) == 1 and series_matches(cleaned[0]["revenue"], seg["revenue"], tol=0.08):
            cleaned = []
        seg["sub_segments"] = cleaned


def normalize_and_validate(data: dict, anchor: list[dict], start_year: int = 2020) -> tuple[dict, str]:
    raw_periods = [str(p).strip() for p in data.get("periods", [])]
    raw_n = len(raw_periods)
    if raw_n == 0:
        raise RuntimeError("Gemini returned empty periods.")

    keep_idx = []
    for i, p in enumerate(raw_periods):
        m = re.match(r"^(20\d{2})", p)
        if not m or int(m.group(1)) >= start_year:
            keep_idx.append(i)
    if not keep_idx:
        keep_idx = list(range(raw_n))

    periods = [raw_periods[i] for i in keep_idx]
    data["periods"] = periods
    n = len(periods)

    def pad_and_trim(arr):
        arr = arr if isinstance(arr, list) else []
        full = []
        for i in range(raw_n):
            v = arr[i] if i < len(arr) else None
            try:
                full.append(round(float(v), 2) if v is not None else None)
            except (TypeError, ValueError):
                full.append(None)
        return [full[i] for i in keep_idx]

    def calc_opm(rev_arr, op_arr):
        return [
            round((o / r) * 100.0, 1) if (r is not None and r > 0 and o is not None) else None
            for r, o in zip(rev_arr, op_arr)
        ]

    tot = data.setdefault("total", {})
    tot["revenue"] = pad_and_trim(tot.get("revenue"))
    tot["op"] = pad_and_trim(tot.get("op"))

    segs = data.get("segments", []) or []
    for seg in segs:
        seg["revenue"] = pad_and_trim(seg.get("revenue"))
        seg["op"] = pad_and_trim(seg.get("op"))
        for sub in (seg.get("sub_segments") or [])[:3]:
            sub["revenue"] = pad_and_trim(sub.get("revenue"))
            sub["op"] = pad_and_trim(sub.get("op"))

    # 1) DB_Financials_5Y 기준 10x/100x 단위 착오 자동 교정
    reconcile_unit_scale(data, anchor)

    # 2) 타 대분류 중복 종속 하위 사업부 제거
    dedupe_cross_segment_subs(segs)

    # 3) 전사 및 사업부별 OPM·비중 정밀 계산 (단위 승격 전)
    tot["opm"] = calc_opm(tot["revenue"], tot["op"])
    seg_sums = []
    for i in range(n):
        vals = [s["revenue"][i] for s in segs if s["revenue"][i] is not None]
        seg_sums.append(sum(vals) if vals else None)

    denoms = [
        tot["revenue"][i] if (tot["revenue"][i] and tot["revenue"][i] > 0) else seg_sums[i]
        for i in range(n)
    ]

    for seg in segs:
        seg["share"] = [
            round((v / d) * 100.0, 1) if (v is not None and d and d > 0) else None
            for v, d in zip(seg["revenue"], denoms)
        ]
        seg["opm"] = calc_opm(seg["revenue"], seg["op"])
        for sub in seg.get("sub_segments") or []:
            sub["share"] = [
                round((v / d) * 100.0, 1) if (v is not None and d and d > 0) else None
                for v, d in zip(sub["revenue"], denoms)
            ]
            sub["opm"] = calc_opm(sub["revenue"], sub["op"])

    status = "검증 통과"
    if seg_sums[-1] is not None and tot["revenue"][-1] and tot["revenue"][-1] > 0:
        diff_pct = abs(seg_sums[-1] - tot["revenue"][-1]) / tot["revenue"][-1] * 100.0
        if diff_pct > 15.0:
            status = f"⚠️ 검수 권장 (부문합 vs 전사 괴리 {diff_pct:.1f}% — 내부거래 제거/단위 확인)"
        else:
            status = f"정합성 통과 (부문합 vs 전사 차이 {diff_pct:.1f}%)"

    # 4) 자동 단위 승격: 억원 >= 100,000 (10조원+) -> 조원 / $M >= 100,000 ($100B+) -> $B
    all_money = [v for v in tot["revenue"] + tot["op"] if v is not None]
    for seg in segs:
        all_money.extend(v for v in seg["revenue"] + seg["op"] if v is not None)
        for sub in seg.get("sub_segments") or []:
            all_money.extend(v for v in sub["revenue"] + sub["op"] if v is not None)

    max_abs = max((abs(v) for v in all_money), default=0.0)
    unit = (data.get("unit") or "").strip()
    if unit == "억원" and max_abs >= 100000.0:
        rescale_all_money(data, 1.0 / 10000.0)
        data["unit"] = "조원"
    elif unit == "$M" and max_abs >= 100000.0:
        rescale_all_money(data, 1.0 / 1000.0)
        data["unit"] = "$B"

    return data, status


# ---------------------------------------------------------------------------
# 3. 제논 스타일 다크모드 계층형 차트 HTML + 향후 이익 추정 시뮬레이터 HTML
# ---------------------------------------------------------------------------
COMMON_CHART_JS = """
function hexToRgba(hex, alpha) {
  const h = (hex || '#60a5fa').replace('#', '');
  const r = parseInt(h.substring(0, 2), 16) || 96;
  const g = parseInt(h.substring(2, 4), 16) || 165;
  const b = parseInt(h.substring(4, 6), 16) || 250;
  return `rgba(${r},${g},${b},${alpha})`;
}

function fmtVal(v, unit) {
  if (v === null || v === undefined) return "";
  const absV = Math.abs(v);
  if (unit === "%") {
    return v.toLocaleString('en-US', { maximumFractionDigits: 1 }) + "%";
  }
  if (unit === "조원" || unit === "$B") {
    const digits = absV >= 10 ? 1 : 2;
    return v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  const digits = absV >= 1000 ? 0 : 1;
  return v.toLocaleString('en-US', { maximumFractionDigits: digits });
}

function renderCardPlot(cardIdx, tabIdx) {
  document.querySelectorAll('.tab-btn[data-card="' + cardIdx + '"]').forEach(btn => {
    btn.classList.toggle('active', Number(btn.dataset.tab) === tabIdx);
  });
  const card = CARDS[cardIdx];
  const t = card.tabs[tabIdx];
  const texts = t.values.map(v => fmtVal(v, t.unit));
  const valid = t.values.filter(v => v !== null && v !== undefined);
  const minV = valid.length ? Math.min(0, ...valid) : 0;
  const maxV = valid.length ? Math.max(...valid) : 10;
  const span = Math.max(Math.abs(maxV - minV), 1);
  const yMin = minV < 0 ? minV - span * 0.22 : 0;
  const yMax = maxV + span * 0.28;
  const hoverFmt = (t.unit === '조원' || t.unit === '$B') ? ',.2f' : ',.1f';

  const trace = {
    x: X_IDX,
    y: t.values,
    type: 'scatter',
    mode: 'lines+markers+text',
    text: texts,
    textposition: 'top center',
    textfont: { size: 10.5, color: '#e5e7eb' },
    cliponaxis: false,
    fill: 'tozeroy',
    fillcolor: hexToRgba(t.color, 0.13),
    line: { color: t.color, width: 2.2, shape: 'linear' },
    marker: { size: 5.5, color: t.color, line: { color: '#1d1d1d', width: 1.5 } },
    customdata: PERIODS,
    hovertemplate: '%{customdata}<br><b>' + t.label + '</b>: %{y:' + hoverFmt + '} ' + t.unit + '<extra></extra>'
  };

  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 48, r: 28, t: 18, b: 26 },
    xaxis: {
      tickmode: 'array',
      tickvals: X_IDX,
      ticktext: PERIODS,
      range: [-0.45, Math.max(PERIODS.length - 0.55, 0.55)],
      showgrid: false, zeroline: false,
      tickfont: { size: 10, color: '#9ca3af' },
      linecolor: 'rgba(156,163,175,0.2)'
    },
    yaxis: {
      range: [yMin, yMax],
      exponentformat: 'none',
      separatethousands: true,
      showgrid: true, gridcolor: 'rgba(156,163,175,0.11)',
      zeroline: true, zerolinecolor: 'rgba(156,163,175,0.26)',
      tickfont: { size: 10, color: '#9ca3af' },
      ticksuffix: t.unit === '%' ? '%' : (t.unit === '조원' ? '조' : '')
    },
    showlegend: false
  };
  Plotly.react('plot-' + cardIdx, [trace], layout, { displayModeBar: false, responsive: true });
}

CARDS.forEach((_, i) => renderCardPlot(i, 0));
window.addEventListener('resize', () => {
  CARDS.forEach((_, i) => Plotly.Plots.resize('plot-' + i));
});
"""


def card_markup(card_idx: int, card: dict, extra_cls: str = "") -> str:
    safe_title = html_lib.escape(str(card["title"]))
    sub = html_lib.escape(str(card.get("subtitle", "")))
    sub_html = f'<span class="sub">{sub}</span>' if sub else ""
    btns = "".join(
        f'<button class="tab-btn{" active" if ti == 0 else ""}" data-card="{card_idx}" data-tab="{ti}" onclick="renderCardPlot({card_idx},{ti})">{html_lib.escape(t["label"])}</button>'
        for ti, t in enumerate(card["tabs"])
    )
    return f"""<div class="card {extra_cls}">
  <div class="hdr">
    <div class="title-wrap"><span class="title">{safe_title}</span>{sub_html}</div>
    <div class="tabs">{btns}</div>
  </div>
  <div class="plot" id="plot-{card_idx}"></div>
</div>"""


def render_overview_html(cards: list[dict], periods: list[str], out_path: Path, ts_ver: str) -> None:
    cards_json = json.dumps(cards, ensure_ascii=False)
    periods_json = json.dumps(periods, ensure_ascii=False)
    body_html = "".join(card_markup(i, c) for i, c in enumerate(cards))

    page_html = f"""<!doctype html>
<!-- ver:{ts_ver} -->
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #191919; color: #e5e7eb;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
  }}
  .row {{
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px; width: 100%; height: 100vh; padding: 8px 10px;
  }}
  .card {{
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 10px;
    padding: 10px 12px 6px 12px; display: flex; flex-direction: column; min-height: 0;
  }}
  .hdr {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 2px; flex-shrink: 0; }}
  .title-wrap {{ display: flex; align-items: baseline; gap: 6px; min-width: 0; }}
  .title {{ font-size: 13.5px; font-weight: 700; color: #f3f4f6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .sub {{ font-size: 11px; color: #9ca3af; }}
  .tabs {{ display: flex; gap: 5px; flex-shrink: 0; }}
  .tab-btn {{
    background: #262626; color: #9ca3af; border: 1px solid #374151;
    border-radius: 6px; padding: 2px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .tab-btn:hover {{ color: #f3f4f6; border-color: #6b7280; }}
  .tab-btn.active {{ background: #334155; color: #f8fafc; border-color: #60a5fa; }}
  .plot {{ flex: 1; width: 100%; min-height: 0; }}
</style>
</head>
<body>
<div class="row">{body_html}</div>
<script>
const PERIODS = {periods_json};
const CARDS = {cards_json};
const X_IDX = PERIODS.map((_, i) => i);
{COMMON_CHART_JS}
</script>
</body>
</html>"""
    out_path.write_text(page_html, encoding="utf-8")


def render_segment_hierarchy_html(
    parent_card: dict,
    child_cards: list[dict],
    periods: list[str],
    out_path: Path,
    ts_ver: str,
) -> None:
    all_cards = [parent_card] + child_cards
    cards_json = json.dumps(all_cards, ensure_ascii=False)
    periods_json = json.dumps(periods, ensure_ascii=False)

    parent_html = card_markup(0, parent_card, "parent-card")
    if child_cards:
        cols = len(child_cards)
        children_inner = "".join(card_markup(i + 1, c, "child-card") for i, c in enumerate(child_cards))
        sub_html = f"""<div class="sub-wrap">
  <div class="sub-hdr">└ 하위 세부 사업부문</div>
  <div class="sub-grid" style="grid-template-columns: repeat({cols}, minmax(0, 1fr));">
    {children_inner}
  </div>
</div>"""
    else:
        sub_html = ""

    page_html = f"""<!doctype html>
<!-- ver:{ts_ver} -->
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #191919; color: #e5e7eb;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
  }}
  .page {{
    display: flex; flex-direction: column; gap: 8px;
    width: 100%; height: 100vh; padding: 8px 10px;
  }}
  .card {{
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 10px;
    padding: 9px 12px 5px 12px; display: flex; flex-direction: column; min-height: 0;
  }}
  .parent-card {{ flex: 1.05; }}
  .sub-wrap {{
    flex: 1; min-height: 0; display: flex; flex-direction: column;
    margin-left: 12px; padding-left: 12px; border-left: 2px solid #3f3f46;
  }}
  .sub-hdr {{
    font-size: 11px; font-weight: 600; color: #9ca3af;
    margin-bottom: 5px; flex-shrink: 0; letter-spacing: 0.01em;
  }}
  .sub-grid {{
    flex: 1; min-height: 0; display: grid; gap: 10px;
  }}
  .child-card {{
    background: #1b1b1b; border-color: #27272a;
  }}
  .hdr {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 2px; flex-shrink: 0; }}
  .title-wrap {{ display: flex; align-items: baseline; gap: 6px; min-width: 0; }}
  .title {{ font-size: 13px; font-weight: 700; color: #f3f4f6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .sub {{ font-size: 10.5px; color: #9ca3af; white-space: nowrap; }}
  .tabs {{ display: flex; gap: 5px; flex-shrink: 0; }}
  .tab-btn {{
    background: #262626; color: #9ca3af; border: 1px solid #374151;
    border-radius: 6px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer;
  }}
  .tab-btn:hover {{ color: #f3f4f6; border-color: #6b7280; }}
  .tab-btn.active {{ background: #334155; color: #f8fafc; border-color: #60a5fa; }}
  .plot {{ flex: 1; width: 100%; min-height: 0; }}
</style>
</head>
<body>
<div class="page">
  {parent_html}
  {sub_html}
</div>
<script>
const PERIODS = {periods_json};
const CARDS = {cards_json};
const X_IDX = PERIODS.map((_, i) => i);
{COMMON_CHART_JS}
</script>
</body>
</html>"""
    out_path.write_text(page_html, encoding="utf-8")


# ---------------------------------------------------------------------------
# 3-2. 노션 내 인터랙티브 향후 이익 추정 시뮬레이터 HTML 생성
# ---------------------------------------------------------------------------
def build_forecast_payload(
    name: str,
    market: str,
    ticker: str,
    currency: str,
    company_props: dict,
    data: dict,
    anchor: list[dict],
) -> dict:
    periods = data["periods"]
    unit = data.get("unit", "억원" if currency == "KRW" else "$M")
    unit_mult_map = {"억원": 1e8, "조원": 1e12, "$M": 1e6, "$B": 1e9}
    unit_mult = unit_mult_map.get(unit, 1e8 if currency == "KRW" else 1e6)

    # 연간 시계열만 추출 (과거 실선)
    ann_indices = [i for i, p in enumerate(periods) if re.match(r"^20\d{2}$", p)]
    if not ann_indices:
        ann_indices = [len(periods) - 1]
    base_idx = ann_indices[-1]
    base_yr_m = re.match(r"^(20\d{2})", periods[base_idx])
    base_yr = int(base_yr_m.group(1)) if base_yr_m else datetime.now(KST).year - 1

    hist_years = [periods[i] for i in ann_indices]
    hist_rev = [data["total"]["revenue"][i] for i in ann_indices]
    hist_op = [data["total"]["op"][i] for i in ann_indices]
    hist_opm = [data["total"]["opm"][i] for i in ann_indices]

    # DB_Financials_5Y에서 과거 EPS, 주식수, BPS, 유효세율(OP->NI 비율) 자동 산출
    anchor_by_p = {str(r["period"]): r for r in anchor}
    hist_eps = [anchor_by_p.get(y, {}).get("eps") for y in hist_years]

    shares = None
    latest_bps = None
    for r in reversed(anchor):
        if r.get("bps") and r["bps"] > 0:
            latest_bps = float(r["bps"])
            if r.get("equity_b") and r["equity_b"] > 0:
                shares = (float(r["equity_b"]) * 1e9) / latest_bps
                break
    if shares is None:
        for r in reversed(anchor):
            if r.get("eps") and abs(r["eps"]) > 1e-6 and r.get("ni_b"):
                shares = abs((float(r["ni_b"]) * 1e9) / float(r["eps"]))
                break

    price = get_num(company_props, "Price")
    per_cur = get_num(company_props, "PER")
    pbr_cur = get_num(company_props, "PBR")
    fwd_per_cur = get_num(company_props, "Fwd_PER")
    cons_eps_fy1 = get_num(company_props, "Cons_EPS_FY1")
    cons_eps_fy2 = get_num(company_props, "Cons_EPS_FY2")
    cons_rev_g = get_num(company_props, "Cons_Rev_Growth")  # Notion Percent -> 소수 (예: 0.15)
    cons_tp = get_num(company_props, "Cons_TP")
    val_method = get_text(company_props, "Val_Method")
    target_mult_prop = get_num(company_props, "Target_Multiple")

    if latest_bps is None and price and pbr_cur and pbr_cur > 0:
        latest_bps = round(price / pbr_cur, 2)
    if shares is None:
        mcap_b = get_num(company_props, "Market_Cap_USD_B")
        if mcap_b and price and price > 0:
            fx = 1400.0 if currency == "KRW" else 1.0
            shares = (mcap_b * 1e9 * fx) / price
        else:
            shares = 1e8  # 안전 기본값

    # 유효세율(영업이익 -> 지배순이익 차감률) 자동 추정
    tax_samples = []
    for r in anchor[-3:]:
        op_v, ni_v = r.get("op"), r.get("ni")
        if op_v and op_v > 0 and ni_v is not None and ni_v > 0:
            ratio = 1.0 - (ni_v / op_v)
            if 0.0 <= ratio <= 0.45:
                tax_samples.append(ratio)
    eff_tax_pct = round((statistics.median(tax_samples) if tax_samples else 0.22) * 100.0, 1)

    # 최신 분기 누적(예: 2026.3Q누적) 존재 시 연환산 성장률로 FY1 초기값 자동 세팅
    interim_idx = None
    interim_frac = None
    if base_idx < len(periods) - 1:
        last_p = periods[-1]
        if str(base_yr + 1) in last_p:
            interim_idx = len(periods) - 1
            if "3Q" in last_p or "3분기" in last_p:
                interim_frac = 0.75
            elif "2Q" in last_p or "1H" in last_p or "반기" in last_p:
                interim_frac = 0.50
            elif "1Q" in last_p or "1분기" in last_p:
                interim_frac = 0.25

    default_g1_global = round(max(-30.0, min(80.0, cons_rev_g * 100.0)), 1) if cons_rev_g is not None else 10.0
    base_tot_opm = data["total"]["opm"][base_idx] if data["total"]["opm"][base_idx] is not None else 12.0

    seg_inputs = []
    seg_base_sum = 0.0
    for seg in data.get("segments", []) or []:
        b_rev = seg["revenue"][base_idx]
        if b_rev is None:
            non_null = [v for v in seg["revenue"] if v is not None]
            b_rev = non_null[-1] if non_null else 0.0
        seg_base_sum += max(0.0, b_rev)

        # FY1 성장률 초기값
        g1 = default_g1_global
        if interim_idx is not None and interim_frac and b_rev > 0:
            int_rev = seg["revenue"][interim_idx]
            if int_rev is not None and int_rev > 0:
                ann_est = int_rev / interim_frac
                g1 = round(max(-40.0, min(180.0, (ann_est / b_rev - 1.0) * 100.0)), 1)
        g2 = round(max(-15.0, min(25.0, g1 * 0.45 if g1 > 20 else g1 * 0.75)), 1)
        g3 = round(max(-10.0, min(18.0, g2 * 0.75)), 1)

        # OPM 초기값 (최신 분기 -> 기준연도 -> 전사 OPM 순)
        opm_cur = None
        if interim_idx is not None and seg.get("opm") and seg["opm"][interim_idx] is not None:
            opm_cur = seg["opm"][interim_idx]
        elif seg.get("opm") and seg["opm"][base_idx] is not None:
            opm_cur = seg["opm"][base_idx]
        else:
            opm_vals = [v for v in (seg.get("opm") or []) if v is not None]
            opm_cur = opm_vals[-1] if opm_vals else base_tot_opm

        opm1 = round(float(opm_cur), 1)
        seg_inputs.append({
            "name": seg["name"],
            "base_rev": round(float(b_rev), 2),
            "g": [g1, g2, g3],
            "opm": [opm1, opm1, opm1],
        })

    # 내부거래 제거·기타 조정 비율 (기준연도 전사 매출 vs 사업부 합계 차이)
    base_tot_rev = data["total"]["revenue"][base_idx]
    elim_pct = 0.0
    if base_tot_rev and seg_base_sum > 0:
        raw_elim = (base_tot_rev - seg_base_sum) / seg_base_sum * 100.0
        if -35.0 <= raw_elim <= 25.0:
            elim_pct = round(raw_elim, 1)

    default_val_mode = "Fwd PBR" if val_method == "Fwd PBR" else "Fwd PER"
    if target_mult_prop and target_mult_prop > 0:
        default_mult = round(float(target_mult_prop), 2)
    elif default_val_mode == "Fwd PBR":
        default_mult = round(float(pbr_cur or 1.5), 2)
    else:
        default_mult = round(float(fwd_per_cur or per_cur or 12.0), 1)

    return {
        "storage_key": f"eq_fc_{market}_{ticker}_{base_yr}",
        "company": name,
        "market": market,
        "ticker": ticker,
        "currency": currency,
        "unit": unit,
        "unit_mult": unit_mult,
        "price": price,
        "shares_m": round(shares / 1e6, 2),
        "latest_bps": round(latest_bps, 2) if latest_bps is not None else None,
        "cons_eps_fy1": cons_eps_fy1,
        "cons_eps_fy2": cons_eps_fy2,
        "cons_tp": cons_tp,
        "base_yr": str(base_yr),
        "hist_years": hist_years,
        "hist_rev": hist_rev,
        "hist_op": hist_op,
        "hist_opm": hist_opm,
        "hist_eps": hist_eps,
        "est_years": [f"{base_yr + 1}E", f"{base_yr + 2}E", f"{base_yr + 3}E"],
        "default_val_mode": default_val_mode,
        "default_mult": default_mult,
        "default_tax_pct": eff_tax_pct,
        "default_elim_pct": elim_pct,
        "segments": seg_inputs,
    }


FORECAST_HTML_TEMPLATE = """<!doctype html>
<!-- ver:__TS_VER__ -->
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; min-height: 100%;
    background: #191919; color: #e5e7eb;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
  }
  body { padding: 10px 12px; }
  .wrap { display: flex; flex-direction: column; gap: 10px; max-width: 100%; }

  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding-bottom: 4px; border-bottom: 1px solid #2b2b2b;
  }
  .tb-left { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .tb-title { font-size: 14px; font-weight: 700; color: #f8fafc; }
  .tb-sub { font-size: 11px; color: #9ca3af; }
  .tb-actions { display: flex; gap: 6px; flex-wrap: wrap; }

  .btn {
    background: #262626; color: #d1d5db; border: 1px solid #374151;
    border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.12s ease;
  }
  .btn:hover { background: #303030; color: #fff; border-color: #6b7280; }
  .btn.active { background: #334155; color: #f8fafc; border-color: #60a5fa; }
  .btn.copy { background: #1e3a5f; color: #dbeafe; border-color: #3b82f6; }
  .btn.copy:hover { background: #2563eb; color: #fff; }

  .kpis {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
  }
  @media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 9px 12px; display: flex; flex-direction: column; gap: 3px;
  }
  .kpi-lbl { font-size: 10.5px; color: #9ca3af; font-weight: 600; }
  .kpi-val { font-size: 16px; font-weight: 700; color: #f8fafc; }
  .kpi-sub { font-size: 11px; color: #9ca3af; }
  .pos { color: #34d399; font-weight: 600; }
  .neg { color: #f87171; font-weight: 600; }

  .charts {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;
  }
  @media (max-width: 720px) { .charts { grid-template-columns: 1fr; } }
  .card {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 9px 12px 6px 12px; display: flex; flex-direction: column;
  }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between;
    gap: 6px; margin-bottom: 4px;
  }
  .card-title { font-size: 12.5px; font-weight: 700; color: #f3f4f6; }
  .tabs { display: flex; gap: 4px; }
  .tab-btn {
    background: #262626; color: #9ca3af; border: 1px solid #374151;
    border-radius: 5px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer;
  }
  .tab-btn.active { background: #334155; color: #f8fafc; border-color: #60a5fa; }
  .plot { width: 100%; height: 205px; }

  .ctrl-bar {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 8px 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  }
  .ctrl-item { display: flex; align-items: center; gap: 5px; font-size: 11px; color: #cbd5e1; }
  .ctrl-item label { color: #9ca3af; font-weight: 600; white-space: nowrap; }
  .ctrl-item input, .ctrl-item select {
    background: #141414; color: #f8fafc; border: 1px solid #374151;
    border-radius: 5px; padding: 3px 6px; font-size: 11px; font-weight: 600;
  }
  .ctrl-item input { width: 66px; text-align: right; }

  .tbl-wrap {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 8px 10px; overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th {
    color: #9ca3af; font-weight: 600; text-align: right; padding: 5px 6px;
    border-bottom: 1px solid #2f2f2f; white-space: nowrap; font-size: 10.5px;
  }
  th:first-child, td:first-child { text-align: left; }
  td { padding: 4px 6px; border-bottom: 1px solid #252525; text-align: right; white-space: nowrap; }
  tr.tot-row td {
    border-top: 1.5px solid #3f3f46; border-bottom: none;
    font-weight: 700; color: #f8fafc; padding-top: 7px; background: #222226;
  }
  .seg-name { font-weight: 600; color: #f3f4f6; }
  .num-in {
    width: 56px; background: #141414; color: #93c5fd; border: 1px solid #374151;
    border-radius: 4px; padding: 2px 4px; font-size: 11px; text-align: right; font-weight: 600;
  }
  .num-in:focus { outline: none; border-color: #60a5fa; color: #fff; }
  .muted { color: #9ca3af; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="tb-left">
      <span class="tb-title" id="hdr-title">향후 이익 추정 시뮬레이터</span>
      <span class="tb-sub" id="hdr-sub"></span>
    </div>
    <div class="tb-actions">
      <button class="btn active" id="sc-base" onclick="applyScenario('base')">Base</button>
      <button class="btn" id="sc-bull" onclick="applyScenario('bull')">Bull</button>
      <button class="btn" id="sc-bear" onclick="applyScenario('bear')">Bear</button>
      <button class="btn" onclick="resetDefaults()">초기화</button>
      <button class="btn copy" id="copy-btn" onclick="copyToNotion()">📋 노션 표 복사</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl">내 목표주가 (Target Price)</div>
      <div class="kpi-val" id="kpi-tp">-</div>
      <div class="kpi-sub" id="kpi-upside">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-eps-lbl">내 추정 EPS (FY1 / FY2)</div>
      <div class="kpi-val" id="kpi-eps">-</div>
      <div class="kpi-sub" id="kpi-fper">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">컨센서스 괴리 (Cons Gap)</div>
      <div class="kpi-val" id="kpi-gap">-</div>
      <div class="kpi-sub" id="kpi-cons-ref">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-op-lbl">FY1 추정 매출 · 영업이익</div>
      <div class="kpi-val" id="kpi-op">-</div>
      <div class="kpi-sub" id="kpi-opm">-</div>
    </div>
  </div>

  <div class="charts">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title" id="rev-chart-title">전사 매출 추이 & 추정</span>
        <span class="tb-sub">실선: 확정 · 점선: 내 추정</span>
      </div>
      <div class="plot" id="plot-rev"></div>
    </div>
    <div class="card">
      <div class="card-hdr">
        <span class="card-title" id="prof-chart-title">전사 수익성 & EPS 추정</span>
        <div class="tabs">
          <button class="tab-btn active" id="ptab-0" onclick="setRightTab(0)">OP</button>
          <button class="tab-btn" id="ptab-1" onclick="setRightTab(1)">OPM</button>
          <button class="tab-btn" id="ptab-2" onclick="setRightTab(2)">EPS vs 컨센</button>
        </div>
      </div>
      <div class="plot" id="plot-prof"></div>
    </div>
  </div>

  <div class="ctrl-bar">
    <div class="ctrl-item">
      <label>평가방식</label>
      <select id="in-valmode" onchange="onGlobalChange()">
        <option value="Fwd PER">Fwd PER</option>
        <option value="Fwd PBR">Fwd PBR</option>
      </select>
    </div>
    <div class="ctrl-item">
      <label>기준연도</label>
      <select id="in-basis" onchange="onGlobalChange()">
        <option value="0" id="opt-fy1">FY1</option>
        <option value="1" id="opt-fy2">FY2</option>
      </select>
    </div>
    <div class="ctrl-item">
      <label>적용배수(x)</label>
      <input type="number" id="in-mult" step="0.5" oninput="onGlobalChange()">
    </div>
    <div class="ctrl-item">
      <label>유효세율(%)</label>
      <input type="number" id="in-tax" step="1" oninput="onGlobalChange()">
    </div>
    <div class="ctrl-item">
      <label>내부거래조정(%)</label>
      <input type="number" id="in-elim" step="0.5" oninput="onGlobalChange()">
    </div>
    <div class="ctrl-item">
      <label>주식수(백만주)</label>
      <input type="number" id="in-shares" step="1" oninput="onGlobalChange()">
    </div>
  </div>

  <div class="tbl-wrap">
    <table>
      <thead>
        <tr id="tbl-head"></tr>
      </thead>
      <tbody id="tbl-body"></tbody>
    </table>
  </div>
</div>

<script>
const CFG = __DATA_JSON__;
let rightTab = 0;
let lastCalc = null;

function cloneDefaultState() {
  return {
    valMode: CFG.default_val_mode,
    basisIdx: 0,
    mult: CFG.default_mult,
    taxPct: CFG.default_tax_pct,
    elimPct: CFG.default_elim_pct,
    sharesM: CFG.shares_m,
    segs: CFG.segments.map(s => ({
      name: s.name,
      base_rev: s.base_rev,
      g: [...s.g],
      opm: [...s.opm]
    }))
  };
}

let STATE = cloneDefaultState();
try {
  const saved = localStorage.getItem(CFG.storage_key);
  if (saved) {
    const parsed = JSON.parse(saved);
    if (parsed && Array.isArray(parsed.segs) && parsed.segs.length === CFG.segments.length) {
      STATE = parsed;
    }
  }
} catch (e) {}

function saveState() {
  try { localStorage.setItem(CFG.storage_key, JSON.stringify(STATE)); } catch (e) {}
}

function fmtPrice(v) {
  if (v === null || v === undefined || !isFinite(v)) return "-";
  if (CFG.currency === "KRW") return Math.round(v).toLocaleString('en-US') + "원";
  return "$" + v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtMoney(v) {
  if (v === null || v === undefined || !isFinite(v)) return "-";
  const d = (CFG.unit === "조원" || CFG.unit === "$B") ? (Math.abs(v) >= 10 ? 1 : 2) : (Math.abs(v) >= 1000 ? 0 : 1);
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}

function fmtPct(v, signed = false) {
  if (v === null || v === undefined || !isFinite(v)) return "-";
  const sign = signed && v > 0 ? "+" : "";
  return sign + v.toFixed(1) + "%";
}

function syncControlsFromState() {
  document.getElementById("in-valmode").value = STATE.valMode;
  document.getElementById("in-basis").value = String(STATE.basisIdx);
  document.getElementById("in-mult").value = STATE.mult;
  document.getElementById("in-mult").step = STATE.valMode === "Fwd PBR" ? "0.1" : "0.5";
  document.getElementById("in-tax").value = STATE.taxPct;
  document.getElementById("in-elim").value = STATE.elimPct;
  document.getElementById("in-shares").value = STATE.sharesM;
}

function renderTableSkeleton() {
  const [y1, y2, y3] = CFG.est_years;
  document.getElementById("hdr-title").textContent = `${CFG.company} (${CFG.ticker}) 향후 이익 추정 시뮬레이터`;
  document.getElementById("hdr-sub").textContent = `단위: ${CFG.unit} | 현재가: ${fmtPrice(CFG.price)} | 기준연도: ${CFG.base_yr}A`;
  document.getElementById("rev-chart-title").textContent = `전사 매출 추이 & 추정 (${CFG.unit})`;
  document.getElementById("opt-fy1").textContent = `FY1 (${y1})`;
  document.getElementById("opt-fy2").textContent = `FY2 (${y2})`;

  document.getElementById("tbl-head").innerHTML = `
    <th>사업부문</th>
    <th>${CFG.base_yr}A 매출</th>
    <th>${y1} 성장%</th><th>${y1} OPM%</th>
    <th>${y2} 성장%</th><th>${y2} OPM%</th>
    <th>${y3} 성장%</th><th>${y3} OPM%</th>
    <th>${y1} 매출</th><th>${y1} OP</th>
    <th>${y2} 매출</th><th>${y2} OP</th>
  `;

  const rowsHtml = STATE.segs.map((s, si) => `
    <tr>
      <td class="seg-name">${s.name}</td>
      <td class="muted">${fmtMoney(s.base_rev)}</td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="0" value="${s.g[0]}" oninput="onCellInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="0" value="${s.opm[0]}" oninput="onCellInput(this)"></td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="1" value="${s.g[1]}" oninput="onCellInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="1" value="${s.opm[1]}" oninput="onCellInput(this)"></td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="2" value="${s.g[2]}" oninput="onCellInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="2" value="${s.opm[2]}" oninput="onCellInput(this)"></td>
      <td id="c-r0-${si}">-</td>
      <td id="c-o0-${si}">-</td>
      <td id="c-r1-${si}">-</td>
      <td id="c-o1-${si}">-</td>
    </tr>
  `).join("") + `
    <tr class="tot-row">
      <td>전사 합계 (조정 반영)</td>
      <td id="tot-base">-</td>
      <td colspan="2" id="tot-m0">-</td>
      <td colspan="2" id="tot-m1">-</td>
      <td colspan="2" id="tot-m2">-</td>
      <td id="tot-r0">-</td>
      <td id="tot-o0">-</td>
      <td id="tot-r1">-</td>
      <td id="tot-o1">-</td>
    </tr>
  `;
  document.getElementById("tbl-body").innerHTML = rowsHtml;
}

function onCellInput(el) {
  const si = Number(el.dataset.si);
  const k = el.dataset.k;
  const yi = Number(el.dataset.yi);
  const v = parseFloat(el.value);
  STATE.segs[si][k][yi] = isFinite(v) ? v : 0;
  clearScenarioActive();
  recalcAndRender();
}

function onGlobalChange() {
  STATE.valMode = document.getElementById("in-valmode").value;
  STATE.basisIdx = Number(document.getElementById("in-basis").value);
  const m = parseFloat(document.getElementById("in-mult").value);
  const tx = parseFloat(document.getElementById("in-tax").value);
  const el = parseFloat(document.getElementById("in-elim").value);
  const sh = parseFloat(document.getElementById("in-shares").value);
  if (isFinite(m)) STATE.mult = m;
  if (isFinite(tx)) STATE.taxPct = tx;
  if (isFinite(el)) STATE.elimPct = el;
  if (isFinite(sh) && sh > 0) STATE.sharesM = sh;
  document.getElementById("in-mult").step = STATE.valMode === "Fwd PBR" ? "0.1" : "0.5";
  recalcAndRender();
}

function clearScenarioActive() {
  ["sc-base", "sc-bull", "sc-bear"].forEach(id => document.getElementById(id).classList.remove("active"));
}

function applyScenario(mode) {
  const base = cloneDefaultState();
  const gDelta = mode === "bull" ? 5.0 : (mode === "bear" ? -5.0 : 0.0);
  const opmDelta = mode === "bull" ? 2.0 : (mode === "bear" ? -2.0 : 0.0);
  const mFactor = mode === "bull" ? 1.15 : (mode === "bear" ? 0.85 : 1.0);

  STATE.segs = base.segs.map(s => ({
    name: s.name,
    base_rev: s.base_rev,
    g: s.g.map(v => Number((v + gDelta).toFixed(1))),
    opm: s.opm.map(v => Number((v + opmDelta).toFixed(1)))
  }));
  STATE.mult = Number((base.mult * mFactor).toFixed(STATE.valMode === "Fwd PBR" ? 2 : 1));
  syncControlsFromState();
  renderTableSkeleton();
  clearScenarioActive();
  document.getElementById("sc-" + mode).classList.add("active");
  recalcAndRender();
}

function resetDefaults() {
  STATE = cloneDefaultState();
  try { localStorage.removeItem(CFG.storage_key); } catch (e) {}
  syncControlsFromState();
  renderTableSkeleton();
  clearScenarioActive();
  document.getElementById("sc-base").classList.add("active");
  recalcAndRender();
}

function setRightTab(idx) {
  rightTab = idx;
  [0, 1, 2].forEach(i => document.getElementById("ptab-" + i).classList.toggle("active", i === idx));
  renderCharts();
}

function computeModel() {
  const elimMult = 1.0 + (STATE.elimPct / 100.0);
  const taxKeep = 1.0 - (STATE.taxPct / 100.0);
  const shares = Math.max(STATE.sharesM * 1e6, 1.0);

  const segProj = STATE.segs.map(s => {
    const revs = [];
    const ops = [];
    let prev = s.base_rev;
    for (let y = 0; y < 3; y++) {
      const r = prev * (1.0 + s.g[y] / 100.0);
      const o = r * (s.opm[y] / 100.0);
      revs.push(r);
      ops.push(o);
      prev = r;
    }
    return { name: s.name, base_rev: s.base_rev, revs, ops };
  });

  const estRev = [0, 1, 2].map(y => segProj.reduce((a, b) => a + b.revs[y], 0) * elimMult);
  const estOp = [0, 1, 2].map(y => segProj.reduce((a, b) => a + b.ops[y], 0));
  const estOpm = [0, 1, 2].map(y => estRev[y] > 0 ? (estOp[y] / estRev[y]) * 100.0 : 0);
  const estNi = estOp.map(o => o > 0 ? o * taxKeep : o);
  const estEps = estNi.map(ni => (ni * CFG.unit_mult) / shares);

  const baseBps = CFG.latest_bps || 0;
  const estBps = [];
  let curBps = baseBps;
  for (let y = 0; y < 3; y++) {
    curBps = curBps + estEps[y] * 0.75; // 사내유보율 75% 가정
    estBps.push(curBps);
  }

  const bIdx = STATE.basisIdx;
  const basisVal = STATE.valMode === "Fwd PBR" ? estBps[bIdx] : estEps[bIdx];
  const tp = (basisVal > 0 && STATE.mult > 0) ? basisVal * STATE.mult : null;
  const upside = (tp !== null && CFG.price && CFG.price > 0) ? ((tp - CFG.price) / CFG.price) * 100.0 : null;
  const impliedFper = (CFG.price && estEps[0] > 0) ? CFG.price / estEps[0] : null;

  const consEpsRef = bIdx === 0 ? CFG.cons_eps_fy1 : CFG.cons_eps_fy2;
  const epsGap = (consEpsRef && Math.abs(consEpsRef) > 0) ? ((estEps[bIdx] - consEpsRef) / Math.abs(consEpsRef)) * 100.0 : null;
  const tpGap = (tp !== null && CFG.cons_tp && CFG.cons_tp > 0) ? ((tp - CFG.cons_tp) / CFG.cons_tp) * 100.0 : null;

  return { segProj, estRev, estOp, estOpm, estNi, estEps, estBps, tp, upside, impliedFper, epsGap, tpGap };
}

function recalcAndRender() {
  saveState();
  lastCalc = computeModel();
  const c = lastCalc;
  const [y1, y2] = CFG.est_years;

  c.segProj.forEach((sp, si) => {
    document.getElementById(`c-r0-${si}`).textContent = fmtMoney(sp.revs[0]);
    document.getElementById(`c-o0-${si}`).textContent = fmtMoney(sp.ops[0]);
    document.getElementById(`c-r1-${si}`).textContent = fmtMoney(sp.revs[1]);
    document.getElementById(`c-o1-${si}`).textContent = fmtMoney(sp.ops[1]);
  });

  const histLastRev = CFG.hist_rev[CFG.hist_rev.length - 1];
  document.getElementById("tot-base").textContent = fmtMoney(histLastRev);
  [0, 1, 2].forEach(y => {
    const prevR = y === 0 ? histLastRev : c.estRev[y - 1];
    const gTot = prevR > 0 ? ((c.estRev[y] - prevR) / prevR) * 100.0 : null;
    document.getElementById(`tot-m${y}`).textContent = `${fmtPct(gTot, true)} / OPM ${c.estOpm[y].toFixed(1)}%`;
  });
  document.getElementById("tot-r0").textContent = fmtMoney(c.estRev[0]);
  document.getElementById("tot-o0").textContent = fmtMoney(c.estOp[0]);
  document.getElementById("tot-r1").textContent = fmtMoney(c.estRev[1]);
  document.getElementById("tot-o1").textContent = fmtMoney(c.estOp[1]);

  // KPI cards
  document.getElementById("kpi-tp").textContent = fmtPrice(c.tp);
  const upEl = document.getElementById("kpi-upside");
  if (c.upside !== null) {
    upEl.innerHTML = `현재가 대비 <span class="${c.upside >= 0 ? 'pos' : 'neg'}">${fmtPct(c.upside, true)}</span> (${STATE.valMode} ${STATE.mult}x)`;
  } else {
    upEl.textContent = `${STATE.valMode} ${STATE.mult}x`;
  }

  document.getElementById("kpi-eps-lbl").textContent = `내 추정 EPS (${y1} / ${y2})`;
  document.getElementById("kpi-eps").textContent = `${fmtPrice(c.estEps[0])} / ${fmtPrice(c.estEps[1])}`;
  document.getElementById("kpi-fper").textContent = c.impliedFper
    ? `내 기준 Fwd PER ${c.impliedFper.toFixed(1)}x`
    : (CFG.latest_bps ? `FY1 추정 BPS ${fmtPrice(c.estBps[0])}` : "-");

  const gapEl = document.getElementById("kpi-gap");
  if (c.epsGap !== null) {
    gapEl.innerHTML = `<span class="${c.epsGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.epsGap, true)}</span> <span class="muted" style="font-size:11px">(EPS)</span>`;
  } else if (c.tpGap !== null) {
    gapEl.innerHTML = `<span class="${c.tpGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.tpGap, true)}</span> <span class="muted" style="font-size:11px">(TP)</span>`;
  } else {
    gapEl.textContent = "컨센서스 없음";
  }
  const refParts = [];
  if (CFG.cons_eps_fy1) refParts.push(`컨센 EPS ${fmtPrice(CFG.cons_eps_fy1)}`);
  if (CFG.cons_tp) refParts.push(`컨센 TP ${fmtPrice(CFG.cons_tp)}`);
  document.getElementById("kpi-cons-ref").textContent = refParts.join(" · ") || "컨센서스 미제공 종목";

  document.getElementById("kpi-op-lbl").textContent = `${y1} 추정 매출 · 영업이익`;
  document.getElementById("kpi-op").textContent = `${fmtMoney(c.estRev[0])} / ${fmtMoney(c.estOp[0])} ${CFG.unit}`;
  document.getElementById("kpi-opm").textContent = `${y1} OPM ${c.estOpm[0].toFixed(1)}% → ${y2} OPM ${c.estOpm[1].toFixed(1)}%`;

  renderCharts();
}

function renderCharts() {
  const c = lastCalc;
  if (!c) return;
  const allLabels = [...CFG.hist_years, ...CFG.est_years];
  const nHist = CFG.hist_years.length;
  const xHist = CFG.hist_years.map((_, i) => i);
  const xEst = [nHist - 1, ...CFG.est_years.map((_, i) => nHist + i)];
  const xAll = allLabels.map((_, i) => i);

  // 1) 매출 차트
  const yRevHist = CFG.hist_rev;
  const yRevEst = [yRevHist[nHist - 1], ...c.estRev];
  const revVals = [...yRevHist, ...c.estRev].filter(v => v !== null && isFinite(v));
  const revMax = Math.max(...revVals, 1) * 1.24;

  const revTraces = [
    {
      x: xHist, y: yRevHist, type: 'scatter', mode: 'lines+markers+text',
      text: yRevHist.map(fmtMoney), textposition: 'top center', textfont: { size: 10, color: '#d1d5db' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(224,122,95,0.12)',
      line: { color: '#e07a5f', width: 2.2 }, marker: { size: 5, color: '#e07a5f' },
      name: '확정 매출', hovertemplate: '%{text} ' + CFG.unit + '<extra>확정</extra>'
    },
    {
      x: xEst, y: yRevEst, type: 'scatter', mode: 'lines+markers+text',
      text: ['', ...c.estRev.map(fmtMoney)], textposition: 'top center', textfont: { size: 10.5, color: '#93c5fd' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(96,165,250,0.10)',
      line: { color: '#60a5fa', width: 2.2, dash: 'dash' }, marker: { size: 6, color: '#60a5fa' },
      name: '내 추정', hovertemplate: '%{text} ' + CFG.unit + '<extra>추정</extra>'
    }
  ];

  Plotly.react('plot-rev', revTraces, {
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 46, r: 24, t: 16, b: 26 },
    xaxis: {
      tickmode: 'array', tickvals: xAll, ticktext: allLabels,
      range: [-0.45, allLabels.length - 0.55], showgrid: false,
      tickfont: { size: 9.5, color: '#9ca3af' }
    },
    yaxis: {
      range: [0, revMax], exponentformat: 'none', separatethousands: true,
      showgrid: true, gridcolor: 'rgba(156,163,175,0.11)',
      tickfont: { size: 9.5, color: '#9ca3af' },
      ticksuffix: CFG.unit === '조원' ? '조' : ''
    },
    showlegend: false
  }, { displayModeBar: false, responsive: true });

  // 2) 수익성 & EPS 차트
  let yH, yE, unitSfx = '', fmtFn = fmtMoney, colH = '#f2cc8f', colE = '#60a5fa';
  const extraTraces = [];
  if (rightTab === 0) {
    yH = CFG.hist_op; yE = [yH[nHist - 1], ...c.estOp];
    unitSfx = CFG.unit === '조원' ? '조' : '';
  } else if (rightTab === 1) {
    yH = CFG.hist_opm; yE = [yH[nHist - 1], ...c.estOpm];
    unitSfx = '%'; fmtFn = v => v !== null && isFinite(v) ? v.toFixed(1) + '%' : '';
    colH = '#81b29a';
  } else {
    yH = CFG.hist_eps; yE = [yH[nHist - 1], ...c.estEps];
    fmtFn = v => v !== null && isFinite(v)
      ? (CFG.currency === 'KRW' ? Math.round(v).toLocaleString('en-US') : v.toFixed(2))
      : '';
    colH = '#c084fc';
    const cx = [], cy = [];
    if (CFG.cons_eps_fy1) { cx.push(nHist); cy.push(CFG.cons_eps_fy1); }
    if (CFG.cons_eps_fy2) { cx.push(nHist + 1); cy.push(CFG.cons_eps_fy2); }
    if (cx.length) {
      extraTraces.push({
        x: cx, y: cy, type: 'scatter', mode: 'markers+text',
        text: cy.map(v => '컨센 ' + fmtFn(v)), textposition: 'bottom center',
        textfont: { size: 9.5, color: '#9ca3af' }, cliponaxis: false,
        marker: { size: 8, symbol: 'diamond', color: '#9ca3af', line: { color: '#191919', width: 1 } },
        name: '컨센서스 EPS', hovertemplate: '컨센서스: %{y:,.1f}<extra></extra>'
      });
    }
  }

  const allProf = [...yH, ...yE.slice(1), ...(extraTraces[0] ? extraTraces[0].y : [])].filter(v => v !== null && isFinite(v));
  const pMinV = allProf.length ? Math.min(0, ...allProf) : 0;
  const pMaxV = allProf.length ? Math.max(...allProf) : 10;
  const pSpan = Math.max(Math.abs(pMaxV - pMinV), 1);

  const profTraces = [
    {
      x: xHist, y: yH, type: 'scatter', mode: 'lines+markers+text',
      text: yH.map(fmtFn), textposition: 'top center', textfont: { size: 10, color: '#d1d5db' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(242,204,143,0.10)',
      line: { color: colH, width: 2.2 }, marker: { size: 5, color: colH },
      name: '확정'
    },
    {
      x: xEst, y: yE, type: 'scatter', mode: 'lines+markers+text',
      text: ['', ...yE.slice(1).map(fmtFn)], textposition: 'top center', textfont: { size: 10.5, color: '#93c5fd' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(96,165,250,0.09)',
      line: { color: colE, width: 2.2, dash: 'dash' }, marker: { size: 6, color: colE },
      name: '내 추정'
    },
    ...extraTraces
  ];

  Plotly.react('plot-prof', profTraces, {
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 48, r: 24, t: 16, b: 26 },
    xaxis: {
      tickmode: 'array', tickvals: xAll, ticktext: allLabels,
      range: [-0.45, allLabels.length - 0.55], showgrid: false,
      tickfont: { size: 9.5, color: '#9ca3af' }
    },
    yaxis: {
      range: [pMinV < 0 ? pMinV - pSpan * 0.24 : 0, pMaxV + pSpan * 0.28],
      exponentformat: 'none', separatethousands: true,
      showgrid: true, gridcolor: 'rgba(156,163,175,0.11)',
      zeroline: true, zerolinecolor: 'rgba(156,163,175,0.28)',
      tickfont: { size: 9.5, color: '#9ca3af' },
      ticksuffix: unitSfx
    },
    showlegend: false
  }, { displayModeBar: false, responsive: true });
}

function copyToNotion() {
  const c = lastCalc;
  if (!c) return;
  const [y1, y2, y3] = CFG.est_years;
  const bIdx = STATE.basisIdx;
  const epsOut = CFG.currency === "KRW" ? Math.round(c.estEps[bIdx]) : Number(c.estEps[bIdx].toFixed(2));
  const bpsOut = CFG.currency === "KRW" ? Math.round(c.estBps[bIdx]) : Number(c.estBps[bIdx].toFixed(2));

  const lines = [
    `### 📌 ${CFG.company} (${CFG.ticker}) 자체 이익 추정 스냅샷`,
    `- **상단 DB 속성 입력값:** \`Val_Method\` = **${STATE.valMode}** | \`My_EPS_FY1\` = **${epsOut}** | \`My_BPS_FY1\` = **${bpsOut}** | \`Target_Multiple\` = **${STATE.mult}** → 목표주가 **${fmtPrice(c.tp)}** (현재가 대비 **${fmtPct(c.upside, true)}**)`,
    `- **주요 가정:** 유효세율 ${STATE.taxPct}% · 내부거래조정 ${STATE.elimPct}% · 주식수 ${STATE.sharesM}백만주`,
    ``,
    `| 구분 (${CFG.unit}) | ${CFG.base_yr}A | ${y1} | ${y2} | ${y3} |`,
    `| :--- | :---: | :---: | :---: | :---: |`,
    `| **전사 매출** | ${fmtMoney(CFG.hist_rev[CFG.hist_rev.length - 1])} | ${fmtMoney(c.estRev[0])} | ${fmtMoney(c.estRev[1])} | ${fmtMoney(c.estRev[2])} |`,
    `| **전사 영업이익** | ${fmtMoney(CFG.hist_op[CFG.hist_op.length - 1])} | ${fmtMoney(c.estOp[0])} | ${fmtMoney(c.estOp[1])} | ${fmtMoney(c.estOp[2])} |`,
    `| **전사 OPM (%)** | ${fmtPct(CFG.hist_opm[CFG.hist_opm.length - 1])} | ${fmtPct(c.estOpm[0])} | ${fmtPct(c.estOpm[1])} | ${fmtPct(c.estOpm[2])} |`,
    `| **추정 EPS** | ${fmtPrice(CFG.hist_eps[CFG.hist_eps.length - 1])} | ${fmtPrice(c.estEps[0])} | ${fmtPrice(c.estEps[1])} | ${fmtPrice(c.estEps[2])} |`,
  ];
  c.segProj.forEach((sp, si) => {
    const s = STATE.segs[si];
    lines.push(`| ▸ ${sp.name} 매출 (OPM) | ${fmtMoney(sp.base_rev)} | ${fmtMoney(sp.revs[0])} (${s.opm[0]}%) | ${fmtMoney(sp.revs[1])} (${s.opm[1]}%) | ${fmtMoney(sp.revs[2])} (${s.opm[2]}%) |`);
  });

  const md = lines.join("\\n");
  const done = () => {
    const btn = document.getElementById("copy-btn");
    btn.textContent = "복사됨 ✓ (노션에 Ctrl+V)";
    setTimeout(() => { btn.textContent = "📋 노션 표 복사"; }, 2200);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(md).then(done).catch(() => fallbackCopy(md, done));
  } else {
    fallbackCopy(md, done);
  }
}

function fallbackCopy(text, cb) {
  const ta = document.createElement("textarea");
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch (e) {}
  document.body.removeChild(ta);
  cb();
}

syncControlsFromState();
renderTableSkeleton();
recalcAndRender();
window.addEventListener('resize', () => {
  Plotly.Plots.resize('plot-rev');
  Plotly.Plots.resize('plot-prof');
});
</script>
</body>
</html>"""


def render_forecast_html(payload: dict, out_path: Path, ts_ver: str) -> None:
    html_out = (
        FORECAST_HTML_TEMPLATE
        .replace("__TS_VER__", ts_ver)
        .replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    )
    out_path.write_text(html_out, encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. 노션 블록 조립 & 배포 확인 후 삽입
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


def b_divider() -> dict:
    return {"object": "block", "type": "divider", "divider": {}}


def b_embed(url: str) -> dict:
    return {"object": "block", "type": "embed", "embed": {"url": url}}


def b_columns(cols: list[list[dict]]) -> dict:
    return {
        "object": "block",
        "type": "column_list",
        "column_list": {
            "children": [
                {"object": "block", "type": "column", "column": {"children": c}}
                for c in cols
            ]
        },
    }


def b_raw_table(periods: list[str], data: dict) -> dict:
    unit = data.get("unit", "")
    header = [f"구분 ({unit} / %)"] + periods
    rows = [header]

    def fmt_cell(v, is_pct: bool = False) -> str:
        if v is None:
            return "-"
        if is_pct:
            return f"{v:.1f}%"
        return f"{v:,.2f}" if unit in ("조원", "$B") else f"{v:,.1f}"

    rows.append(["전사 매출"] + [fmt_cell(v) for v in data["total"]["revenue"]])
    if any(v is not None for v in data["total"]["op"]):
        rows.append(["전사 영업이익"] + [fmt_cell(v) for v in data["total"]["op"]])
    if any(v is not None for v in data["total"]["opm"]):
        rows.append(["전사 OPM (%)"] + [fmt_cell(v, True) for v in data["total"]["opm"]])

    for seg in data.get("segments", []) or []:
        rows.append([f"[대] {seg['name']} 매출"] + [fmt_cell(v) for v in seg["revenue"]])
        if any(v is not None for v in seg.get("op", [])):
            rows.append([f"[대] {seg['name']} OP"] + [fmt_cell(v) for v in seg["op"]])
        if any(v is not None for v in seg.get("opm", [])):
            rows.append([f"[대] {seg['name']} OPM"] + [fmt_cell(v, True) for v in seg["opm"]])
        for sub in seg.get("sub_segments", []) or []:
            rows.append([f"  └ {sub['name']} 매출"] + [fmt_cell(v) for v in sub["revenue"]])

    width = len(header)
    table_rows = []
    for r in rows[:95]:
        padded = (r + ["-"] * width)[:width]
        table_rows.append({
            "object": "block",
            "type": "table_row",
            "table_row": {
                "cells": [[{"type": "text", "text": {"content": str(cell)[:120]}}] for cell in padded]
            },
        })
    return {
        "object": "block",
        "type": "table",
        "table": {
            "table_width": width,
            "has_column_header": True,
            "has_row_header": True,
            "children": table_rows,
        },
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

    for i in range(0, len(main_blocks), 80):
        notion_request(
            "PATCH",
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            {"children": main_blocks[i : i + 80]},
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
    anchor: list[dict],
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

    op_tabs = [{"label": "OP", "values": data["total"]["op"], "unit": unit, "color": "#f2cc8f"}]
    if any(v is not None for v in data["total"]["opm"]):
        op_tabs.append({"label": "OPM", "values": data["total"]["opm"], "unit": "%", "color": "#81b29a"})

    overview_cards = [
        {
            "title": f"전사 매출 ({unit})",
            "tabs": [{"label": "Rev", "values": data["total"]["revenue"], "unit": unit, "color": "#e07a5f"}],
        },
        {
            "title": f"전사 영업이익 ({unit} / %)",
            "tabs": op_tabs,
        },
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
            if any(v is not None for v in sub.get("opm", [])):
                s_tabs.append({"label": "OPM", "values": sub["opm"], "unit": "%", "color": "#81b29a"})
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
                s_bullets = [b_bullet(t) for t in (sub.get("bullets") or [])[:3]]
                cell.extend(s_bullets or [b_bullet("공시 세부 항목 참고")])
                sub_cols.append(cell)
            blocks.append(b_columns(sub_cols))
        elif len(subs) == 1:
            sub = subs[0]
            blocks.append(b_para(f"└ {sub['name']}", bold=True))
            for t in (sub.get("bullets") or [])[:3]:
                blocks.append(b_bullet(t))

    # 향후 이익 추정 인터랙티브 시뮬레이터 임베드 생성
    fc_payload = build_forecast_payload(name, market, ticker, currency, company_props, data, anchor)
    fc_fname = f"{prefix}_forecast.html"
    render_forecast_html(fc_payload, SEG_DIR / fc_fname, ts_ver)
    fc_url = f"{pages_base}/segments/{fc_fname}?v={ts_ver}"
    probe_urls.append(fc_url)

    blocks.append(b_divider())
    blocks.append(b_heading(2, "• 향후 이익 추정 & 밸류에이션 시뮬레이터"))
    blocks.append(
        b_para(
            "💡 아래 사업부별 성장률·OPM·멀티플을 직접 수정해 목표주가와 컨센서스 괴리를 점검하세요. 확정 시나리오는 [📋 노션 표 복사]로 이 구역 아래([AUTO_SEG_END] 밖)에 붙여넣으면 자동 갱신 시에도 영구 보존됩니다.",
            color="gray",
            italic=True,
        )
    )
    blocks.append(b_embed(fc_url))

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
    parser = argparse.ArgumentParser(description="Auto-build segment charts & interactive forecast simulator in Notion.")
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
                it["page_id"],
                it["main_blocks"],
                it["toggle_title"],
                it["raw_table"],
                it["end_marker"],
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
        else:
            if stg == args.stage:
                targets.append(p)

    print(f"[INFO] Segment + Forecast sync targets={len(targets)} | StartYear={args.start_year} | Models={gemini_models[:4]}")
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
        currency = get_text(pr, "Currency").upper() or ("KRW" if market == "KR" else "USD")

        if not filing_id or market not in ("KR", "US"):
            print(f"[SKIP] {name}: Filing_ID or Market missing")
            continue

        try:
            print(f"[RUN] {name} ({market}:{ticker}) | Filing_ID={filing_id}")
            if market == "KR":
                filing_text, source_label = collect_kr_filing_context(filing_id, start_year=args.start_year)
            else:
                filing_text, source_label = collect_us_filing_context(filing_id, start_year=args.start_year)

            anchor = fetch_company_financials_history(fin_db_id, pid, currency, start_year=args.start_year)
            raw_json = extract_segments_with_gemini(
                name, market, currency, filing_text, anchor, gemini_models, start_year=args.start_year
            )
            norm_data, val_status = normalize_and_validate(raw_json, anchor, start_year=args.start_year)
            art = build_company_artifacts(
                name, market, ticker, currency, pr, norm_data, anchor, source_label, val_status, pages_base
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
            print(f"[ERROR] {name} ({ticker}): {e}")

    if args.prepare_manifest:
        Path(args.prepare_manifest).write_text(json.dumps(manifest_items, ensure_ascii=False), encoding="utf-8")

    if errors > 0:
        print(f"[FAIL] Completed with {errors} error(s).")
        sys.exit(1)


if __name__ == "__main__":
    main()
