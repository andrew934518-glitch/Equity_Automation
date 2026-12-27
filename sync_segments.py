import argparse
import hashlib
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
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
}
KST = timezone(timedelta(hours=9))
SEG_DIR = Path("docs/segments")
SEG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("docs/models")

MARKER_START = "[AUTO_SEG_START]"
MARKER_END = "[AUTO_SEG_END]"

# 종목·사업부별 정밀 인터랙티브 모델 레지스트리 (docs/models/ 기준)
# 여기에 없는 docs/models/{Market}_{Ticker}_*_deepdive.html 파일도 자동 탐색됩니다.
DEEPDIVE_MODELS: dict[str, list[dict]] = {
    "KR_005930": [
        {
            "file": "KR_005930_ds_deepdive.html",
            "segment_keywords": ["ds", "디바이스솔루션", "디바이스 솔루션", "반도체", "device solutions"],
            "title": "🔬 DS 4대 엔진 분기 정밀 모델 (HBM · DRAM · NAND · Foundry)",
            "note": "자동 갱신([AUTO_SEG_START/END]) 실행 시에도 DS 부문 아래에 자동 유지됩니다. 입력값은 브라우저(localStorage)에 보존되며, 파일 업데이트 시 최신 버전으로 자동 갱신됩니다.",
            "fallback_ver": "2",
        }
    ],
    # 향후 추가 예시:
    # "US_NVDA": [
    #     {
    #         "file": "US_NVDA_dc_deepdive.html",
    #         "segment_keywords": ["compute", "data center", "데이터센터"],
    #         "title": "🔬 Data Center 정밀 모델 (Compute · Networking · CoWoS)",
    #         "note": "자동 갱신 시에도 Compute & Networking 부문 아래에 자동 유지됩니다.",
    #         "fallback_ver": "1",
    #     }
    # ],
}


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


def resolve_deepdive_url(file_name: str, pages_base: str, fallback_ver: str = "1") -> str | None:
    local_path = MODELS_DIR / file_name
    base_url = f"{pages_base}/models/{file_name}"
    if local_path.exists() and local_path.is_file():
        ver = hashlib.sha256(local_path.read_bytes()).hexdigest()[:10]
        print(f"  -> [DEEPDIVE] Found local {local_path} (v={ver})")
        return f"{base_url}?v={ver}"

    probe_url = f"{base_url}?v={fallback_ver}"
    try:
        r = requests.head(probe_url, timeout=8, allow_redirects=True)
        if r.status_code == 200:
            print(f"  -> [DEEPDIVE] Local missing, keeping live URL: {probe_url}")
            return probe_url
    except requests.exceptions.RequestException:
        pass
    print(f"  -> [DEEPDIVE SKIP] Not found locally or live: {file_name}")
    return None


def get_company_deepdive_specs(prefix: str, pages_base: str) -> list[dict]:
    specs: list[dict] = []
    registered_files: set[str] = set()
    for cfg in DEEPDIVE_MODELS.get(prefix, []):
        fname = cfg["file"]
        registered_files.add(fname)
        url = resolve_deepdive_url(fname, pages_base, str(cfg.get("fallback_ver", "1")))
        if url:
            specs.append({**cfg, "url": url})

    if MODELS_DIR.exists():
        for path in sorted(MODELS_DIR.glob(f"{prefix}_*_deepdive.html")):
            if path.name in registered_files:
                continue
            mid = path.stem[len(prefix) + 1 : -len("_deepdive")].strip("_")
            url = resolve_deepdive_url(path.name, pages_base)
            if url:
                specs.append({
                    "file": path.name,
                    "segment_keywords": [mid.lower()] if mid else [],
                    "title": f"🔬 {mid.upper() or 'CORE'} 정밀 분석 모델",
                    "note": "docs/models/ 자동 감지 정밀 모델 (자동 갱신 시에도 유지됩니다).",
                    "url": url,
                })
    return specs


def segment_matches_keywords(seg_name: str, keywords: list[str]) -> bool:
    if not keywords:
        return False
    low = str(seg_name or "").lower()
    compact = re.sub(r"\s+", "", low)
    for kw in keywords:
        k = str(kw or "").strip().lower()
        if not k:
            continue
        if re.fullmatch(r"[a-z]{1,4}", k):
            if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", low):
                return True
        else:
            if k in low or re.sub(r"\s+", "", k) in compact:
                return True
    return False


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


def call_gemini_json(prompt: str, model_candidates: list[str], tag: str = "GEMINI", temperature: float = 0.1) -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    last_err = ""
    for m in model_candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(3):
            try:
                resp = requests.post(url, json=body, timeout=150)
            except requests.exceptions.RequestException as e:
                last_err = f"{m} network/timeout error: {e}"
                print(f"  -> [{tag} RETRY] {last_err}")
                time.sleep(6 * (attempt + 1))
                continue

            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", txt, flags=re.IGNORECASE)
                print(f"  -> [{tag} OK] via {m}")
                return json.loads(txt)

            last_err = f"{m} HTTP {resp.status_code}: {resp.text[:250]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_sec = 8 * (attempt + 1)
                print(f"  -> [{tag} BUSY] {m} returned {resp.status_code}, retry in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            print(f"  -> [{tag} FALLBACK] {m} returned {resp.status_code}, switching model...")
            break

    raise RuntimeError(f"All Gemini models failed ({tag}). Last error: {last_err}")


# ---------------------------------------------------------------------------
# 0. 네이버 증권 컨센서스 수집기 (KR 전용 — WiseReport 3개년 + 모바일 + PC)
# ---------------------------------------------------------------------------
def parse_kor_num(raw) -> float | None:
    if raw is None:
        return None
    s = re.sub(r"<[^>]+>", "", str(raw))
    s = html_lib.unescape(s).replace(",", "").replace("원", "").replace("%", "").replace("배", "").strip()
    if not s or s in ("-", "N/A", "nan", "None", "적자지속", "흑자전환", "적자전환"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def strip_tags(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html_lib.unescape(txt)).strip()


def match_naver_metric_key(label: str) -> str | None:
    clean = re.sub(r"\s+", "", label)
    if clean.startswith("매출액") or clean == "영업수익":
        return "rev"
    if clean == "영업이익":
        return "op"
    if "영업이익률" in clean:
        return "opm"
    if "당기순이익(지배)" in clean or "지배주주순이익" in clean:
        return "ni_ctrl"
    if clean == "당기순이익":
        return "ni"
    if clean.startswith("EPS"):
        return "eps"
    if clean.startswith("BPS"):
        return "bps"
    if clean.startswith("PER"):
        return "per"
    if clean.startswith("PBR"):
        return "pbr"
    if clean.startswith("ROE"):
        return "roe"
    return None


def fetch_naver_consensus(ticker: str) -> dict:
    code = ticker.strip().zfill(6)
    out: dict = {"source": "", "target_price": None, "recomm_mean": None, "years": {}}
    sources_used: list[str] = []

    def merge_year_metric(yr: str, key: str, val: float | None, overwrite: bool = False):
        if val is None:
            return
        yd = out["years"].setdefault(yr, {})
        if key == "ni_ctrl":
            yd["ni"] = val
            yd["_ni_ctrl"] = True
            return
        if key == "ni" and yd.get("_ni_ctrl"):
            return
        if overwrite or yd.get(key) is None:
            yd[key] = val

    try:
        c101_url = f"https://navercomp.wisereport.co.kr/v2/company/c1010001.aspx?cmp_cd={code}"
        r1 = requests.get(c101_url, headers={**BROWSER_HEADERS, "Referer": "https://finance.naver.com/"}, timeout=15)
        if r1.status_code == 200:
            t1 = r1.text
            tp_m = re.search(r"목표주가[^0-9]{0,80}([0-9,]{3,})", t1)
            if tp_m and out["target_price"] is None:
                out["target_price"] = parse_kor_num(tp_m.group(1))

            enc_m = re.search(r"encparam\s*:\s*['\"]([^'\"]+)['\"]", t1)
            id_m = re.search(r"cF1001\.aspx[\s\S]{0,400}?id\s*:\s*['\"]([A-Za-z0-9]+)['\"]", t1)
            if not id_m:
                id_m = re.search(r"id\s*:\s*['\"]([A-Za-z0-9]{8,20})['\"]", t1)
            if enc_m:
                ajax_params = {
                    "cmp_cd": code,
                    "fin_typ": "0",
                    "freq_typ": "Y",
                    "encparam": enc_m.group(1),
                }
                if id_m:
                    ajax_params["id"] = id_m.group(1)
                r2 = requests.get(
                    "https://navercomp.wisereport.co.kr/v2/company/ajax/cF1001.aspx",
                    params=ajax_params,
                    headers={**BROWSER_HEADERS, "Referer": c101_url, "X-Requested-With": "XMLHttpRequest"},
                    timeout=15,
                )
                if r2.status_code == 200 and "<table" in r2.text.lower():
                    tbl_html = r2.text
                    thead_m = re.search(r"(?is)<thead[^>]*>(.*?)</thead>", tbl_html)
                    tbody_m = re.search(r"(?is)<tbody[^>]*>(.*?)</tbody>", tbl_html)
                    if thead_m and tbody_m:
                        col_meta: list[tuple[str, bool]] = []
                        for tr_h in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", thead_m.group(1)):
                            ths = [strip_tags(x) for x in re.findall(r"(?is)<th[^>]*>(.*?)</th>", tr_h)]
                            yr_cols = []
                            for th in ths:
                                ym = re.search(r"(20\d{2})\s*[./]\s*\d{2}", th)
                                if ym:
                                    is_e = "(E)" in th.upper() or "E)" in th.upper() or "컨센" in th
                                    yr_cols.append((ym.group(1), is_e))
                            if len(yr_cols) >= 3:
                                col_meta = yr_cols
                                break

                        if col_meta:
                            hit_any = False
                            for tr_b in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", tbody_m.group(1)):
                                th_m = re.search(r"(?is)<th[^>]*>(.*?)</th>", tr_b)
                                if not th_m:
                                    continue
                                mkey = match_naver_metric_key(strip_tags(th_m.group(1)))
                                if not mkey:
                                    continue
                                tds = re.findall(r"(?is)<td[^>]*>(.*?)</td>", tr_b)
                                for (yr, is_e), td_raw in zip(col_meta, tds):
                                    if is_e:
                                        v = parse_kor_num(td_raw)
                                        if v is not None:
                                            merge_year_metric(yr, mkey, v, overwrite=True)
                                            hit_any = True
                            if hit_any:
                                sources_used.append("WiseReport")
    except Exception as e:
        print(f"  -> [NAVER WiseReport WARN] {code}: {e}")

    try:
        r_int = requests.get(
            f"https://m.stock.naver.com/api/stock/{code}/integration",
            headers={**BROWSER_HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/total"},
            timeout=12,
        )
        if r_int.status_code == 200:
            cinfo = r_int.json().get("consensusInfo") or {}
            tp_v = parse_kor_num(cinfo.get("priceTargetMean"))
            if tp_v and tp_v > 0:
                out["target_price"] = tp_v
                sources_used.append("NaverMobile")
            rm_v = parse_kor_num(cinfo.get("recommMean"))
            if rm_v:
                out["recomm_mean"] = rm_v
    except Exception as e:
        print(f"  -> [NAVER Integration WARN] {code}: {e}")

    try:
        r_fin = requests.get(
            f"https://m.stock.naver.com/api/stock/{code}/finance/annual",
            headers={**BROWSER_HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/finance/annual"},
            timeout=12,
        )
        if r_fin.status_code == 200:
            finfo = r_fin.json().get("financeInfo") or {}
            titles = finfo.get("trTitleList") or []
            cons_cols = []
            for t in titles:
                t_str = str(t.get("title", ""))
                is_c = str(t.get("isConsensus", "")).upper() == "Y" or "(E)" in t_str.upper()
                ym = re.search(r"(20\d{2})", t_str)
                if is_c and ym:
                    cons_cols.append((str(t.get("key", "")), ym.group(1)))
            if cons_cols:
                hit_m = False
                for row in finfo.get("rowList") or []:
                    mkey = match_naver_metric_key(str(row.get("title", "")))
                    if not mkey:
                        continue
                    cols_map = row.get("columns") or {}
                    for ckey, yr in cons_cols:
                        cell = cols_map.get(ckey) or {}
                        v = parse_kor_num(cell.get("value"))
                        if v is not None:
                            merge_year_metric(yr, mkey, v, overwrite=False)
                            hit_m = True
                if hit_m and "NaverMobile" not in sources_used:
                    sources_used.append("NaverMobile")
    except Exception as e:
        print(f"  -> [NAVER Annual API WARN] {code}: {e}")

    if out["target_price"] is None or not out["years"]:
        try:
            r_pc = requests.get(
                f"https://finance.naver.com/item/main.naver?code={code}",
                headers=BROWSER_HEADERS,
                timeout=12,
            )
            if r_pc.status_code == 200:
                pc_html = r_pc.text
                if out["target_price"] is None:
                    m_tp = re.search(r"투자의견[\s\S]{0,600}?목표주가[\s\S]{0,200}?<em[^>]*>([0-9,]+)</em>", pc_html)
                    if m_tp:
                        out["target_price"] = parse_kor_num(m_tp.group(1))
                if not out["years"]:
                    sec_m = re.search(r"(?is)class=\"section cop_analysis\"[\s\S]*?<table[^>]*>(.*?)</table>", pc_html)
                    if sec_m:
                        tbl = sec_m.group(1)
                        th_m = re.search(r"(?is)<thead[^>]*>(.*?)</thead>", tbl)
                        tb_m = re.search(r"(?is)<tbody[^>]*>(.*?)</tbody>", tbl)
                        if th_m and tb_m:
                            yr_cols = []
                            for tr_h in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", th_m.group(1)):
                                ths = [strip_tags(x) for x in re.findall(r"(?is)<th[^>]*>(.*?)</th>", tr_h)]
                                found = [
                                    (re.search(r"(20\d{2})", x).group(1), "(E)" in x.upper())
                                    for x in ths
                                    if re.search(r"20\d{2}\.\d{2}", x)
                                ]
                                if len(found) >= 4:
                                    yr_cols = found[:4]
                                    break
                            for tr_b in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", tb_m.group(1)):
                                label_m = re.search(r"(?is)<th[^>]*>(.*?)</th>", tr_b)
                                if not label_m:
                                    continue
                                mkey = match_naver_metric_key(strip_tags(label_m.group(1)))
                                if not mkey:
                                    continue
                                tds = re.findall(r"(?is)<td[^>]*>(.*?)</td>", tr_b)[:4]
                                for (yr, is_e), td_raw in zip(yr_cols, tds):
                                    if is_e:
                                        merge_year_metric(yr, mkey, parse_kor_num(td_raw), overwrite=False)
                            if out["years"]:
                                sources_used.append("NaverPC")
        except Exception as e:
            print(f"  -> [NAVER PC WARN] {code}: {e}")

    for yr, yd in out["years"].items():
        yd.pop("_ni_ctrl", None)
        if yd.get("opm") is None and yd.get("rev") and yd["rev"] > 0 and yd.get("op") is not None:
            yd["opm"] = round((yd["op"] / yd["rev"]) * 100.0, 1)

    if sources_used:
        out["source"] = f"네이버 증권 컨센서스 ({'·'.join(dict.fromkeys(sources_used))})"
    print(f"  -> [NAVER CONS] {code} | TP={out['target_price']} | Years={sorted(out['years'].keys())} | Src={out['source'] or 'None'}")
    return out


# ---------------------------------------------------------------------------
# 1. 공시 원문 추출 (수치 발췌용 + 매출/OP 동인 심층 발췌용 동시 생성)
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


def slice_driver_windows(
    full_text: str,
    keywords: list[str],
    window: int = 11000,
    max_total: int = 68000,
) -> str:
    chunks: list[str] = []
    seen_ranges: list[tuple[int, int]] = []
    lower_txt = full_text.lower()
    doc_len = len(full_text)
    toc_cutoff = int(doc_len * 0.035) if doc_len > 60000 else 0

    for kw in keywords:
        start_search = 0
        hits = 0
        while hits < 2:
            idx = lower_txt.find(kw.lower(), start_search)
            if idx == -1:
                break
            start_search = idx + len(kw)
            s = max(0, idx - 500)
            e = min(doc_len, idx + window)
            if any(not (e <= rs or s >= re_) for rs, re_ in seen_ranges):
                continue
            snippet = full_text[s:e]
            if idx < toc_cutoff and not has_numeric_table(snippet) and snippet.count(".") < 6:
                continue
            seen_ranges.append((s, e))
            chunks.append(f"\n--- [동인 발췌: {kw}] ---\n{snippet}")
            hits += 1
            if sum(len(c) for c in chunks) >= max_total:
                return "\n".join(chunks)[:max_total]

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


def collect_kr_filing_context(corp_code: str, start_year: int = 2020) -> tuple[str, str, str]:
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

    driver_keywords = [
        "이사의 경영진단",
        "영업실적",
        "주요 제품 등의 가격변동추이",
        "가격변동추이",
        "주요 제품 및 서비스",
        "원재료 및 생산설비",
        "주요 원재료",
        "생산능력",
        "생산실적",
        "가동률",
        "설비의 신설",
        "향후 투자계획",
        "투자계획",
        "매출 및 수주상황",
        "수주현황",
        "주요 매출처",
        "판매경로",
        "연구개발활동",
        "환위험",
    ]

    num_parts, drv_parts, labels = [], [], []
    for item, is_recent in selected[:5]:
        rno, rnm, rdt = item["rcept_no"], item["report_nm"], item["rcept_dt"]
        labels.append(f"{rnm}({rdt})")
        print(f"  -> Downloading DART {rnm} ({rno})...")
        txt = fetch_dart_document_text(rno)
        sliced = slice_relevant_windows(
            txt,
            table_keywords=table_keywords,
            prose_keywords=prose_keywords if is_recent else (),
            table_window=26000,
            prose_window=8000,
            max_total=42000 if is_recent else 34000,
        )
        num_parts.append(f"=== DART 공시: {rnm} ({rdt}) ===\n{sliced}")

        if is_recent:
            drv_cap = 70000 if "사업보고서" in rnm or "증권신고서" in rnm else 58000
            drv_sliced = slice_driver_windows(txt, driver_keywords, window=10500, max_total=drv_cap)
            drv_parts.append(f"=== DART 심층 공시: {rnm} ({rdt}) ===\n{drv_sliced}")
        time.sleep(0.2)

    return "\n\n".join(num_parts)[:165000], "\n\n".join(drv_parts)[:130000], ", ".join(labels)


def collect_us_filing_context(cik: str, start_year: int = 2020) -> tuple[str, str, str]:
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

    driver_keywords = [
        "results of operations",
        "gross margin",
        "gross profit",
        "operating expenses",
        "segment revenue",
        "manufacturing",
        "supply chain",
        "purchase commitments",
        "purchase obligations",
        "supply agreements",
        "concentration",
        "major customers",
        "remaining performance obligations",
        "backlog",
        "deferred revenue",
        "capital expenditures",
        "inventory",
    ]

    num_parts, drv_parts, labels = [], [], []
    for (form, dt, acc, doc), is_recent in chosen[:4]:
        doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{doc}"
        print(f"  -> Downloading SEC {form} ({dt})...")
        html = requests.get(doc_url, headers=SEC_HEADERS, timeout=45).text
        txt = html_to_structured_text(html)
        sliced = slice_relevant_windows(
            txt,
            table_keywords=table_keywords,
            prose_keywords=prose_keywords if is_recent else (),
            table_window=26000,
            prose_window=8000,
            max_total=42000 if is_recent else 34000,
        )
        num_parts.append(f"=== SEC Filing: {form} ({dt}) ===\n{sliced}")

        if is_recent:
            drv_cap = 70000 if form in ("10-K", "20-F") else 58000
            drv_sliced = slice_driver_windows(txt, driver_keywords, window=10500, max_total=drv_cap)
            drv_parts.append(f"=== SEC Deep Filing: {form} ({dt}) ===\n{drv_sliced}")
        labels.append(f"{form}({dt})")
        time.sleep(0.2)

    return "\n\n".join(num_parts)[:165000], "\n\n".join(drv_parts)[:130000], ", ".join(labels)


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
# 2-1. Step 1: Gemini 수치·계층 추출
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
7. 각 세부 사업부의 bullets는 2개 한국어 팩트 문장으로 작성하라(구체적 제품명·고객·과금/판가 요인 포함, 추상적 미사여구 금지).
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
          "bullets": ["세부 팩트 1", "세부 팩트 2"]
        }}
      ]
    }}
  ],
  "notes": "내부거래 제거, 단위 환산, 사업부 개편 등 특이사항 1줄"
}}

[공시 원문 발췌]
{filing_text}
"""
    return call_gemini_json(prompt, model_candidates, tag="STEP1_NUM", temperature=0.1)


# ---------------------------------------------------------------------------
# 2-2. Step 2: 사업부문별 매출·영업이익 핵심 동인 + 계산식(Q·P·C·F) 라벨 추출
# ---------------------------------------------------------------------------
def extract_segment_drivers_with_gemini(
    company: str,
    market: str,
    bm_type: str,
    norm_data: dict,
    driver_text: str,
    model_candidates: list[str],
) -> dict:
    periods = norm_data["periods"]
    unit = norm_data.get("unit", "")
    seg_snapshot = []
    for seg in norm_data.get("segments", []) or []:
        seg_snapshot.append({
            "name": seg["name"],
            "sub_segments": [s["name"] for s in (seg.get("sub_segments") or [])],
            "latest_periods": periods[-3:],
            "revenue": seg["revenue"][-3:],
            "op": seg["op"][-3:],
            "opm_pct": seg["opm"][-3:],
            "share_pct": seg["share"][-3:],
        })

    seg_list_str = json.dumps(seg_snapshot, ensure_ascii=False)
    bm_hint = bm_type or "미지정 (공시 내용 기반 자동 판별)"

    prompt = f"""너는 탑티어 기관 바이사이드 주식 애널리스트다.
아래 공시 심층 발췌문(최신 사업보고서/10-K 및 최신 분기보고서/10-Q)을 분석하여, '{company}'의 **각 사업부문별로 매출(Top-line)과 영업이익·마진(OP/OPM)에 실제로 영향을 주는 핵심 동인(Drivers)**과 **시뮬레이터 계산식(Q·P·C·F)용 맞춤 변수명**을 정밀 추출하라.

[기업 및 사업부 현황]
- 기업명: {company} ({market}) | BM_Type: {bm_hint} | 실적 단위: {unit}
- 분석 대상 사업부 목록 (아래 `name`을 정확히 그대로 사용할 것):
{seg_list_str}

[작성 원칙 — 엄격 준수]
1. **추상적 미사여구 전면 금지:** "높은 진입장벽", "기술 경쟁력 강화", "안정적 수익 창출", "글로벌 선도", "시장 수요 대응" 같은 빈 문장을 절대 쓰지 마라.
2. **숫자·고유명사·인과관계 강제:** 공시 원문에 등장하는 구체적 수치(판가 변동률, 점유율 %, 가동률 %, 생산능력, 원재료 가격 변동, CAPEX 투자액·기집행액·완공/가동 시점, 구매약정 총액, 고객 집중도 %, 수주잔고/RPO, 환율 민감도 등)와 구체적 명칭(제품·세대명, 공장·거점명, 주요 매입처/파운드리/고객사)을 근거로 **"무엇이 변하면 매출/OPM이 어떻게 움직이는지"** 인과관계로 써라.
3. **환각 절대 금지:** 공시 원문에 없는 숫자·공장명·고객사·일정은 절대 지어내지 마라.
4. 각 사업부문마다 아래 필드를 빠짐없이 채워라:
   - `rev_headline`: 해당 사업부 **매출 핵심 동인 1줄 요약** (구체적 팩트/수치 포함)
   - `op_headline`: 해당 사업부 **영업이익·OPM 핵심 동인 1줄 요약** (원가·고정비·레버리지·믹스 포함)
   - `watch_kpi`: 향후 이익 추정 시 **반드시 추적할 핵심 선행지표/일정 1줄**
   - `revenue_drivers`: 매출 변동 요인 상세 불릿 **2~4개**
   - `margin_drivers`: 영업이익·마진 변동 요인 상세 불릿 **2~4개**
   - `capex_supply_risks`: 설비투자(CAPEX)·생산거점/공급망·고객/매입처 집중도 **1~3개** (없으면 `[]`)
   - `formula_spec`: 시뮬레이터 드라이버 계산식(`매출 = 전기*(1+Q%)*(1+P%)`, `OP = 매출 - 변동비*(1+Q%)*(1+C%) - 고정비*(1+F%)`)용 사업부 맞춤 메타데이터:
     * `q_label`: 물량/가동률 변수 짧은 이름 6~11자 (예: `메모리 출하·가동률`, `스마트폰·TV 출하`, `OLED 패널 출하`, `GPU·네트워크 출하`)
     * `p_label`: 판가/믹스 변수 짧은 이름 6~11자 (예: `DRAM·HBM ASP`, `플래그십 ASP`, `OLED 패널 ASP`, `칩·랙 ASP·믹스`)
     * `c_label`: 변동원가 변수 짧은 이름 6~11자 (예: `웨이퍼·케미컬가`, `AP·메모리 부품가`, `FPCA·글래스 원가`, `파운드리·HBM 원가`)
     * `f_label`: 고정비/CAPEX 변수 짧은 이름 6~11자 (예: `팹 감가·R&D`, `마케팅·판관비`, `라인 감가·고정비`, `R&D·인건비`)
     * `fixed_cost_ratio`: 총비용 중 고정비 비중 추정 정수 (`15`~`80` — 예: 메모리/디스플레이 장치산업 `65~75`, 세트/완제품/전장 `20~35`, 팹리스/SW `45~60`)
     * `hint`: 공시 팩트 숫자 요약 1줄 30~55자 (예: `가동률 100% · ASP +270% · CAPEX 52.8조`)
   - `sub_segments`: 하위 세부 항목별 핵심 동인 불릿 2개씩 (없으면 `[]`)

[반드시 출력할 JSON 스키마]
{{
  "segments": [
    {{
      "name": "사업부명 (위 목록과 정확히 일치)",
      "rev_headline": "구체적 팩트 기반 매출 핵심 동인 1줄",
      "op_headline": "구체적 팩트 기반 영업이익·마진 핵심 동인 1줄",
      "watch_kpi": "핵심 선행 체크포인트 1줄",
      "revenue_drivers": ["매출 요인 1", "매출 요인 2"],
      "margin_drivers": ["마진/원가 요인 1", "마진/원가 요인 2"],
      "capex_supply_risks": ["생산거점·CAPEX·공급망·집중도 팩트 1"],
      "formula_spec": {{
        "q_label": "메모리 출하·가동률",
        "p_label": "DRAM·HBM ASP",
        "c_label": "웨이퍼·케미컬가",
        "f_label": "팹 감가·R&D",
        "fixed_cost_ratio": 70,
        "hint": "공시 기반 핵심 수치 1줄 요약"
      }},
      "sub_segments": [
        {{
          "name": "세부 항목명",
          "bullets": ["구체적 동인 팩트 1", "구체적 동인 팩트 2"]
        }}
      ]
    }}
  ]
}}

[공시 심층 원문 발췌]
{driver_text}
"""
    return call_gemini_json(prompt, model_candidates, tag="STEP2_DRV", temperature=0.15)


def merge_driver_insights(norm_data: dict, drv_json: dict) -> None:
    drv_segs = drv_json.get("segments") or []
    if not drv_segs:
        return

    def norm_key(s: str) -> str:
        return re.sub(r"[\s\(\)\[\]\-_·]+", "", str(s or "")).lower()

    by_exact = {s.get("name", "").strip(): s for s in drv_segs if s.get("name")}
    by_norm = {norm_key(s.get("name", "")): s for s in drv_segs if s.get("name")}

    for idx, seg in enumerate(norm_data.get("segments", []) or []):
        sname = seg.get("name", "").strip()
        matched = by_exact.get(sname) or by_norm.get(norm_key(sname))
        if matched is None and idx < len(drv_segs):
            matched = drv_segs[idx]
        if not matched:
            continue

        raw_fs = matched.get("formula_spec") or {}
        try:
            fix_ratio = int(round(float(raw_fs.get("fixed_cost_ratio", 40))))
        except (TypeError, ValueError):
            fix_ratio = 40
        fix_ratio = max(10, min(85, fix_ratio))

        seg["drivers"] = {
            "rev_headline": str(matched.get("rev_headline") or "").strip(),
            "op_headline": str(matched.get("op_headline") or "").strip(),
            "watch_kpi": str(matched.get("watch_kpi") or "").strip(),
            "revenue_drivers": [str(x).strip() for x in (matched.get("revenue_drivers") or []) if str(x).strip()][:5],
            "margin_drivers": [str(x).strip() for x in (matched.get("margin_drivers") or []) if str(x).strip()][:5],
            "capex_supply_risks": [str(x).strip() for x in (matched.get("capex_supply_risks") or []) if str(x).strip()][:4],
            "formula_spec": {
                "q_label": str(raw_fs.get("q_label") or "출하·가동률(Q)").strip()[:18],
                "p_label": str(raw_fs.get("p_label") or "판가·믹스(P)").strip()[:18],
                "c_label": str(raw_fs.get("c_label") or "원재료·부품가(C)").strip()[:18],
                "f_label": str(raw_fs.get("f_label") or "감가·고정비(F)").strip()[:18],
                "fixed_cost_ratio": fix_ratio,
                "hint": str(raw_fs.get("hint") or matched.get("watch_kpi") or "").strip()[:120],
            },
        }

        drv_subs = matched.get("sub_segments") or []
        sub_by_norm = {norm_key(ds.get("name", "")): ds for ds in drv_subs if ds.get("name")}
        for s_idx, sub in enumerate(seg.get("sub_segments") or []):
            ds = sub_by_norm.get(norm_key(sub.get("name", "")))
            if ds is None and s_idx < len(drv_subs):
                ds = drv_subs[s_idx]
            if ds and ds.get("bullets"):
                clean_b = [str(x).strip() for x in ds["bullets"] if str(x).strip()][:3]
                if clean_b:
                    sub["bullets"] = clean_b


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
            is_other_top = any(
                series_matches(sub_rev, other.get("revenue") or [], tol=0.12)
                for j, other in enumerate(segs)
                if j != i
            )
            if is_other_top:
                print(f"  -> [SUB FIX] Removed cross-segment duplicate '{sub.get('name')}' from '{seg.get('name')}'")
                continue
            cleaned.append(sub)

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

    reconcile_unit_scale(data, anchor)
    dedupe_cross_segment_subs(segs)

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
# 3. 제논 스타일 다크모드 계층형 차트 HTML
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
# 3-2. 컨센서스(네이버) vs 커스텀(드라이버 계산식 Q·P·C·F + 간편 입력) 시뮬레이터
# ---------------------------------------------------------------------------
def split_growth_to_qp(g_pct: float) -> tuple[float, float]:
    if abs(g_pct) < 0.2:
        return 0.0, 0.0
    if g_pct > 30.0:
        q = round(min(40.0, g_pct * 0.25), 1)
    elif g_pct < -15.0:
        q = round(max(-25.0, g_pct * 0.5), 1)
    else:
        q = round(g_pct * 0.55, 1)
    p = round((((1.0 + g_pct / 100.0) / max(0.1, 1.0 + q / 100.0)) - 1.0) * 100.0, 1)
    return q, p


def build_forecast_payload(
    name: str,
    market: str,
    ticker: str,
    currency: str,
    company_props: dict,
    data: dict,
    anchor: list[dict],
    naver_cons: dict | None = None,
) -> dict:
    periods = data["periods"]
    unit = data.get("unit", "억원" if currency == "KRW" else "$M")
    unit_mult_map = {"억원": 1e8, "조원": 1e12, "$M": 1e6, "$B": 1e9}
    unit_mult = unit_mult_map.get(unit, 1e8 if currency == "KRW" else 1e6)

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

    anchor_by_p = {str(r["period"]): r for r in anchor}
    hist_eps = [anchor_by_p.get(y, {}).get("eps") for y in hist_years]
    hist_bps = [anchor_by_p.get(y, {}).get("bps") for y in hist_years]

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
    prop_cons_eps1 = get_num(company_props, "Cons_EPS_FY1")
    prop_cons_eps2 = get_num(company_props, "Cons_EPS_FY2")
    prop_cons_rev_g = get_num(company_props, "Cons_Rev_Growth")
    prop_cons_tp = get_num(company_props, "Cons_TP")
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
            shares = 1e8

    tax_samples = []
    for r in anchor[-3:]:
        op_v, ni_v = r.get("op"), r.get("ni")
        if op_v and op_v > 0 and ni_v is not None and ni_v > 0:
            ratio = 1.0 - (ni_v / op_v)
            if 0.0 <= ratio <= 0.45:
                tax_samples.append(ratio)
    eff_tax_pct = round((statistics.median(tax_samples) if tax_samples else 0.22) * 100.0, 1)

    est_yr_nums = [str(base_yr + 1), str(base_yr + 2), str(base_yr + 3)]
    est_years = [f"{y}E" for y in est_yr_nums]

    naver_cons = naver_cons or {"source": "", "target_price": None, "recomm_mean": None, "years": {}}
    naver_money_div = 10000.0 if unit == "조원" else 1.0

    cons_rev: list[float | None] = [None, None, None]
    cons_op: list[float | None] = [None, None, None]
    cons_opm: list[float | None] = [None, None, None]
    cons_eps: list[float | None] = [None, None, None]
    cons_bps: list[float | None] = [None, None, None]
    cons_per: list[float | None] = [None, None, None]
    cons_pbr: list[float | None] = [None, None, None]

    for idx_y, ystr in enumerate(est_yr_nums):
        yd = naver_cons.get("years", {}).get(ystr) or {}
        if yd.get("rev") is not None:
            cons_rev[idx_y] = round(yd["rev"] / naver_money_div, 2)
        if yd.get("op") is not None:
            cons_op[idx_y] = round(yd["op"] / naver_money_div, 2)
        if yd.get("opm") is not None:
            cons_opm[idx_y] = round(yd["opm"], 1)
        elif cons_rev[idx_y] and cons_rev[idx_y] > 0 and cons_op[idx_y] is not None:
            cons_opm[idx_y] = round((cons_op[idx_y] / cons_rev[idx_y]) * 100.0, 1)
        if yd.get("eps") is not None:
            cons_eps[idx_y] = round(yd["eps"], 2)
        if yd.get("bps") is not None:
            cons_bps[idx_y] = round(yd["bps"], 2)
        if yd.get("per") is not None:
            cons_per[idx_y] = round(yd["per"], 2)
        if yd.get("pbr") is not None:
            cons_pbr[idx_y] = round(yd["pbr"], 2)

    if cons_eps[0] is None and prop_cons_eps1 is not None:
        cons_eps[0] = round(float(prop_cons_eps1), 2)
    if cons_eps[1] is None and prop_cons_eps2 is not None:
        cons_eps[1] = round(float(prop_cons_eps2), 2)
    if cons_rev[0] is None and prop_cons_rev_g is not None and hist_rev[-1]:
        cons_rev[0] = round(float(hist_rev[-1]) * (1.0 + float(prop_cons_rev_g)), 2)

    for i in range(3):
        if cons_per[i] is None and price and cons_eps[i] and cons_eps[i] > 0:
            cons_per[i] = round(price / cons_eps[i], 2)
        if cons_pbr[i] is None and price and cons_bps[i] and cons_bps[i] > 0:
            cons_pbr[i] = round(price / cons_bps[i], 2)

    cons_tp = naver_cons.get("target_price") or prop_cons_tp
    cons_source = naver_cons.get("source") or (
        "DB_Companies_Master 컨센서스 (yfinance 폴백)" if (cons_eps[0] or cons_tp) else "컨센서스 미제공 종목"
    )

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

    default_g1_global = round(max(-20.0, min(60.0, prop_cons_rev_g * 100.0)), 1) if prop_cons_rev_g is not None else 8.0
    base_tot_opm = data["total"]["opm"][base_idx] if data["total"]["opm"][base_idx] is not None else 12.0

    seg_inputs = []
    seg_base_sum = 0.0
    for seg in data.get("segments", []) or []:
        b_rev = seg["revenue"][base_idx]
        if b_rev is None:
            non_null = [v for v in seg["revenue"] if v is not None]
            b_rev = non_null[-1] if non_null else 0.0
        seg_base_sum += max(0.0, b_rev)

        g1 = default_g1_global
        if interim_idx is not None and interim_frac and b_rev > 0:
            int_rev = seg["revenue"][interim_idx]
            if int_rev is not None and int_rev > 0:
                ann_est = int_rev / interim_frac
                g1 = round(max(-30.0, min(250.0, (ann_est / b_rev - 1.0) * 100.0)), 1)
        g2 = round(max(-15.0, min(30.0, g1 * 0.4 if g1 > 25 else g1 * 0.75)), 1)
        g3 = round(max(-10.0, min(18.0, g2 * 0.7)), 1)

        base_seg_opm = seg["opm"][base_idx] if (seg.get("opm") and seg["opm"][base_idx] is not None) else None
        int_seg_opm = (
            seg["opm"][interim_idx]
            if (interim_idx is not None and seg.get("opm") and seg["opm"][interim_idx] is not None)
            else None
        )
        if base_seg_opm is None:
            opm_vals = [v for v in (seg.get("opm") or []) if v is not None]
            base_seg_opm = opm_vals[-1] if opm_vals else base_tot_opm
        if int_seg_opm is not None and not (base_seg_opm > 2.0 and int_seg_opm < -2.0):
            opm_cur = int_seg_opm
        else:
            opm_cur = base_seg_opm

        opm1 = round(float(opm_cur), 1)
        q1, p1 = split_growth_to_qp(g1)
        q2, p2 = split_growth_to_qp(g2)
        q3, p3 = split_growth_to_qp(g3)

        fspec = (seg.get("drivers") or {}).get("formula_spec") or {}
        seg_inputs.append({
            "name": seg["name"],
            "base_rev": round(float(b_rev), 2),
            "base_opm": round(float(base_seg_opm), 1),
            "g": [g1, g2, g3],
            "opm": [opm1, opm1, opm1],
            "q": [q1, q2, q3],
            "p": [p1, p2, p3],
            "c": [0.0, 0.0, 0.0],
            "f": [3.0, 3.0, 3.0],
            "fix_ratio": int(fspec.get("fixed_cost_ratio", 40)),
            "q_label": str(fspec.get("q_label") or "출하·가동률(Q)"),
            "p_label": str(fspec.get("p_label") or "판가·믹스(P)"),
            "c_label": str(fspec.get("c_label") or "원재료·부품가(C)"),
            "f_label": str(fspec.get("f_label") or "감가·고정비(F)"),
            "hint": str(fspec.get("hint") or (seg.get("drivers") or {}).get("watch_kpi") or ""),
        })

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
    elif cons_tp and cons_eps[0] and cons_eps[0] > 0:
        default_mult = round(float(cons_tp) / float(cons_eps[0]), 1)
    else:
        default_mult = round(float(fwd_per_cur or per_cur or 12.0), 1)

    return {
        "storage_key": f"eq_fc_v3_{market}_{ticker}_{base_yr}",
        "company": name,
        "market": market,
        "ticker": ticker,
        "currency": currency,
        "unit": unit,
        "unit_mult": unit_mult,
        "price": price,
        "shares_m": round(shares / 1e6, 2),
        "latest_bps": round(latest_bps, 2) if latest_bps is not None else None,
        "base_yr": str(base_yr),
        "hist_years": hist_years,
        "hist_rev": hist_rev,
        "hist_op": hist_op,
        "hist_opm": hist_opm,
        "hist_eps": hist_eps,
        "hist_bps": hist_bps,
        "est_years": est_years,
        "consensus": {
            "source": cons_source,
            "tp": cons_tp,
            "recomm_mean": naver_cons.get("recomm_mean"),
            "rev": cons_rev,
            "op": cons_op,
            "opm": cons_opm,
            "eps": cons_eps,
            "bps": cons_bps,
            "per": cons_per,
            "pbr": cons_pbr,
        },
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
    gap: 8px; padding-bottom: 6px; border-bottom: 1px solid #2b2b2b;
  }
  .tb-left { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .tb-title { font-size: 14px; font-weight: 700; color: #f8fafc; }
  .tb-sub { font-size: 11px; color: #9ca3af; }
  .tb-actions { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }

  .seg-switch {
    display: inline-flex; background: #141414; border: 1px solid #374151;
    border-radius: 7px; padding: 2px; gap: 2px;
  }
  .mode-btn {
    background: transparent; color: #9ca3af; border: none; border-radius: 5px;
    padding: 4px 12px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    transition: all 0.14s ease;
  }
  .mode-btn:hover { color: #f3f4f6; }
  .mode-btn.active.cons { background: #064e3b; color: #6ee7b7; }
  .mode-btn.active.cust { background: #1e3a5f; color: #93c5fd; }

  .sub-switch {
    display: inline-flex; background: #141414; border: 1px solid #374151;
    border-radius: 6px; padding: 2px; gap: 2px;
  }
  .sub-btn {
    background: transparent; color: #9ca3af; border: none; border-radius: 4px;
    padding: 3px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .sub-btn:hover { color: #f3f4f6; }
  .sub-btn.active { background: #334155; color: #f8fafc; }

  .btn {
    background: #262626; color: #d1d5db; border: 1px solid #374151;
    border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.12s ease;
  }
  .btn:hover { background: #303030; color: #fff; border-color: #6b7280; }
  .btn.accent { background: #1f2937; color: #6ee7b7; border-color: #10b981; }
  .btn.accent:hover { background: #065f46; color: #fff; }
  .btn.copy { background: #1e3a5f; color: #dbeafe; border-color: #3b82f6; }
  .btn.copy:hover { background: #2563eb; color: #fff; }
  .hidden { display: none !important; }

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
  .mint { color: #6ee7b7; font-weight: 600; }
  .sky { color: #93c5fd; font-weight: 600; }
  .amber { color: #fbbf24; font-weight: 600; }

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
  .legend-inline { display: flex; gap: 8px; align-items: center; font-size: 10.5px; color: #9ca3af; }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 3px; }
  .tabs { display: flex; gap: 4px; }
  .tab-btn {
    background: #262626; color: #9ca3af; border: 1px solid #374151;
    border-radius: 5px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer;
  }
  .tab-btn.active { background: #334155; color: #f8fafc; border-color: #60a5fa; }
  .plot { width: 100%; height: 200px; }

  .ctrl-bar {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 8px 12px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .ctrl-group { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .ctrl-item { display: flex; align-items: center; gap: 5px; font-size: 11px; color: #cbd5e1; }
  .ctrl-item label { color: #9ca3af; font-weight: 600; white-space: nowrap; }
  .ctrl-item input, .ctrl-item select {
    background: #141414; color: #f8fafc; border: 1px solid #374151;
    border-radius: 5px; padding: 3px 6px; font-size: 11px; font-weight: 600;
  }
  .ctrl-item input { width: 64px; text-align: right; }

  .formula-bar {
    background: #171923; border: 1px solid #2d3748; border-radius: 8px;
    padding: 7px 11px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; font-size: 11px; color: #cbd5e1;
  }
  .formula-eq { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.8px; color: #93c5fd; }
  .yr-tabs { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .yr-btn {
    background: #222633; color: #9ca3af; border: 1px solid #374151;
    border-radius: 5px; padding: 3px 10px; font-size: 11px; font-weight: 700; cursor: pointer;
  }
  .yr-btn.active { background: #2563eb; color: #fff; border-color: #60a5fa; }

  .tbl-wrap {
    background: #1e1e1e; border: 1px solid #2b2b2b; border-radius: 9px;
    padding: 8px 10px; overflow-x: auto;
  }
  .tbl-note {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 6px; margin-bottom: 6px; font-size: 11px; color: #9ca3af;
  }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th {
    color: #9ca3af; font-weight: 600; text-align: right; padding: 5px 7px;
    border-bottom: 1px solid #2f2f2f; white-space: nowrap; font-size: 10.5px;
  }
  th:first-child, td:first-child { text-align: left; }
  td { padding: 6px 7px; border-bottom: 1px solid #252525; text-align: right; vertical-align: middle; white-space: nowrap; }
  tr.tot-row td {
    border-top: 1.5px solid #3f3f46; border-bottom: none;
    font-weight: 700; color: #f8fafc; padding-top: 7px; background: #222226;
  }
  .seg-name { font-weight: 700; color: #f3f4f6; }
  .seg-hint {
    display: block; font-size: 10px; font-weight: 400; color: #9ca3af;
    white-space: normal; max-width: 240px; line-height: 1.3; margin-top: 2px;
  }
  .drv-cell { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
  .drv-lbl { font-size: 9.5px; color: #9ca3af; max-width: 96px; overflow: hidden; text-overflow: ellipsis; }
  .num-in {
    width: 60px; background: #141414; color: #93c5fd; border: 1px solid #374151;
    border-radius: 4px; padding: 2px 5px; font-size: 11px; text-align: right; font-weight: 600;
  }
  .num-in.cost { color: #fbbf24; }
  .num-in.fix { color: #c4b5fd; width: 48px; }
  .num-in:focus { outline: none; border-color: #60a5fa; color: #fff; }
  .muted { color: #9ca3af; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="tb-left">
      <span class="tb-title" id="hdr-title">향후 이익 추정</span>
      <span class="tb-sub" id="hdr-sub"></span>
    </div>
    <div class="tb-actions">
      <div class="seg-switch">
        <button class="mode-btn cons active" id="mode-cons" onclick="setMode('consensus')">📊 컨센서스</button>
        <button class="mode-btn cust" id="mode-cust" onclick="setMode('custom')">✏️ 커스텀</button>
      </div>
      <button class="btn accent hidden" id="btn-fit-cons" onclick="fitCustomToConsensus()">⚡ 컨센서스 기준 채우기</button>
      <button class="btn hidden" id="btn-reset" onclick="resetCustomDefaults()">초기화</button>
      <button class="btn copy" id="copy-btn" onclick="copyToNotion()">📋 노션 표 복사</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-1-lbl">목표주가</div>
      <div class="kpi-val" id="kpi-1-val">-</div>
      <div class="kpi-sub" id="kpi-1-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-2-lbl">추정 EPS</div>
      <div class="kpi-val" id="kpi-2-val">-</div>
      <div class="kpi-sub" id="kpi-2-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-3-lbl">커스텀 vs 컨센서스 괴리</div>
      <div class="kpi-val" id="kpi-3-val">-</div>
      <div class="kpi-sub" id="kpi-3-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl" id="kpi-4-lbl">FY1 매출 · 영업이익</div>
      <div class="kpi-val" id="kpi-4-val">-</div>
      <div class="kpi-sub" id="kpi-4-sub">-</div>
    </div>
  </div>

  <div class="charts">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title" id="rev-chart-title">전사 매출 추이 & 추정</span>
        <div class="legend-inline">
          <span><span class="dot" style="background:#e07a5f"></span>확정</span>
          <span><span class="dot" style="background:#34d399"></span>컨센서스</span>
          <span id="leg-cust-rev"><span class="dot" style="background:#60a5fa"></span>커스텀</span>
        </div>
      </div>
      <div class="plot" id="plot-rev"></div>
    </div>
    <div class="card">
      <div class="card-hdr">
        <span class="card-title">전사 수익성 & EPS 추정</span>
        <div class="tabs">
          <button class="tab-btn active" id="ptab-0" onclick="setRightTab(0)">OP</button>
          <button class="tab-btn" id="ptab-1" onclick="setRightTab(1)">OPM</button>
          <button class="tab-btn" id="ptab-2" onclick="setRightTab(2)">EPS</button>
        </div>
      </div>
      <div class="plot" id="plot-prof"></div>
    </div>
  </div>

  <div class="tbl-wrap" id="panel-consensus">
    <div class="tbl-note">
      <span id="cons-src-badge">출처: 네이버 증권 컨센서스</span>
      <span>동인 변수 계산식으로 직접 추정하려면 우측 상단 <b class="sky">[✏️ 커스텀]</b> 탭을 선택하세요.</span>
    </div>
    <table>
      <thead><tr id="cons-tbl-head"></tr></thead>
      <tbody id="cons-tbl-body"></tbody>
    </table>
  </div>

  <div class="ctrl-bar hidden" id="panel-custom-ctrl">
    <div class="sub-switch">
      <button class="sub-btn active" id="cm-driver" onclick="setCustomMethod('driver')">🧮 드라이버 계산식 (Q·P·C·F)</button>
      <button class="sub-btn" id="cm-simple" onclick="setCustomMethod('simple')">⚡ 간편 입력 (성장% · OPM%)</button>
    </div>
    <div class="ctrl-group">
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
        <label>내부거래(%)</label>
        <input type="number" id="in-elim" step="0.5" oninput="onGlobalChange()">
      </div>
      <div class="ctrl-item">
        <label>주식수(백만주)</label>
        <input type="number" id="in-shares" step="1" oninput="onGlobalChange()">
      </div>
    </div>
  </div>

  <div class="formula-bar hidden" id="panel-driver-bar">
    <div class="yr-tabs">
      <span class="muted" style="font-weight:600">편집 연도:</span>
      <button class="yr-btn active" id="dyr-0" onclick="setDriverYear(0)">FY1</button>
      <button class="yr-btn" id="dyr-1" onclick="setDriverYear(1)">FY2</button>
      <button class="yr-btn" id="dyr-2" onclick="setDriverYear(2)">FY3</button>
      <button class="btn" id="btn-copy-prev-yr" onclick="copyPrevYearDrivers()" style="padding:2px 8px;font-size:10.5px;">↳ 직전 연도 동인 복사</button>
    </div>
    <div class="formula-eq">
      매출 = 전기×(1+Q%)×(1+P%) &nbsp;|&nbsp; OP = 매출 − 변동비×(1+Q%)(1+C%) − 고정비×(1+F%)
    </div>
  </div>

  <div class="tbl-wrap hidden" id="panel-driver-tbl">
    <table>
      <thead><tr id="drv-tbl-head"></tr></thead>
      <tbody id="drv-tbl-body"></tbody>
    </table>
  </div>

  <div class="tbl-wrap hidden" id="panel-simple-tbl">
    <table>
      <thead><tr id="cust-tbl-head"></tr></thead>
      <tbody id="cust-tbl-body"></tbody>
    </table>
  </div>
</div>

<script>
const CFG = __DATA_JSON__;
const CONS = CFG.consensus;
let rightTab = 0;
let lastCalc = null;

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function cloneDefaultState() {
  return {
    activeMode: 'consensus',
    customMethod: 'driver',
    driverYearIdx: 0,
    valMode: CFG.default_val_mode,
    basisIdx: 0,
    mult: CFG.default_mult,
    taxPct: CFG.default_tax_pct,
    elimPct: CFG.default_elim_pct,
    sharesM: CFG.shares_m,
    segs: CFG.segments.map(s => ({
      name: s.name,
      base_rev: s.base_rev,
      base_opm: s.base_opm,
      g: [...s.g],
      opm: [...s.opm],
      q: [...s.q],
      p: [...s.p],
      c: [...s.c],
      f: [...s.f],
      fix_ratio: s.fix_ratio,
      q_label: s.q_label,
      p_label: s.p_label,
      c_label: s.c_label,
      f_label: s.f_label,
      hint: s.hint
    }))
  };
}

let STATE = cloneDefaultState();
try {
  const saved = localStorage.getItem(CFG.storage_key);
  if (saved) {
    const parsed = JSON.parse(saved);
    if (parsed && Array.isArray(parsed.segs) && parsed.segs.length === CFG.segments.length) {
      STATE = { ...cloneDefaultState(), ...parsed };
      STATE.segs = STATE.segs.map((s, i) => ({ ...cloneDefaultState().segs[i], ...s }));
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

function fmtMult(v) {
  if (v === null || v === undefined || !isFinite(v)) return "-";
  return v.toFixed(1) + "x";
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

function syncPanelsVisibility() {
  const isCons = STATE.activeMode === 'consensus';
  const isDriver = STATE.customMethod === 'driver';
  document.getElementById("mode-cons").classList.toggle("active", isCons);
  document.getElementById("mode-cust").classList.toggle("active", !isCons);
  document.getElementById("panel-consensus").classList.toggle("hidden", !isCons);
  document.getElementById("panel-custom-ctrl").classList.toggle("hidden", isCons);
  document.getElementById("btn-fit-cons").classList.toggle("hidden", isCons);
  document.getElementById("btn-reset").classList.toggle("hidden", isCons);
  document.getElementById("leg-cust-rev").classList.toggle("hidden", isCons);

  document.getElementById("cm-driver").classList.toggle("active", isDriver);
  document.getElementById("cm-simple").classList.toggle("active", !isDriver);
  document.getElementById("panel-driver-bar").classList.toggle("hidden", isCons || !isDriver);
  document.getElementById("panel-driver-tbl").classList.toggle("hidden", isCons || !isDriver);
  document.getElementById("panel-simple-tbl").classList.toggle("hidden", isCons || isDriver);

  [0, 1, 2].forEach(i => document.getElementById("dyr-" + i).classList.toggle("active", i === STATE.driverYearIdx));
  document.getElementById("btn-copy-prev-yr").classList.toggle("hidden", STATE.driverYearIdx === 0);
}

function setMode(mode) {
  STATE.activeMode = mode;
  saveState();
  syncPanelsVisibility();
  updateUI();
}

function setCustomMethod(method) {
  STATE.customMethod = method;
  saveState();
  syncPanelsVisibility();
  if (method === 'driver') {
    renderDriverTable();
  } else {
    renderSimpleTableRows();
  }
  updateUI();
}

function setDriverYear(yIdx) {
  STATE.driverYearIdx = yIdx;
  saveState();
  syncPanelsVisibility();
  renderDriverTable();
  updateUI();
}

function copyPrevYearDrivers() {
  const y = STATE.driverYearIdx;
  if (y <= 0) return;
  STATE.segs.forEach(s => {
    s.q[y] = s.q[y - 1];
    s.p[y] = s.p[y - 1];
    s.c[y] = s.c[y - 1];
    s.f[y] = s.f[y - 1];
  });
  saveState();
  renderDriverTable();
  updateUI();
}

function renderStaticHeadersAndTables() {
  const [y1, y2, y3] = CFG.est_years;
  document.getElementById("hdr-title").textContent = `${CFG.company} (${CFG.ticker}) 향후 이익 추정`;
  document.getElementById("hdr-sub").textContent = `단위: ${CFG.unit} | 현재가: ${fmtPrice(CFG.price)} | 기준연도: ${CFG.base_yr}A`;
  document.getElementById("rev-chart-title").textContent = `전사 매출 추이 & 추정 (${CFG.unit})`;
  document.getElementById("opt-fy1").textContent = `FY1 (${y1})`;
  document.getElementById("opt-fy2").textContent = `FY2 (${y2})`;
  document.getElementById("dyr-0").textContent = y1;
  document.getElementById("dyr-1").textContent = y2;
  document.getElementById("dyr-2").textContent = y3;
  document.getElementById("cons-src-badge").innerHTML = `출처: <b class="mint">${esc(CONS.source)}</b>` + (CONS.recomm_mean ? ` · 투자의견 ${CONS.recomm_mean.toFixed(2)}/5.0` : "");

  const baseRev = CFG.hist_rev[CFG.hist_rev.length - 1];
  const baseOp = CFG.hist_op[CFG.hist_op.length - 1];
  const baseOpm = CFG.hist_opm[CFG.hist_opm.length - 1];
  const baseEps = CFG.hist_eps[CFG.hist_eps.length - 1];
  const baseBps = CFG.hist_bps[CFG.hist_bps.length - 1] ?? CFG.latest_bps;

  const consYoY = [0, 1, 2].map(i => {
    const prev = i === 0 ? baseRev : CONS.rev[i - 1];
    const cur = CONS.rev[i];
    return (prev && prev > 0 && cur !== null) ? ((cur - prev) / prev) * 100.0 : null;
  });

  document.getElementById("cons-tbl-head").innerHTML = `
    <th>구분 (컨센서스 전사 기준)</th>
    <th>${CFG.base_yr}A (확정)</th>
    <th class="mint">${y1} (컨센)</th>
    <th class="mint">${y2} (컨센)</th>
    <th class="mint">${y3} (컨센)</th>
  `;
  const consRows = [
    ["매출액 (" + CFG.unit + ")", fmtMoney(baseRev), ...CONS.rev.map(fmtMoney)],
    ["매출 성장률 (YoY)", "-", ...consYoY.map(v => fmtPct(v, true))],
    ["영업이익 (" + CFG.unit + ")", fmtMoney(baseOp), ...CONS.op.map(fmtMoney)],
    ["영업이익률 (OPM)", fmtPct(baseOpm), ...CONS.opm.map(v => fmtPct(v))],
    ["EPS", fmtPrice(baseEps), ...CONS.eps.map(fmtPrice)],
    ["BPS", fmtPrice(baseBps), ...CONS.bps.map(fmtPrice)],
    ["PER (현재가 기준)", (CFG.price && baseEps > 0) ? fmtMult(CFG.price / baseEps) : "-", ...CONS.per.map(fmtMult)],
  ];
  document.getElementById("cons-tbl-body").innerHTML = consRows.map((r, ri) => `
    <tr class="${ri === 0 || ri === 2 || ri === 4 ? 'seg-name' : ''}">
      <td>${r[0]}</td>
      <td class="muted">${r[1]}</td>
      <td class="mint">${r[2]}</td>
      <td class="mint">${r[3]}</td>
      <td class="mint">${r[4]}</td>
    </tr>
  `).join("");

  document.getElementById("cust-tbl-head").innerHTML = `
    <th>사업부문</th>
    <th>${CFG.base_yr}A 매출</th>
    <th>${y1} 성장%</th><th>${y1} OPM%</th>
    <th>${y2} 성장%</th><th>${y2} OPM%</th>
    <th>${y3} 성장%</th><th>${y3} OPM%</th>
    <th>${y1} 매출</th><th>${y1} OP</th>
    <th>${y2} 매출</th><th>${y2} OP</th>
  `;
  renderDriverTable();
  renderSimpleTableRows();
}

function renderDriverTable() {
  const y = STATE.driverYearIdx;
  const yrLbl = CFG.est_years[y];
  const prevLbl = y === 0 ? `${CFG.base_yr}A` : CFG.est_years[y - 1];

  document.getElementById("drv-tbl-head").innerHTML = `
    <th>사업부문 (공시 팩트 힌트)</th>
    <th>${prevLbl} 매출</th>
    <th class="sky">물량·가동률 Q%</th>
    <th class="sky">판가·믹스 P%</th>
    <th class="amber">원재료·부품가 C%</th>
    <th class="amber">고정비·CAPEX F%</th>
    <th>고정비%</th>
    <th>${yrLbl} 매출 (YoY)</th>
    <th>${yrLbl} OP (OPM)</th>
  `;

  const rowsHtml = STATE.segs.map((s, si) => `
    <tr>
      <td>
        <span class="seg-name">${esc(s.name)}</span>
        ${s.hint ? `<span class="seg-hint">${esc(s.hint)}</span>` : ""}
      </td>
      <td class="muted" id="d-prev-${si}">-</td>
      <td>
        <div class="drv-cell">
          <span class="drv-lbl" title="${esc(s.q_label)}">${esc(s.q_label)}</span>
          <input class="num-in" type="number" step="1" data-si="${si}" data-k="q" value="${s.q[y]}" oninput="onDriverInput(this)">
        </div>
      </td>
      <td>
        <div class="drv-cell">
          <span class="drv-lbl" title="${esc(s.p_label)}">${esc(s.p_label)}</span>
          <input class="num-in" type="number" step="1" data-si="${si}" data-k="p" value="${s.p[y]}" oninput="onDriverInput(this)">
        </div>
      </td>
      <td>
        <div class="drv-cell">
          <span class="drv-lbl" title="${esc(s.c_label)}">${esc(s.c_label)}</span>
          <input class="num-in cost" type="number" step="1" data-si="${si}" data-k="c" value="${s.c[y]}" oninput="onDriverInput(this)">
        </div>
      </td>
      <td>
        <div class="drv-cell">
          <span class="drv-lbl" title="${esc(s.f_label)}">${esc(s.f_label)}</span>
          <input class="num-in cost" type="number" step="1" data-si="${si}" data-k="f" value="${s.f[y]}" oninput="onDriverInput(this)">
        </div>
      </td>
      <td>
        <input class="num-in fix" type="number" step="5" min="5" max="90" data-si="${si}" data-k="fix_ratio" value="${s.fix_ratio}" oninput="onDriverInput(this)">
      </td>
      <td id="d-rev-${si}">-</td>
      <td id="d-op-${si}">-</td>
    </tr>
  `).join("") + `
    <tr class="tot-row">
      <td>전사 합계 (내부거래 조정 반영 · ${yrLbl})</td>
      <td id="d-tot-prev">-</td>
      <td colspan="5" id="d-tot-meta" class="muted" style="text-align:center;">-</td>
      <td id="d-tot-rev">-</td>
      <td id="d-tot-op">-</td>
    </tr>
  `;
  document.getElementById("drv-tbl-body").innerHTML = rowsHtml;
}

function renderSimpleTableRows() {
  const rowsHtml = STATE.segs.map((s, si) => `
    <tr>
      <td class="seg-name">${esc(s.name)}</td>
      <td class="muted">${fmtMoney(s.base_rev)}</td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="0" value="${s.g[0]}" oninput="onSimpleInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="0" value="${s.opm[0]}" oninput="onSimpleInput(this)"></td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="1" value="${s.g[1]}" oninput="onSimpleInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="1" value="${s.opm[1]}" oninput="onSimpleInput(this)"></td>
      <td><input class="num-in" type="number" step="1" data-si="${si}" data-k="g" data-yi="2" value="${s.g[2]}" oninput="onSimpleInput(this)"></td>
      <td><input class="num-in" type="number" step="0.5" data-si="${si}" data-k="opm" data-yi="2" value="${s.opm[2]}" oninput="onSimpleInput(this)"></td>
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
  document.getElementById("cust-tbl-body").innerHTML = rowsHtml;
}

function onDriverInput(el) {
  const si = Number(el.dataset.si);
  const k = el.dataset.k;
  const v = parseFloat(el.value);
  if (k === "fix_ratio") {
    STATE.segs[si].fix_ratio = isFinite(v) ? Math.max(5, Math.min(90, v)) : 40;
  } else {
    STATE.segs[si][k][STATE.driverYearIdx] = isFinite(v) ? v : 0;
  }
  saveState();
  updateUI();
}

function onSimpleInput(el) {
  const si = Number(el.dataset.si);
  const k = el.dataset.k;
  const yi = Number(el.dataset.yi);
  const v = parseFloat(el.value);
  STATE.segs[si][k][yi] = isFinite(v) ? v : 0;
  saveState();
  updateUI();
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
  saveState();
  updateUI();
}

function computeCustomModel() {
  const elimMult = 1.0 + (STATE.elimPct / 100.0);
  const taxKeep = 1.0 - (STATE.taxPct / 100.0);
  const shares = Math.max(STATE.sharesM * 1e6, 1.0);
  const isDriver = STATE.customMethod === 'driver';

  const segProj = STATE.segs.map(s => {
    const revs = [], ops = [], opms = [], prevRevs = [];
    if (isDriver) {
      let prevRev = s.base_rev;
      const baseCost = prevRev * (1.0 - (s.base_opm / 100.0));
      const fixR = Math.max(0.05, Math.min(0.90, (s.fix_ratio || 40) / 100.0));
      let prevVC = baseCost * (1.0 - fixR);
      let prevFC = baseCost * fixR;
      for (let y = 0; y < 3; y++) {
        prevRevs.push(prevRev);
        const qMult = 1.0 + (s.q[y] / 100.0);
        const pMult = 1.0 + (s.p[y] / 100.0);
        const cMult = 1.0 + (s.c[y] / 100.0);
        const fMult = 1.0 + (s.f[y] / 100.0);
        const rev = Math.max(0, prevRev * qMult * pMult);
        const vc = Math.max(0, prevVC * qMult * cMult);
        const fc = Math.max(0, prevFC * fMult);
        const op = rev - (vc + fc);
        const opm = rev > 0 ? (op / rev) * 100.0 : 0.0;
        revs.push(rev);
        ops.push(op);
        opms.push(opm);
        prevRev = rev;
        prevVC = vc;
        prevFC = fc;
      }
    } else {
      let prev = s.base_rev;
      for (let y = 0; y < 3; y++) {
        prevRevs.push(prev);
        const r = Math.max(0, prev * (1.0 + s.g[y] / 100.0));
        const o = r * (s.opm[y] / 100.0);
        revs.push(r);
        ops.push(o);
        opms.push(s.opm[y]);
        prev = r;
      }
    }
    return { name: s.name, base_rev: s.base_rev, prevRevs, revs, ops, opms };
  });

  const estRev = [0, 1, 2].map(y => segProj.reduce((a, b) => a + b.revs[y], 0) * elimMult);
  const estOp = [0, 1, 2].map(y => segProj.reduce((a, b) => a + b.ops[y], 0));
  const estOpm = [0, 1, 2].map(y => estRev[y] > 0 ? (estOp[y] / estRev[y]) * 100.0 : 0);
  const estNi = estOp.map(o => o > 0 ? o * taxKeep : o);
  const estEps = estNi.map(ni => (ni * CFG.unit_mult) / shares);

  let curBps = CFG.latest_bps || 0;
  const estBps = [];
  for (let y = 0; y < 3; y++) {
    curBps = curBps + estEps[y] * 0.75;
    estBps.push(curBps);
  }

  const bIdx = STATE.basisIdx;
  const basisVal = STATE.valMode === "Fwd PBR" ? estBps[bIdx] : estEps[bIdx];
  const tp = (basisVal > 0 && STATE.mult > 0) ? basisVal * STATE.mult : null;
  const upside = (tp !== null && CFG.price && CFG.price > 0) ? ((tp - CFG.price) / CFG.price) * 100.0 : null;
  const impliedFper = (CFG.price && estEps[0] > 0) ? CFG.price / estEps[0] : null;

  const consEpsRef = CONS.eps[bIdx];
  const epsGap = (consEpsRef && Math.abs(consEpsRef) > 0) ? ((estEps[bIdx] - consEpsRef) / Math.abs(consEpsRef)) * 100.0 : null;
  const tpGap = (tp !== null && CONS.tp && CONS.tp > 0) ? ((tp - CONS.tp) / CONS.tp) * 100.0 : null;

  return { segProj, estRev, estOp, estOpm, estNi, estEps, estBps, tp, upside, impliedFper, epsGap, tpGap };
}

function fitCustomToConsensus() {
  const elimMult = 1.0 + (STATE.elimPct / 100.0);
  const taxKeep = Math.max(0.1, 1.0 - (STATE.taxPct / 100.0));
  const shares = Math.max(STATE.sharesM * 1e6, 1.0);

  if (STATE.customMethod === 'driver') {
    let prevRevs = STATE.segs.map(s => Math.max(s.base_rev, 0.01));
    let prevVCs = STATE.segs.map(s => {
      const bc = Math.max(s.base_rev, 0.01) * (1.0 - s.base_opm / 100.0);
      return bc * (1.0 - (s.fix_ratio || 40) / 100.0);
    });
    let prevFCs = STATE.segs.map(s => {
      const bc = Math.max(s.base_rev, 0.01) * (1.0 - s.base_opm / 100.0);
      return bc * ((s.fix_ratio || 40) / 100.0);
    });

    for (let y = 0; y < 3; y++) {
      let curRevs = STATE.segs.map((s, si) => prevRevs[si] * (1.0 + s.q[y] / 100.0) * (1.0 + s.p[y] / 100.0));
      const curTotRev = curRevs.reduce((a, b) => a + b, 0) * elimMult;
      if (CONS.rev[y] && CONS.rev[y] > 0 && curTotRev > 0) {
        const rRatio = CONS.rev[y] / curTotRev;
        curRevs = STATE.segs.map((s, si) => {
          const newPMult = (1.0 + s.p[y] / 100.0) * rRatio;
          s.p[y] = Number(((newPMult - 1.0) * 100.0).toFixed(1));
          return prevRevs[si] * (1.0 + s.q[y] / 100.0) * newPMult;
        });
      }

      let curVCs = STATE.segs.map((s, si) => prevVCs[si] * (1.0 + s.q[y] / 100.0) * (1.0 + s.c[y] / 100.0));
      let curFCs = STATE.segs.map((s, si) => prevFCs[si] * (1.0 + s.f[y] / 100.0));
      const segRevSum = curRevs.reduce((a, b) => a + b, 0);
      const curCostSum = curVCs.reduce((a, b) => a + b, 0) + curFCs.reduce((a, b) => a + b, 0);

      let targetOp = CONS.op[y];
      if (targetOp === null && CONS.eps[y] !== null) {
        targetOp = ((CONS.eps[y] * shares) / CFG.unit_mult) / taxKeep;
      }
      if (targetOp !== null && curCostSum > 0) {
        const targetCostSum = segRevSum - targetOp;
        if (targetCostSum > 0) {
          const cRatio = Math.max(0.25, Math.min(2.8, targetCostSum / curCostSum));
          curVCs = STATE.segs.map((s, si) => {
            const nc = (1.0 + s.c[y] / 100.0) * cRatio;
            s.c[y] = Number(Math.max(-65.0, Math.min(180.0, (nc - 1.0) * 100.0)).toFixed(1));
            return prevVCs[si] * (1.0 + s.q[y] / 100.0) * (1.0 + s.c[y] / 100.0);
          });
          curFCs = STATE.segs.map((s, si) => {
            const nf = (1.0 + s.f[y] / 100.0) * cRatio;
            s.f[y] = Number(Math.max(-65.0, Math.min(180.0, (nf - 1.0) * 100.0)).toFixed(1));
            return prevFCs[si] * (1.0 + s.f[y] / 100.0);
          });
        }
      }
      prevRevs = curRevs;
      prevVCs = curVCs;
      prevFCs = curFCs;
    }
  } else {
    let prevSegRevs = STATE.segs.map(s => Math.max(s.base_rev, 0.01));
    for (let y = 0; y < 3; y++) {
      let rawRevs = STATE.segs.map((s, si) => prevSegRevs[si] * (1.0 + s.g[y] / 100.0));
      const curTotRev = rawRevs.reduce((a, b) => a + b, 0) * elimMult;
      if (CONS.rev[y] && CONS.rev[y] > 0 && curTotRev > 0) {
        const ratio = CONS.rev[y] / curTotRev;
        rawRevs = rawRevs.map((r, si) => {
          const adj = r * ratio;
          STATE.segs[si].g[y] = Number((((adj / prevSegRevs[si]) - 1.0) * 100.0).toFixed(1));
          return adj;
        });
      }
      let targetOp = CONS.op[y];
      if (targetOp === null && CONS.eps[y] !== null) {
        targetOp = ((CONS.eps[y] * shares) / CFG.unit_mult) / taxKeep;
      }
      const segSumRev = rawRevs.reduce((a, b) => a + b, 0);
      if (targetOp !== null && segSumRev > 0) {
        const curOp = rawRevs.reduce((a, r, si) => a + r * (STATE.segs[si].opm[y] / 100.0), 0);
        const deltaOpm = ((targetOp - curOp) / segSumRev) * 100.0;
        STATE.segs.forEach(s => {
          s.opm[y] = Number(Math.max(-50.0, Math.min(85.0, s.opm[y] + deltaOpm)).toFixed(1));
        });
      }
      prevSegRevs = rawRevs;
    }
  }

  const c = computeCustomModel();
  const bVal = STATE.valMode === "Fwd PBR" ? c.estBps[STATE.basisIdx] : c.estEps[STATE.basisIdx];
  if (CONS.tp && CONS.tp > 0 && bVal > 0) {
    STATE.mult = Number((CONS.tp / bVal).toFixed(STATE.valMode === "Fwd PBR" ? 2 : 1));
  }
  saveState();
  syncControlsFromState();
  renderDriverTable();
  renderSimpleTableRows();
  updateUI();
}

function resetCustomDefaults() {
  const modeKeep = STATE.activeMode;
  const methKeep = STATE.customMethod;
  STATE = cloneDefaultState();
  STATE.activeMode = modeKeep;
  STATE.customMethod = methKeep;
  try { localStorage.removeItem(CFG.storage_key); } catch (e) {}
  syncControlsFromState();
  renderDriverTable();
  renderSimpleTableRows();
  updateUI();
}

function setRightTab(idx) {
  rightTab = idx;
  [0, 1, 2].forEach(i => document.getElementById("ptab-" + i).classList.toggle("active", i === idx));
  renderCharts();
}

function updateUI() {
  lastCalc = computeCustomModel();
  const c = lastCalc;
  const [y1, y2] = CFG.est_years;
  const histLastRev = CFG.hist_rev[CFG.hist_rev.length - 1];

  const dy = STATE.driverYearIdx;
  c.segProj.forEach((sp, si) => {
    const pEl = document.getElementById(`d-prev-${si}`);
    if (pEl) {
      const prevR = sp.prevRevs[dy];
      const curR = sp.revs[dy];
      const gPct = prevR > 0 ? ((curR - prevR) / prevR) * 100.0 : 0;
      pEl.textContent = fmtMoney(prevR);
      document.getElementById(`d-rev-${si}`).innerHTML = `<b>${fmtMoney(curR)}</b> <span class="${gPct >= 0 ? 'pos' : 'neg'}">(${fmtPct(gPct, true)})</span>`;
      document.getElementById(`d-op-${si}`).innerHTML = `<b>${fmtMoney(sp.ops[dy])}</b> <span class="muted">(${sp.opms[dy].toFixed(1)}%)</span>`;
    }
  });
  const dTotPrev = dy === 0 ? histLastRev : c.estRev[dy - 1];
  const dTotG = dTotPrev > 0 ? ((c.estRev[dy] - dTotPrev) / dTotPrev) * 100.0 : 0;
  const dtPrevEl = document.getElementById("d-tot-prev");
  if (dtPrevEl) {
    dtPrevEl.textContent = fmtMoney(dTotPrev);
    document.getElementById("d-tot-meta").textContent = `추정 EPS ${fmtPrice(c.estEps[dy])} · 전사 성장률 ${fmtPct(dTotG, true)} · 전사 OPM ${c.estOpm[dy].toFixed(1)}%`;
    document.getElementById("d-tot-rev").innerHTML = `${fmtMoney(c.estRev[dy])} <span class="${dTotG >= 0 ? 'pos' : 'neg'}">(${fmtPct(dTotG, true)})</span>`;
    document.getElementById("d-tot-op").innerHTML = `${fmtMoney(c.estOp[dy])} (${c.estOpm[dy].toFixed(1)}%)`;
  }

  c.segProj.forEach((sp, si) => {
    const r0El = document.getElementById(`c-r0-${si}`);
    if (r0El) {
      r0El.textContent = fmtMoney(sp.revs[0]);
      document.getElementById(`c-o0-${si}`).textContent = fmtMoney(sp.ops[0]);
      document.getElementById(`c-r1-${si}`).textContent = fmtMoney(sp.revs[1]);
      document.getElementById(`c-o1-${si}`).textContent = fmtMoney(sp.ops[1]);
    }
  });
  const tbEl = document.getElementById("tot-base");
  if (tbEl) {
    tbEl.textContent = fmtMoney(histLastRev);
    [0, 1, 2].forEach(y => {
      const prevR = y === 0 ? histLastRev : c.estRev[y - 1];
      const gTot = prevR > 0 ? ((c.estRev[y] - prevR) / prevR) * 100.0 : null;
      document.getElementById(`tot-m${y}`).textContent = `${fmtPct(gTot, true)} / OPM ${c.estOpm[y].toFixed(1)}%`;
    });
    document.getElementById("tot-r0").textContent = fmtMoney(c.estRev[0]);
    document.getElementById("tot-o0").textContent = fmtMoney(c.estOp[0]);
    document.getElementById("tot-r1").textContent = fmtMoney(c.estRev[1]);
    document.getElementById("tot-o1").textContent = fmtMoney(c.estOp[1]);
  }

  if (STATE.activeMode === 'consensus') {
    const consUp = (CONS.tp && CFG.price > 0) ? ((CONS.tp - CFG.price) / CFG.price) * 100.0 : null;
    const consTpPer = (CONS.tp && CONS.eps[0] > 0) ? CONS.tp / CONS.eps[0] : null;
    document.getElementById("kpi-1-lbl").textContent = "시장 컨센서스 목표주가";
    document.getElementById("kpi-1-val").textContent = fmtPrice(CONS.tp);
    document.getElementById("kpi-1-sub").innerHTML = consUp !== null
      ? `현재가 대비 <span class="${consUp >= 0 ? 'pos' : 'neg'}">${fmtPct(consUp, true)}</span>` + (consTpPer ? ` (목표 PER ${consTpPer.toFixed(1)}x)` : "")
      : esc(CONS.source);

    document.getElementById("kpi-2-lbl").textContent = `컨센서스 EPS (${y1} / ${y2})`;
    document.getElementById("kpi-2-val").textContent = `${fmtPrice(CONS.eps[0])} / ${fmtPrice(CONS.eps[1])}`;
    document.getElementById("kpi-2-sub").textContent = CONS.per[0] ? `현재가 기준 Fwd PER ${CONS.per[0].toFixed(1)}x` : "-";

    document.getElementById("kpi-3-lbl").textContent = "내 커스텀 vs 컨센서스 괴리";
    if (c.epsGap !== null) {
      document.getElementById("kpi-3-val").innerHTML = `<span class="${c.epsGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.epsGap, true)}</span> <span class="muted" style="font-size:11px">(EPS)</span>`;
    } else if (c.tpGap !== null) {
      document.getElementById("kpi-3-val").innerHTML = `<span class="${c.tpGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.tpGap, true)}</span> <span class="muted" style="font-size:11px">(TP)</span>`;
    } else {
      document.getElementById("kpi-3-val").textContent = "-";
    }
    document.getElementById("kpi-3-sub").textContent = `커스텀 목표주가 ${fmtPrice(c.tp)} · EPS ${fmtPrice(c.estEps[0])}`;

    document.getElementById("kpi-4-lbl").textContent = `컨센서스 ${y1} 매출 · 영업이익`;
    document.getElementById("kpi-4-val").textContent = `${fmtMoney(CONS.rev[0])} / ${fmtMoney(CONS.op[0])} ${CFG.unit}`;
    document.getElementById("kpi-4-sub").textContent = `${y1} OPM ${fmtPct(CONS.opm[0])} → ${y2} OPM ${fmtPct(CONS.opm[1])}`;
  } else {
    const methTag = STATE.customMethod === 'driver' ? '드라이버 계산식' : '간편 입력';
    document.getElementById("kpi-1-lbl").textContent = `커스텀 목표주가 (${methTag})`;
    document.getElementById("kpi-1-val").textContent = fmtPrice(c.tp);
    document.getElementById("kpi-1-sub").innerHTML = c.upside !== null
      ? `현재가 대비 <span class="${c.upside >= 0 ? 'pos' : 'neg'}">${fmtPct(c.upside, true)}</span> (${STATE.valMode} ${STATE.mult}x)`
      : `${STATE.valMode} ${STATE.mult}x`;

    document.getElementById("kpi-2-lbl").textContent = `커스텀 EPS (${y1} / ${y2})`;
    document.getElementById("kpi-2-val").textContent = `${fmtPrice(c.estEps[0])} / ${fmtPrice(c.estEps[1])}`;
    document.getElementById("kpi-2-sub").textContent = c.impliedFper ? `내 기준 Fwd PER ${c.impliedFper.toFixed(1)}x` : "-";

    document.getElementById("kpi-3-lbl").textContent = "컨센서스 대비 괴리 (Cons Gap)";
    if (c.epsGap !== null) {
      document.getElementById("kpi-3-val").innerHTML = `<span class="${c.epsGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.epsGap, true)}</span> <span class="muted" style="font-size:11px">(EPS)</span>`;
    } else if (c.tpGap !== null) {
      document.getElementById("kpi-3-val").innerHTML = `<span class="${c.tpGap >= 0 ? 'pos' : 'neg'}">${fmtPct(c.tpGap, true)}</span> <span class="muted" style="font-size:11px">(TP)</span>`;
    } else {
      document.getElementById("kpi-3-val").textContent = "컨센서스 없음";
    }
    const refs = [];
    if (CONS.eps[0]) refs.push(`컨센 EPS ${fmtPrice(CONS.eps[0])}`);
    if (CONS.tp) refs.push(`컨센 TP ${fmtPrice(CONS.tp)}`);
    document.getElementById("kpi-3-sub").textContent = refs.join(" · ") || CONS.source;

    document.getElementById("kpi-4-lbl").textContent = `커스텀 ${y1} 매출 · 영업이익`;
    document.getElementById("kpi-4-val").textContent = `${fmtMoney(c.estRev[0])} / ${fmtMoney(c.estOp[0])} ${CFG.unit}`;
    document.getElementById("kpi-4-sub").textContent = `${y1} OPM ${c.estOpm[0].toFixed(1)}% → ${y2} OPM ${c.estOpm[1].toFixed(1)}%`;
  }

  renderCharts();
}

function renderCharts() {
  const c = lastCalc;
  if (!c) return;
  const isCons = STATE.activeMode === 'consensus';
  const allLabels = [...CFG.hist_years, ...CFG.est_years];
  const nHist = CFG.hist_years.length;
  const xHist = CFG.hist_years.map((_, i) => i);
  const xEst = [nHist - 1, ...CFG.est_years.map((_, i) => nHist + i)];
  const xAll = allLabels.map((_, i) => i);

  const yRevHist = CFG.hist_rev;
  const yRevCons = [yRevHist[nHist - 1], ...CONS.rev];
  const yRevCust = [yRevHist[nHist - 1], ...c.estRev];
  const revVals = [
    ...yRevHist,
    ...CONS.rev.filter(v => v !== null),
    ...(isCons ? [] : c.estRev)
  ].filter(v => v !== null && isFinite(v));
  const revMax = Math.max(...revVals, 1) * 1.25;

  const revTraces = [
    {
      x: xHist, y: yRevHist, type: 'scatter', mode: 'lines+markers+text',
      text: yRevHist.map(fmtMoney), textposition: 'top center', textfont: { size: 10, color: '#d1d5db' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(224,122,95,0.12)',
      line: { color: '#e07a5f', width: 2.2 }, marker: { size: 5, color: '#e07a5f' },
      name: '확정 매출', hovertemplate: '%{text} ' + CFG.unit + '<extra>확정</extra>'
    }
  ];

  if (CONS.rev.some(v => v !== null)) {
    revTraces.push({
      x: xEst, y: yRevCons, type: 'scatter',
      mode: isCons ? 'lines+markers+text' : 'lines+markers',
      text: ['', ...CONS.rev.map(fmtMoney)],
      textposition: 'top center', textfont: { size: 10.5, color: '#6ee7b7' },
      cliponaxis: false, connectgaps: false,
      fill: isCons ? 'tozeroy' : 'none', fillcolor: 'rgba(52,211,153,0.10)',
      line: { color: '#34d399', width: isCons ? 2.3 : 1.8, dash: isCons ? 'dash' : 'dot' },
      marker: { size: isCons ? 6 : 5, symbol: 'diamond', color: '#34d399' },
      name: '컨센서스', hovertemplate: '%{y:,.1f} ' + CFG.unit + '<extra>컨센서스</extra>'
    });
  }

  if (!isCons) {
    revTraces.push({
      x: xEst, y: yRevCust, type: 'scatter', mode: 'lines+markers+text',
      text: ['', ...c.estRev.map(fmtMoney)], textposition: 'top center', textfont: { size: 10.5, color: '#93c5fd' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(96,165,250,0.10)',
      line: { color: '#60a5fa', width: 2.3, dash: 'dash' }, marker: { size: 6, color: '#60a5fa' },
      name: '커스텀', hovertemplate: '%{y:,.1f} ' + CFG.unit + '<extra>커스텀</extra>'
    });
  }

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

  let yH, yCons, yCust, unitSfx = '', fmtFn = fmtMoney, colH = '#f2cc8f';
  if (rightTab === 0) {
    yH = CFG.hist_op; yCons = [yH[nHist - 1], ...CONS.op]; yCust = [yH[nHist - 1], ...c.estOp];
    unitSfx = CFG.unit === '조원' ? '조' : '';
  } else if (rightTab === 1) {
    yH = CFG.hist_opm; yCons = [yH[nHist - 1], ...CONS.opm]; yCust = [yH[nHist - 1], ...c.estOpm];
    unitSfx = '%'; fmtFn = v => v !== null && isFinite(v) ? v.toFixed(1) + '%' : '';
    colH = '#81b29a';
  } else {
    yH = CFG.hist_eps; yCons = [yH[nHist - 1], ...CONS.eps]; yCust = [yH[nHist - 1], ...c.estEps];
    fmtFn = v => v !== null && isFinite(v)
      ? (CFG.currency === 'KRW' ? Math.round(v).toLocaleString('en-US') : v.toFixed(2))
      : '';
    colH = '#c084fc';
  }

  const allProf = [
    ...yH,
    ...yCons.slice(1),
    ...(isCons ? [] : yCust.slice(1))
  ].filter(v => v !== null && isFinite(v));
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
    }
  ];

  if (yCons.slice(1).some(v => v !== null)) {
    profTraces.push({
      x: xEst, y: yCons, type: 'scatter',
      mode: isCons ? 'lines+markers+text' : 'lines+markers',
      text: ['', ...yCons.slice(1).map(fmtFn)],
      textposition: 'top center', textfont: { size: 10.5, color: '#6ee7b7' },
      cliponaxis: false, connectgaps: false,
      fill: isCons ? 'tozeroy' : 'none', fillcolor: 'rgba(52,211,153,0.10)',
      line: { color: '#34d399', width: isCons ? 2.3 : 1.8, dash: isCons ? 'dash' : 'dot' },
      marker: { size: isCons ? 6 : 5, symbol: 'diamond', color: '#34d399' },
      name: '컨센서스', hovertemplate: '%{y:,.1f}<extra>컨센서스</extra>'
    });
  }

  if (!isCons) {
    profTraces.push({
      x: xEst, y: yCust, type: 'scatter', mode: 'lines+markers+text',
      text: ['', ...yCust.slice(1).map(fmtFn)], textposition: 'top center', textfont: { size: 10.5, color: '#93c5fd' },
      cliponaxis: false, fill: 'tozeroy', fillcolor: 'rgba(96,165,250,0.09)',
      line: { color: '#60a5fa', width: 2.3, dash: 'dash' }, marker: { size: 6, color: '#60a5fa' },
      name: '커스텀', hovertemplate: '%{y:,.1f}<extra>커스텀</extra>'
    });
  }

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
    `### 📌 ${CFG.company} (${CFG.ticker}) 컨센서스 vs 커스텀 이익 추정`,
    `- **컨센서스 (${CONS.source}):** 목표주가 **${fmtPrice(CONS.tp)}** | ${y1} EPS **${fmtPrice(CONS.eps[0])}** | ${y2} EPS **${fmtPrice(CONS.eps[1])}**`,
    `- **커스텀 (상단 DB 속성 입력값):** \`Val_Method\` = **${STATE.valMode}** | \`My_EPS_FY1\` = **${epsOut}** | \`My_BPS_FY1\` = **${bpsOut}** | \`Target_Multiple\` = **${STATE.mult}** → 목표주가 **${fmtPrice(c.tp)}** (현재가 대비 **${fmtPct(c.upside, true)}**, 컨센 괴리 **${fmtPct(c.epsGap, true)}**)`,
    ``,
    `| 구분 (${CFG.unit}) | ${y1} 컨센 | ${y1} 커스텀 | ${y2} 컨센 | ${y2} 커스텀 | ${y3} 커스텀 |`,
    `| :--- | :---: | :---: | :---: | :---: | :---: |`,
    `| **전사 매출** | ${fmtMoney(CONS.rev[0])} | ${fmtMoney(c.estRev[0])} | ${fmtMoney(CONS.rev[1])} | ${fmtMoney(c.estRev[1])} | ${fmtMoney(c.estRev[2])} |`,
    `| **전사 영업이익** | ${fmtMoney(CONS.op[0])} | ${fmtMoney(c.estOp[0])} | ${fmtMoney(CONS.op[1])} | ${fmtMoney(c.estOp[1])} | ${fmtMoney(c.estOp[2])} |`,
    `| **전사 OPM (%)** | ${fmtPct(CONS.opm[0])} | ${fmtPct(c.estOpm[0])} | ${fmtPct(CONS.opm[1])} | ${fmtPct(c.estOpm[1])} | ${fmtPct(c.estOpm[2])} |`,
    `| **EPS** | ${fmtPrice(CONS.eps[0])} | ${fmtPrice(c.estEps[0])} | ${fmtPrice(CONS.eps[1])} | ${fmtPrice(c.estEps[1])} | ${fmtPrice(c.estEps[2])} |`,
  ];
  c.segProj.forEach((sp) => {
    lines.push(`| ▸ ${sp.name} (커스텀) | - | ${fmtMoney(sp.revs[0])} (${sp.opms[0].toFixed(1)}%) | - | ${fmtMoney(sp.revs[1])} (${sp.opms[1].toFixed(1)}%) | ${fmtMoney(sp.revs[2])} (${sp.opms[2].toFixed(1)}%) |`);
  });

  if (STATE.customMethod === 'driver') {
    lines.push(``);
    lines.push(`#### 🧮 사업부별 핵심 동인 가정 (${y1} 기준: Q·P·C·F)`);
    lines.push(`| 사업부문 | 물량·가동률(Q) | 판가·믹스(P) | 변동원가(C) | 고정비·CAPEX(F) | 고정비 비중 |`);
    lines.push(`| :--- | :---: | :---: | :---: | :---: | :---: |`);
    STATE.segs.forEach(s => {
      lines.push(`| **${s.name}** | ${s.q_label} **${fmtPct(s.q[0], true)}** | ${s.p_label} **${fmtPct(s.p[0], true)}** | ${s.c_label} **${fmtPct(s.c[0], true)}** | ${s.f_label} **${fmtPct(s.f[0], true)}** | ${s.fix_ratio}% |`);
    });
  }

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
renderStaticHeadersAndTables();
syncPanelsVisibility();
updateUI();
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
# 4. 노션 블록 조립 (핵심 3줄 동인 요약 + 토글 + 정밀 모델 자동 유지)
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


def b_labeled_bullet(label: str, text: str) -> dict:
    return {
        "object": "block",
        "type": "bulleted_list_item",
        "bulleted_list_item": {
            "rich_text": [
                {"type": "text", "text": {"content": f"{label} "}, "annotations": {"bold": True}},
                {"type": "text", "text": {"content": str(text or "")[:1700]}},
            ]
        },
    }


def b_toggle(title: str, children: list[dict]) -> dict:
    return {
        "object": "block",
        "type": "toggle",
        "toggle": {
            "rich_text": [{"type": "text", "text": {"content": str(title or "")[:1800]}, "annotations": {"bold": True}}],
            "children": children[:90],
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

    has_trailing_manual = (
        start_idx is not None
        and end_idx is not None
        and end_idx >= start_idx
        and end_idx < len(children) - 1
    )
    after_id = children[start_idx - 1]["id"] if (has_trailing_manual and start_idx > 0) else None

    if start_idx is not None and end_idx is not None and end_idx >= start_idx:
        for b in children[start_idx : end_idx + 1]:
            notion_request("DELETE", f"https://api.notion.com/v1/blocks/{b['id']}")
            time.sleep(0.15)

    for i in range(0, len(main_blocks), 60):
        payload: dict = {"children": main_blocks[i : i + 60]}
        if after_id:
            payload["after"] = after_id
        res_patch = notion_request(
            "PATCH",
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            payload,
        )
        if after_id and res_patch.get("results"):
            after_id = res_patch["results"][-1]["id"]
        time.sleep(0.25)

    tail_payload: dict = {
        "children": [
            {
                "object": "block",
                "type": "toggle",
                "toggle": {"rich_text": [{"type": "text", "text": {"content": toggle_title[:1800]}}]},
            },
            end_marker_block,
        ]
    }
    if after_id:
        tail_payload["after"] = after_id

    tail_res = notion_request(
        "PATCH",
        f"https://api.notion.com/v1/blocks/{page_id}/children",
        tail_payload,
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
    deepdive_specs = get_company_deepdive_specs(prefix, pages_base)
    used_dd_indices: set[int] = set()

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

        drv = seg.get("drivers") or {}
        if drv.get("rev_headline") or drv.get("op_headline"):
            if drv.get("rev_headline"):
                blocks.append(b_labeled_bullet("📈 매출 동인:", drv["rev_headline"]))
            if drv.get("op_headline"):
                blocks.append(b_labeled_bullet("💰 영업이익·마진 동인:", drv["op_headline"]))
            if drv.get("watch_kpi"):
                blocks.append(b_labeled_bullet("🔎 핵심 체크포인트:", drv["watch_kpi"]))
        else:
            for b_txt in (seg.get("bullets") or [])[:4]:
                blocks.append(b_bullet(b_txt))

        toggle_children: list[dict] = []
        if drv.get("revenue_drivers"):
            toggle_children.append(b_para("📈 매출 변동 요인 (P × Q · 제품믹스 · 가격/수요 · 수주/Capa)", bold=True))
            toggle_children.extend(b_bullet(x) for x in drv["revenue_drivers"])
        if drv.get("margin_drivers"):
            toggle_children.append(b_para("💰 영업이익 · 마진 변동 요인 (원가 · 고정비 · 가동률 · 판관비/R&D · 환율)", bold=True))
            toggle_children.extend(b_bullet(x) for x in drv["margin_drivers"])
        if drv.get("capex_supply_risks"):
            toggle_children.append(b_para("🏭 투자(CAPEX) · 공급망 · 주요 리스크", bold=True))
            toggle_children.extend(b_bullet(x) for x in drv["capex_supply_risks"])

        if toggle_children:
            blocks.append(b_toggle(f"🔍 [{seg['name']}] 매출 · 영업이익 핵심 동인 상세 (공시 기반)", toggle_children))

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

        # 해당 사업부 전용 정밀 모델(예: 삼성전자 DS 4대 엔진 모델) 자동 삽입·유지
        for dd_idx, dd in enumerate(deepdive_specs):
            if dd_idx not in used_dd_indices and segment_matches_keywords(seg["name"], dd.get("segment_keywords", [])):
                used_dd_indices.add(dd_idx)
                blocks.append(b_para(dd["title"], bold=True))
                if dd.get("note"):
                    blocks.append(b_para(dd["note"], color="gray", italic=True))
                blocks.append(b_embed(dd["url"]))
                print(f"  -> [DEEPDIVE ATTACHED] {dd['file']} under segment '{seg['name']}'")

    # 사업부명 변경 등으로 매칭되지 않은 정밀 모델도 유실 방지용으로 전사 추정 위에 자동 배치
    leftover_dds = [dd for i, dd in enumerate(deepdive_specs) if i not in used_dd_indices]
    if leftover_dds:
        blocks.append(b_divider())
        blocks.append(b_heading(2, "• 핵심 사업부 정밀 모델"))
        for dd in leftover_dds:
            blocks.append(b_para(dd["title"], bold=True))
            if dd.get("note"):
                blocks.append(b_para(dd["note"], color="gray", italic=True))
            blocks.append(b_embed(dd["url"]))
            print(f"  -> [DEEPDIVE FALLBACK] {dd['file']} attached before forecast section")

    fc_payload = build_forecast_payload(
        name, market, ticker, currency, company_props, data, anchor, naver_cons=naver_cons
    )
    fc_fname = f"{prefix}_forecast.html"
    render_forecast_html(fc_payload, SEG_DIR / fc_fname, ts_ver)
    fc_url = f"{pages_base}/segments/{fc_fname}?v={ts_ver}"
    probe_urls.append(fc_url)

    blocks.append(b_divider())
    blocks.append(b_heading(2, "• 향후 이익 추정 (컨센서스 vs 커스텀)"))
    blocks.append(
        b_para(
            "💡 [📊 컨센서스]에서 네이버 증권 컨센서스를 확인하고, [✏️ 커스텀] → [🧮 드라이버 계산식]에서 사업부별 물량(Q)·판가(P)·원가(C)·고정비(F) 변수를 직접 조정해 이익과 목표주가를 산출하세요.",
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
    parser = argparse.ArgumentParser(description="Auto-build segment charts, P&L drivers, deep-dive models & forecast simulator in Notion.")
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

    print(f"[INFO] Segment + DeepDive sync targets={len(targets)} | StartYear={args.start_year} | Models={gemini_models[:4]}")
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
                num_text, drv_text, source_label = collect_kr_filing_context(filing_id, start_year=args.start_year)
                naver_cons = fetch_naver_consensus(ticker)
            else:
                num_text, drv_text, source_label = collect_us_filing_context(filing_id, start_year=args.start_year)
                naver_cons = None

            anchor = fetch_company_financials_history(fin_db_id, pid, currency, start_year=args.start_year)
            raw_json = extract_segments_with_gemini(
                name, market, currency, num_text, anchor, gemini_models, start_year=args.start_year
            )
            norm_data, val_status = normalize_and_validate(raw_json, anchor, start_year=args.start_year)

            if drv_text.strip():
                try:
                    drv_json = extract_segment_drivers_with_gemini(
                        name, market, bm_type, norm_data, drv_text, gemini_models
                    )
                    merge_driver_insights(norm_data, drv_json)
                except Exception as drv_e:
                    print(f"  -> [WARN] Step 2 driver deep-dive skipped for {name}: {drv_e}")

            art = build_company_artifacts(
                name, market, ticker, currency, pr, norm_data, anchor, naver_cons, source_label, val_status, pages_base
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
