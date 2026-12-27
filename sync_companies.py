import io
import json
import os
import re
import time
import warnings
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import yfinance as yf

warnings.filterwarnings("ignore", category=DeprecationWarning)

NOTION_TOKEN = os.environ["NOTION_TOKEN"].strip()
COMPANIES_DB_ID = os.environ["NOTION_COMPANIES_DB_ID"].strip()
FINANCIALS_DB_ID = os.environ["NOTION_FINANCIALS_DB_ID"].strip()
FILINGS_DB_ID = os.environ["NOTION_FILINGS_DB_ID"].strip()
DART_API_KEY = os.environ["DART_API_KEY"].strip()
SEC_USER_AGENT = os.environ["SEC_USER_AGENT"].strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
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
DOCS_DIR = Path("docs")
CHARTS_DIR = DOCS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def clean_notion_id(raw_id: str) -> str:
    cleaned = raw_id.split("?")[0].replace("-", "")
    matches = re.findall(r"([0-9a-fA-F]{32})", cleaned)
    if not matches:
        raise ValueError(f"Invalid Notion ID format: {raw_id}")
    return matches[-1]


def notion_request(method: str, url: str, json_body: dict | None = None) -> dict:
    for attempt in range(5):
        resp = requests.request(
            method, url, headers=NOTION_HEADERS, json=json_body, timeout=30
        )
        if resp.status_code in (429, 502, 503, 529):
            wait = int(resp.headers.get("Retry-After", 2 ** attempt))
            time.sleep(wait)
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"Notion {resp.status_code} {url}: {resp.text[:400]}")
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


def get_db_schema(db_id: str) -> dict:
    return notion_request("GET", f"https://api.notion.com/v1/databases/{db_id}")


def ensure_db_properties(db_id: str, required_props: dict) -> dict:
    schema = get_db_schema(db_id)
    existing = schema.get("properties", {})
    missing = {k: v for k, v in required_props.items() if k not in existing}
    if missing:
        notion_request(
            "PATCH",
            f"https://api.notion.com/v1/databases/{db_id}",
            {"properties": missing},
        )
        schema = get_db_schema(db_id)
    return schema.get("properties", {})


def find_prop_by_type(props: dict, ptype: str, target_db_id: str | None = None) -> str | None:
    target_clean = clean_notion_id(target_db_id) if target_db_id else None
    for name, meta in props.items():
        if meta.get("type") != ptype:
            continue
        if ptype == "relation" and target_clean:
            rel_db = meta.get("relation", {}).get("database_id", "")
            if rel_db and clean_notion_id(rel_db) == target_clean:
                return name
        else:
            return name
    return None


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


def rt(text: str, limit: int = 1900) -> dict:
    s = (text or "").strip()[:limit]
    return {"rich_text": [{"text": {"content": s}}]} if s else {"rich_text": []}


def get_pages_base_url() -> str:
    if "/" in GITHUB_REPO:
        owner, repo = GITHUB_REPO.split("/", 1)
        return f"https://{owner}.github.io/{repo}"
    return ""


def resolve_gemini_model() -> str | None:
    if not GEMINI_API_KEY:
        return None
    exclude_terms = (
        "image", "tts", "audio", "live", "embedding",
        "aqa", "robotics", "computer-use", "veo", "imagen",
    )
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except Exception as e:
        print(f"[WARN] Failed to list Gemini models: {e}")
        return None

    candidates = []
    for m in models:
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        name = m.get("name", "").replace("models/", "").strip()
        low = name.lower()
        if not low.startswith("gemini") or any(ex in low for ex in exclude_terms):
            continue
        candidates.append(name)

    if not candidates:
        return None

    for pref in ("gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
        if pref in candidates:
            return pref

    flash_models = [c for c in candidates if "flash" in c.lower()]
    if flash_models:
        def score(s: str):
            low = s.lower()
            nums = [int(x) for x in re.findall(r"\d+", low)[:2]]
            ver = tuple(nums + [0] * (2 - len(nums)))
            is_stable = 0 if ("preview" in low or "exp" in low) else 1
            is_full = 0 if "lite" in low else 1
            return (ver, is_stable, is_full, s)
        flash_models.sort(key=score, reverse=True)
        return flash_models[0]

    return candidates[0]


def get_usdkrw_rate() -> float:
    for symbol in ("KRW=X", "USDKRW=X"):
        try:
            hist = yf.Ticker(symbol).history(period="5d")
            if not hist.empty:
                return float(hist["Close"].dropna().iloc[-1])
        except Exception:
            continue
    raise RuntimeError("Failed to fetch USD/KRW FX rate")


def load_dart_corp_map() -> dict[str, str]:
    url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={DART_API_KEY}"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    mapping = {}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        root = ET.fromstring(zf.read(zf.namelist()[0]))
        for item in root.findall("list"):
            stock_code = (item.findtext("stock_code") or "").strip()
            corp_code = (item.findtext("corp_code") or "").strip()
            if stock_code and corp_code:
                mapping[stock_code] = corp_code
    return mapping


def load_sec_cik_map() -> dict[str, str]:
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return {
        str(v["ticker"]).upper(): str(v["cik_str"]).zfill(10)
        for v in data.values()
        if "ticker" in v and "cik_str" in v
    }


def parse_amount(val: str | None) -> float | None:
    if not val:
        return None
    s = str(val).replace(",", "").strip()
    if s in ("", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def extract_df_cell(df: pd.DataFrame | None, row_key: str, col_key: str) -> float | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    try:
        idx_map = {str(i).strip().lower(): i for i in df.index}
        col_map = {str(c).strip().lower(): c for c in df.columns}
        rk = idx_map.get(row_key.lower())
        ck = col_map.get(col_key.lower())
        if rk is None or ck is None:
            return None
        return safe_float(df.loc[rk, ck])
    except Exception:
        return None


def fetch_dart_single_report(corp_code: str, year: int, reprt_code: str) -> dict | None:
    for fs_div in ("CFS", "OFS"):
        url = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
        params = {
            "crtfc_key": DART_API_KEY,
            "corp_code": corp_code.zfill(8),
            "bsns_year": str(year),
            "reprt_code": reprt_code,
            "fs_div": fs_div,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            continue
        if data.get("status") != "000":
            continue

        rev = op_inc = net_parent = net_total = None
        rev_cum = op_cum = net_parent_cum = net_total_cum = None
        eq_parent = eq_total = liab_total = None

        for row in data.get("list", []):
            sj = row.get("sj_div")
            aid = (row.get("account_id") or "").strip()
            anm = (row.get("account_nm") or "").replace(" ", "").strip()
            amt = parse_amount(row.get("thstrm_amount"))
            add_amt = parse_amount(row.get("thstrm_add_amount"))

            if sj in ("IS", "CIS"):
                if rev is None and (
                    aid in ("ifrs-full_Revenue", "ifrs_Revenue")
                    or anm in ("매출액", "영업수익", "수익(매출액)")
                ):
                    rev = amt
                    rev_cum = add_amt
                elif op_inc is None and (
                    aid == "dart_OperatingIncomeLoss"
                    or anm in ("영업이익", "영업이익(손실)")
                ):
                    op_inc = amt
                    op_cum = add_amt
                elif net_parent is None and (
                    aid in (
                        "ifrs-full_ProfitLossAttributableToOwnersOfParent",
                        "ifrs_ProfitLossAttributableToOwnersOfParent",
                    )
                    or ("지배기업" in anm and ("순이익" in anm or "당기순이익" in anm))
                ):
                    net_parent = amt
                    net_parent_cum = add_amt
                elif net_total is None and (
                    aid in ("ifrs-full_ProfitLoss", "ifrs_ProfitLoss")
                    or anm in ("당기순이익", "당기순이익(손실)")
                ):
                    net_total = amt
                    net_total_cum = add_amt
            elif sj == "BS":
                if eq_parent is None and (
                    aid in ("ifrs-full_EquityAttributableToOwnersOfParent", "ifrs_EquityAttributableToOwnersOfParent")
                    or ("지배기업" in anm and "자본" in anm)
                ):
                    eq_parent = amt
                elif eq_total is None and (
                    aid in ("ifrs-full_Equity", "ifrs_Equity")
                    or anm in ("자본총계",)
                ):
                    eq_total = amt
                elif liab_total is None and (
                    aid in ("ifrs-full_Liabilities", "ifrs_Liabilities")
                    or anm in ("부채총계",)
                ):
                    liab_total = amt

        net_inc = net_parent if net_parent is not None else net_total
        net_cum = net_parent_cum if net_parent_cum is not None else net_total_cum
        equity = eq_parent if eq_parent is not None else eq_total
        if rev is not None or op_inc is not None or net_inc is not None:
            return {
                "revenue": rev,
                "op_income": op_inc,
                "net_income": net_inc,
                "revenue_cum": rev_cum,
                "op_income_cum": op_cum,
                "net_income_cum": net_cum,
                "equity": equity,
                "liabilities": liab_total,
            }
    return None


def fetch_dart_history(corp_code: str, max_years: int = 6) -> tuple[list[dict], list[dict]]:
    cur_year = datetime.now(KST).year
    annual_records = []
    quarterly_records = []
    q_end_dates = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
    q_codes = [(1, "11013"), (2, "11012"), (3, "11014")]

    for year in range(cur_year - max_years, cur_year + 1):
        yr_q: dict[int, dict] = {}
        for q_num, rcode in q_codes:
            rep = fetch_dart_single_report(corp_code, year, rcode)
            time.sleep(0.08)
            if not rep:
                continue
            yr_q[q_num] = rep
            rev = rep["revenue"]
            op = rep["op_income"]
            ni = rep["net_income"]
            if q_num == 2 and 1 in yr_q:
                if rev is None and rep["revenue_cum"] is not None and yr_q[1]["revenue"] is not None:
                    rev = rep["revenue_cum"] - yr_q[1]["revenue"]
                if op is None and rep["op_income_cum"] is not None and yr_q[1]["op_income"] is not None:
                    op = rep["op_income_cum"] - yr_q[1]["op_income"]
                if ni is None and rep["net_income_cum"] is not None and yr_q[1]["net_income"] is not None:
                    ni = rep["net_income_cum"] - yr_q[1]["net_income"]
            elif q_num == 3 and 2 in yr_q:
                p_rev = yr_q[2]["revenue_cum"] or ((yr_q[1]["revenue"] + yr_q[2]["revenue"]) if (1 in yr_q and yr_q[1]["revenue"] is not None and yr_q[2]["revenue"] is not None) else None)
                p_op = yr_q[2]["op_income_cum"] or ((yr_q[1]["op_income"] + yr_q[2]["op_income"]) if (1 in yr_q and yr_q[1]["op_income"] is not None and yr_q[2]["op_income"] is not None) else None)
                p_ni = yr_q[2]["net_income_cum"] or ((yr_q[1]["net_income"] + yr_q[2]["net_income"]) if (1 in yr_q and yr_q[1]["net_income"] is not None and yr_q[2]["net_income"] is not None) else None)
                if rev is None and rep["revenue_cum"] is not None and p_rev is not None:
                    rev = rep["revenue_cum"] - p_rev
                if op is None and rep["op_income_cum"] is not None and p_op is not None:
                    op = rep["op_income_cum"] - p_op
                if ni is None and rep["net_income_cum"] is not None and p_ni is not None:
                    ni = rep["net_income_cum"] - p_ni

            quarterly_records.append({
                "year": year,
                "quarter": q_num,
                "end_date": f"{year}-{q_end_dates[q_num]}",
                "revenue": rev,
                "op_income": op,
                "net_income": ni,
                "equity": rep["equity"],
                "liabilities": rep["liabilities"],
            })

        ann = fetch_dart_single_report(corp_code, year, "11011")
        time.sleep(0.08)
        if ann:
            annual_records.append({
                "year": year,
                "end_date": f"{year}-12-31",
                "revenue": ann["revenue"],
                "op_income": ann["op_income"],
                "net_income": ann["net_income"],
                "equity": ann["equity"],
                "liabilities": ann["liabilities"],
            })

            def derive_q4(metric: str) -> float | None:
                a_val = ann.get(metric)
                if a_val is None:
                    return None
                q3_cum = yr_q.get(3, {}).get(f"{metric}_cum")
                if q3_cum is not None:
                    return a_val - q3_cum
                parts = [yr_q.get(q, {}).get(metric) for q in (1, 2, 3)]
                if all(p is not None for p in parts):
                    return a_val - sum(parts)
                return None

            q4_rev = derive_q4("revenue")
            q4_op = derive_q4("op_income")
            q4_ni = derive_q4("net_income")
            if any(v is not None for v in (q4_rev, q4_op, q4_ni)):
                quarterly_records.append({
                    "year": year,
                    "quarter": 4,
                    "end_date": f"{year}-12-31",
                    "revenue": q4_rev,
                    "op_income": q4_op,
                    "net_income": q4_ni,
                    "equity": ann["equity"],
                    "liabilities": ann["liabilities"],
                })

    annual_records.sort(key=lambda x: x["year"])
    quarterly_records.sort(key=lambda x: (x["year"], x["quarter"]))
    return annual_records[-max_years:], quarterly_records[-(max_years * 4):]


def collect_sec_facts(
    facts: dict,
    concepts: list[str],
    unit_key: str = "USD",
    mode: str = "annual",
) -> list[tuple[str, str, str, float]]:
    out = []
    valid_forms = (
        ("10-K", "10-K/A", "20-F", "20-F/A")
        if mode == "annual"
        else ("10-Q", "10-Q/A", "10-K", "10-K/A", "20-F", "20-F/A")
    )
    for taxonomy in ("us-gaap", "ifrs-full", "dei"):
        tax_dict = facts.get(taxonomy, {})
        for concept in concepts:
            units = tax_dict.get(concept, {}).get("units", {}).get(unit_key, [])
            for item in units:
                if item.get("form") not in valid_forms:
                    continue
                val = item.get("val")
                end = item.get("end")
                start = item.get("start") or ""
                filed = item.get("filed", "")
                if val is None or not end:
                    continue
                if mode != "instant":
                    if not start:
                        continue
                    try:
                        days = (
                            datetime.strptime(end, "%Y-%m-%d")
                            - datetime.strptime(start, "%Y-%m-%d")
                        ).days
                    except ValueError:
                        continue
                    if mode == "annual" and not (330 <= days <= 385):
                        continue
                    if mode == "quarter" and not (70 <= days <= 110):
                        continue
                    if mode == "ytd9" and not (240 <= days <= 295):
                        continue
                out.append((start, end, filed, float(val)))
    return out


def fetch_sec_history(cik: str, max_years: int = 6) -> tuple[list[dict], list[dict]]:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    facts = resp.json().get("facts", {})

    rev_c = [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "Revenue",
    ]
    op_c = ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"]
    ni_c = ["NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss"]
    eq_c = [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "Equity",
    ]
    liab_c = ["Liabilities"]

    def latest_by_year(entries: list[tuple[str, str, str, float]]) -> dict[int, tuple[str, str, float]]:
        by_y: dict[int, tuple[str, str, str, float]] = {}
        for start, end, filed, val in entries:
            y = int(end[:4])
            prev = by_y.get(y)
            if prev is None or (end, filed) > (prev[1], prev[2]):
                by_y[y] = (start, end, filed, val)
        return {y: (v[0], v[1], v[3]) for y, v in by_y.items()}

    def latest_instant_map(entries: list[tuple[str, str, str, float]]) -> dict[str, float]:
        by_end: dict[str, tuple[str, float]] = {}
        for _, end, filed, val in entries:
            prev = by_end.get(end)
            if prev is None or filed > prev[0]:
                by_end[end] = (filed, val)
        return {k: v[1] for k, v in by_end.items()}

    eq_inst = latest_instant_map(collect_sec_facts(facts, eq_c, mode="instant"))
    liab_inst = latest_instant_map(collect_sec_facts(facts, liab_c, mode="instant"))

    def nearest_bs(bs_map: dict[str, float], target_end: str) -> float | None:
        t_dt = datetime.strptime(target_end, "%Y-%m-%d")
        best_val = None
        best_diff = 15
        for d_str, val in bs_map.items():
            diff = abs((datetime.strptime(d_str, "%Y-%m-%d") - t_dt).days)
            if diff < best_diff:
                best_diff = diff
                best_val = val
        return best_val

    rev_a = latest_by_year(collect_sec_facts(facts, rev_c, mode="annual"))
    op_a = latest_by_year(collect_sec_facts(facts, op_c, mode="annual"))
    ni_a = latest_by_year(collect_sec_facts(facts, ni_c, mode="annual"))

    all_years = sorted(set(rev_a) | set(ni_a) | set(op_a))[-max_years:]
    annual_records = []
    for y in all_years:
        meta = rev_a.get(y) or ni_a.get(y) or op_a.get(y)
        start_d, end_d = meta[0], meta[1]
        annual_records.append({
            "year": y,
            "start_date": start_d,
            "end_date": end_d,
            "revenue": rev_a.get(y, (None, None, None))[2],
            "op_income": op_a.get(y, (None, None, None))[2],
            "net_income": ni_a.get(y, (None, None, None))[2],
            "equity": nearest_bs(eq_inst, end_d),
            "liabilities": nearest_bs(liab_inst, end_d),
        })

    raw_q = {
        "revenue": collect_sec_facts(facts, rev_c, mode="quarter"),
        "op_income": collect_sec_facts(facts, op_c, mode="quarter"),
        "net_income": collect_sec_facts(facts, ni_c, mode="quarter"),
    }
    raw_ytd9 = {
        "revenue": collect_sec_facts(facts, rev_c, mode="ytd9"),
        "op_income": collect_sec_facts(facts, op_c, mode="ytd9"),
        "net_income": collect_sec_facts(facts, ni_c, mode="ytd9"),
    }

    q_by_end: dict[str, dict] = {}
    for metric, entries in raw_q.items():
        best: dict[str, tuple[str, str, float]] = {}
        for start, end, filed, val in entries:
            if end not in best or filed > best[end][1]:
                best[end] = (start, filed, val)
        for end, (start, _, val) in best.items():
            q_by_end.setdefault(end, {"start_date": start, "end_date": end})
            q_by_end[end][metric] = val

    ytd9_by_metric: dict[str, list[tuple[str, str, float]]] = {}
    for metric, entries in raw_ytd9.items():
        best_y: dict[tuple[str, str], tuple[str, str, str, float]] = {}
        for start, end, filed, val in entries:
            key = (start[:7], end[:7])
            if key not in best_y or filed > best_y[key][2]:
                best_y[key] = (start, end, filed, val)
        ytd9_by_metric[metric] = [(v[0], v[1], v[3]) for v in best_y.values()]

    annual_sorted = sorted(annual_records, key=lambda x: x["end_date"])

    def assign_fy_q(end_str: str) -> tuple[int, int]:
        e_dt = datetime.strptime(end_str, "%Y-%m-%d")
        for a in annual_sorted:
            a_end = datetime.strptime(a["end_date"], "%Y-%m-%d")
            a_start = (
                datetime.strptime(a["start_date"], "%Y-%m-%d")
                if a.get("start_date")
                else a_end - timedelta(days=364)
            )
            if (a_start - timedelta(days=10)) <= e_dt <= (a_end + timedelta(days=10)):
                elapsed = (e_dt - a_start).days
                q = min(4, max(1, int(round(elapsed / 91.25))))
                return a["year"], q
        if annual_sorted:
            last_a = annual_sorted[-1]
            last_end = datetime.strptime(last_a["end_date"], "%Y-%m-%d")
            if e_dt > last_end + timedelta(days=10):
                elapsed = (e_dt - last_end).days
                fy_offset = (elapsed - 1) // 365 + 1
                rem_days = elapsed - (fy_offset - 1) * 365
                q = min(4, max(1, int(round(rem_days / 91.25))))
                return last_a["year"] + fy_offset, q
        return e_dt.year, (e_dt.month - 1) // 3 + 1

    q_map: dict[tuple[int, int], dict] = {}
    for end_str, rec in sorted(q_by_end.items()):
        fy, q = assign_fy_q(end_str)
        q_map[(fy, q)] = {
            "year": fy,
            "quarter": q,
            "end_date": end_str,
            "revenue": rec.get("revenue"),
            "op_income": rec.get("op_income"),
            "net_income": rec.get("net_income"),
            "equity": nearest_bs(eq_inst, end_str),
            "liabilities": nearest_bs(liab_inst, end_str),
        }

    for a in annual_sorted:
        fy = a["year"]
        a_end = a["end_date"]
        a_start_dt = (
            datetime.strptime(a["start_date"], "%Y-%m-%d")
            if a.get("start_date")
            else datetime.strptime(a_end, "%Y-%m-%d") - timedelta(days=364)
        )
        q4 = q_map.get(
            (fy, 4),
            {
                "year": fy,
                "quarter": 4,
                "end_date": a_end,
                "revenue": None,
                "op_income": None,
                "net_income": None,
                "equity": a.get("equity"),
                "liabilities": a.get("liabilities"),
            },
        )
        if q4["equity"] is None:
            q4["equity"] = a.get("equity")
        if q4["liabilities"] is None:
            q4["liabilities"] = a.get("liabilities")

        for m in ("revenue", "op_income", "net_income"):
            if q4.get(m) is not None or a.get(m) is None:
                continue
            ytd9_val = None
            for y_start, _, val in ytd9_by_metric.get(m, []):
                if abs((datetime.strptime(y_start, "%Y-%m-%d") - a_start_dt).days) <= 12:
                    ytd9_val = val
                    break
            if ytd9_val is not None:
                q4[m] = a[m] - ytd9_val
            else:
                parts = [q_map.get((fy, qq), {}).get(m) for qq in (1, 2, 3)]
                if all(p is not None for p in parts):
                    q4[m] = a[m] - sum(parts)

        if any(q4.get(m) is not None for m in ("revenue", "op_income", "net_income")):
            q_map[(fy, 4)] = q4

    quarterly_records = [q_map[k] for k in sorted(q_map.keys())][-(max_years * 4 + 4):]
    return annual_records, quarterly_records


def enrich_annual_records(records: list[dict], current_shares: float | None) -> list[dict]:
    records = sorted(records, key=lambda x: x["year"])
    for i, r in enumerate(records):
        rev, op, ni, eq, liab = r["revenue"], r["op_income"], r["net_income"], r["equity"], r["liabilities"]
        r["period_type"] = "Annual"
        r["quarter_label"] = "FY"
        r["opm"] = round(op / rev, 4) if (rev and op is not None and rev > 0) else None
        r["roe"] = round(ni / eq, 4) if (eq and ni is not None and eq > 0) else None
        r["debt_ratio"] = round(liab / eq, 4) if (eq and liab is not None and eq > 0) else None
        r["rev_qoq"] = None
        r["op_qoq"] = None

        if i > 0:
            prev_rev = records[i - 1]["revenue"]
            prev_op = records[i - 1]["op_income"]
            r["rev_yoy"] = round((rev - prev_rev) / abs(prev_rev), 4) if (rev is not None and prev_rev and prev_rev > 0) else None
            r["op_yoy"] = round((op - prev_op) / abs(prev_op), 4) if (op is not None and prev_op and prev_op > 0) else None
        else:
            r["rev_yoy"] = None
            r["op_yoy"] = None

        r["eps"] = (ni / current_shares) if (ni is not None and current_shares and current_shares > 0) else None
        r["bps"] = (eq / current_shares) if (eq is not None and current_shares and current_shares > 0) else None
    return records[-5:]


def enrich_quarterly_records(records: list[dict], current_shares: float | None) -> list[dict]:
    records = sorted(records, key=lambda x: (x["year"], x["quarter"]))
    by_yq = {(r["year"], r["quarter"]): r for r in records}

    for i, r in enumerate(records):
        rev, op, ni, eq, liab = r["revenue"], r["op_income"], r["net_income"], r["equity"], r["liabilities"]
        r["period_type"] = "Quarterly"
        r["quarter_label"] = f"Q{r['quarter']}"
        r["opm"] = round(op / rev, 4) if (rev and op is not None and rev > 0) else None
        r["debt_ratio"] = round(liab / eq, 4) if (eq and liab is not None and eq > 0) else None

        if i >= 3:
            w = records[i - 3 : i + 1]
            nis = [x["net_income"] for x in w]
            revs = [x["revenue"] for x in w]
            ops = [x["op_income"] for x in w]
            r["ttm_net_income"] = sum(nis) if all(v is not None for v in nis) else None
            r["ttm_revenue"] = sum(revs) if all(v is not None for v in revs) else None
            r["ttm_op_income"] = sum(ops) if all(v is not None for v in ops) else None
        else:
            r["ttm_net_income"] = None
            r["ttm_revenue"] = None
            r["ttm_op_income"] = None

        if eq and eq > 0:
            if r["ttm_net_income"] is not None:
                r["roe"] = round(r["ttm_net_income"] / eq, 4)
            elif ni is not None:
                r["roe"] = round((ni * 4) / eq, 4)
            else:
                r["roe"] = None
        else:
            r["roe"] = None

        prev_y = by_yq.get((r["year"] - 1, r["quarter"]))
        if prev_y:
            pr, po = prev_y["revenue"], prev_y["op_income"]
            r["rev_yoy"] = round((rev - pr) / abs(pr), 4) if (rev is not None and pr and pr > 0) else None
            r["op_yoy"] = round((op - po) / abs(po), 4) if (op is not None and po and po > 0) else None
        else:
            r["rev_yoy"] = None
            r["op_yoy"] = None

        if i > 0:
            pq_r, pq_o = records[i - 1]["revenue"], records[i - 1]["op_income"]
            r["rev_qoq"] = round((rev - pq_r) / abs(pq_r), 4) if (rev is not None and pq_r and pq_r > 0) else None
            r["op_qoq"] = round((op - pq_o) / abs(pq_o), 4) if (op is not None and pq_o and pq_o > 0) else None
        else:
            r["rev_qoq"] = None
            r["op_qoq"] = None

        r["eps"] = (ni / current_shares) if (ni is not None and current_shares and current_shares > 0) else None
        r["ttm_eps"] = (r["ttm_net_income"] / current_shares) if (r["ttm_net_income"] is not None and current_shares and current_shares > 0) else None
        r["bps"] = (eq / current_shares) if (eq is not None and current_shares and current_shares > 0) else None

    return records[-20:]


def to_yf_symbol(market: str, exchange: str, ticker: str) -> str:
    if market == "KR":
        suffix = ".KQ" if exchange.upper() == "KOSDAQ" else ".KS"
        return f"{ticker.zfill(6)}{suffix}"
    return ticker.upper().replace(".", "-")


def sanitize_ratio(val: float | None, max_val: float = 500.0) -> float | None:
    if val is None or val <= 0 or val > max_val or np.isnan(val) or np.isinf(val):
        return None
    return round(float(val), 2)


def fetch_forward_consensus(ticker_obj: yf.Ticker, info: dict, price: float | None, currency: str) -> dict:
    cons_eps_fy1 = None
    cons_eps_fy2 = None
    cons_rev_growth = None
    cons_tp = safe_float(info.get("targetMeanPrice"))
    yf_fwd_eps = safe_float(info.get("forwardEps"))
    yf_fwd_pe = safe_float(info.get("forwardPE"))

    try:
        ee = ticker_obj.earnings_estimate
        cons_eps_fy1 = extract_df_cell(ee, "0y", "avg")
        cons_eps_fy2 = extract_df_cell(ee, "+1y", "avg")
    except Exception:
        pass

    try:
        re_df = ticker_obj.revenue_estimate
        cons_rev_growth = extract_df_cell(re_df, "0y", "growth")
    except Exception:
        pass

    if cons_eps_fy1 is None:
        cons_eps_fy1 = yf_fwd_eps

    if price and cons_eps_fy1 and cons_eps_fy1 > 0:
        fwd_per = sanitize_ratio(price / cons_eps_fy1, 500.0)
    else:
        fwd_per = sanitize_ratio(yf_fwd_pe, 500.0)

    ndigits = 0 if currency == "KRW" else 2
    return {
        "cons_eps_fy1": round(cons_eps_fy1, ndigits) if cons_eps_fy1 is not None else None,
        "cons_eps_fy2": round(cons_eps_fy2, ndigits) if cons_eps_fy2 is not None else None,
        "fwd_per": fwd_per,
        "cons_rev_growth": round(cons_rev_growth, 4) if cons_rev_growth is not None else None,
        "cons_tp": round(cons_tp, ndigits) if cons_tp is not None else None,
    }


def fetch_market_and_history(symbol: str, currency: str) -> dict:
    t = yf.Ticker(symbol)
    info = {}
    price = mcap = shares = yf_pe = yf_pb = yf_opm = yf_roe = None
    try:
        info = t.info or {}
        price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"))
        mcap = safe_float(info.get("marketCap"))
        shares = safe_float(info.get("sharesOutstanding"))
        yf_pe = safe_float(info.get("trailingPE"))
        yf_pb = safe_float(info.get("priceToBook"))
        yf_opm = safe_float(info.get("operatingMargins"))
        yf_roe = safe_float(info.get("returnOnEquity"))
    except Exception:
        pass

    hist = pd.DataFrame()
    try:
        hist = t.history(period="5y", interval="1wk")
        if price is None and not hist.empty:
            price = float(hist["Close"].dropna().iloc[-1])
    except Exception:
        pass

    if shares is None and price and mcap and price > 0:
        shares = mcap / price

    consensus = fetch_forward_consensus(t, info, price, currency)

    return {
        "price": price,
        "market_cap": mcap,
        "shares": shares,
        "yf_pe": yf_pe,
        "yf_pb": yf_pb,
        "yf_opm": yf_opm,
        "yf_roe": yf_roe,
        "hist": hist,
        **consensus,
    }


def compute_clean_bands(
    ratio_series: pd.Series, current_ratio: float | None, is_pbr: bool = False
) -> list[float]:
    s = ratio_series.dropna()
    s = s[(s > 0) & np.isfinite(s)]
    if len(s) < 5:
        return []
    q25, q50, q75 = s.quantile(0.25), s.quantile(0.50), s.quantile(0.75)
    iqr = max(q75 - q25, q50 * 0.15)
    upper_fence = q75 + 1.5 * iqr
    lower_fence = max(0.05 if is_pbr else 1.0, q25 - 1.5 * iqr)
    trimmed = s[(s >= lower_fence) & (s <= upper_fence)]
    if len(trimmed) < 5:
        trimmed = s

    low = float(trimmed.quantile(0.08))
    high = float(trimmed.quantile(0.92))
    if current_ratio and np.isfinite(current_ratio) and current_ratio > 0:
        low = min(low, current_ratio * 0.85)
        high = max(high, current_ratio * 1.15)
        high = min(high, max(current_ratio * 2.2, q75 * 1.25))

    if high <= low * 1.1:
        low = low * 0.8
        high = high * 1.2

    raw_step = (high - low) / 4.0
    if is_pbr:
        nice_steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0]
    else:
        nice_steps = [1.0, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0]
    step = min(nice_steps, key=lambda x: abs(x - raw_step))
    if raw_step > nice_steps[-1]:
        step = round(raw_step / 10.0) * 10.0

    base = np.floor(low / step) * step
    if base <= 0:
        base = step
    bands = [round(base + i * step, 2 if is_pbr else 1) for i in range(5)]
    while current_ratio and bands[-1] < current_ratio * 0.95:
        bands = [round(b + step, 2 if is_pbr else 1) for b in bands]
    return bands


def format_mult(m: float, is_pbr: bool) -> str:
    if is_pbr:
        return f"{m:.1f}x" if abs(m * 10 - round(m * 10)) < 1e-6 else f"{m:.2f}x"
    return f"{int(round(m))}x" if abs(m - round(m)) < 1e-6 else f"{m:.1f}x"


def build_band_chart(
    company_name: str,
    market: str,
    ticker: str,
    currency: str,
    hist: pd.DataFrame,
    annual_5y: list[dict],
    quarterly_20q: list[dict],
) -> str | None:
    if hist is None or hist.empty:
        return None

    q_points = [
        {"date": pd.to_datetime(r["end_date"]), "eps": r.get("ttm_eps"), "bps": r.get("bps")}
        for r in quarterly_20q
        if r.get("ttm_eps") is not None or r.get("bps") is not None
    ]
    if len(q_points) >= 4:
        fin_rows = q_points
        basis_tag = "TTM Quarterly"
    elif annual_5y:
        fin_rows = [
            {"date": pd.to_datetime(r["end_date"]), "eps": r.get("eps"), "bps": r.get("bps")}
            for r in annual_5y
        ]
        basis_tag = "Annual"
    else:
        return None

    df = hist[["Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).astype("datetime64[ns]")
    df = df.sort_index()
    df.index.name = "date"

    fin_df = (
        pd.DataFrame(fin_rows)
        .dropna(subset=["date"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
    )
    fin_df["date"] = fin_df["date"].astype("datetime64[ns]")

    fin_idx = fin_df.set_index("date")[["eps", "bps"]]
    all_idx = fin_idx.index.union(df.index).sort_values()
    interp_fin = fin_idx.reindex(all_idx).interpolate(method="time").bfill().ffill()
    merged = df.join(interp_fin).reset_index()

    last_date = merged["date"].iloc[-1]
    last_price = float(merged["Close"].iloc[-1])
    last_eps = float(merged["eps"].iloc[-1]) if pd.notna(merged["eps"].iloc[-1]) else None
    last_bps = float(merged["bps"].iloc[-1]) if pd.notna(merged["bps"].iloc[-1]) else None

    cur_pe = (last_price / last_eps) if (last_eps and last_eps > 0) else None
    cur_pb = (last_price / last_bps) if (last_bps and last_bps > 0) else None

    valid_pe = merged[(merged["eps"].notna()) & (merged["eps"] > 0)].copy()
    pe_series = (valid_pe["Close"] / valid_pe["eps"]).clip(lower=1, upper=300) if len(valid_pe) >= 10 else pd.Series(dtype=float)
    pe_med = float(pe_series.median()) if len(pe_series) else None
    pe_bands = compute_clean_bands(pe_series, cur_pe, is_pbr=False)

    valid_pb = merged[(merged["bps"].notna()) & (merged["bps"] > 0)].copy()
    pb_series = (valid_pb["Close"] / valid_pb["bps"]).clip(lower=0.1, upper=100) if len(valid_pb) >= 10 else pd.Series(dtype=float)
    pb_med = float(pb_series.median()) if len(pb_series) else None
    pb_bands = compute_clean_bands(pb_series, cur_pb, is_pbr=True)

    cur_sym = "₩" if currency == "KRW" else "$"
    price_str = f"{cur_sym}{last_price:,.0f}" if currency == "KRW" else f"{cur_sym}{last_price:,.2f}"
    pe_sub = f"Now {cur_pe:.1f}x · 5Y Med {pe_med:.1f}x" if (cur_pe and pe_med) else "N/A"
    pb_sub = f"Now {cur_pb:.2f}x · 5Y Med {pb_med:.2f}x" if (cur_pb and pb_med) else "N/A"

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=(
            f"<b>PER Band</b>  <span style='font-size:11px;color:#94a3b8'>{pe_sub}</span>",
            f"<b>PBR Band</b>  <span style='font-size:11px;color:#94a3b8'>{pb_sub}</span>",
        ),
    )

    line_colors = ["#38bdf8", "#60a5fa", "#94a3b8", "#f59e0b", "#f87171"]
    fill_colors = [
        None,
        "rgba(56, 189, 248, 0.08)",
        "rgba(148, 163, 184, 0.08)",
        "rgba(245, 158, 11, 0.08)",
        "rgba(248, 113, 113, 0.09)",
    ]

    x_start = merged["date"].iloc[0]
    x_pad_end = last_date + pd.Timedelta(days=210)

    def add_panel(col_idx: int, valid_df: pd.DataFrame, metric_col: str, bands: list[float], is_pbr: bool):
        xref = "x" if col_idx == 1 else "x2"
        yref = "y" if col_idx == 1 else "y2"
        top_vals = [float(merged["Close"].max())]

        for i, mult in enumerate(bands):
            y_vals = valid_df[metric_col] * mult
            top_vals.append(float(y_vals.max()))
            lbl = format_mult(mult, is_pbr)
            fig.add_trace(
                go.Scatter(
                    x=valid_df["date"],
                    y=y_vals,
                    mode="lines",
                    name=f"{'PBR' if is_pbr else 'PER'} {lbl}",
                    showlegend=False,
                    line=dict(
                        color=line_colors[i % len(line_colors)],
                        width=1.1,
                        dash="dot" if i != 2 else "dash",
                    ),
                    fill="tonexty" if i > 0 else None,
                    fillcolor=fill_colors[i % len(fill_colors)] if i > 0 else None,
                    hovertemplate=(
                        f"{lbl}: {cur_sym}%{{y:,.0f}}<extra></extra>"
                        if currency == "KRW"
                        else f"{lbl}: {cur_sym}%{{y:,.2f}}<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )
            fig.add_annotation(
                x=last_date,
                y=float(y_vals.iloc[-1]),
                xref=xref,
                yref=yref,
                text=f" {lbl}",
                showarrow=False,
                xanchor="left",
                font=dict(
                    size=10,
                    color=line_colors[i % len(line_colors)],
                    family="Inter, -apple-system, sans-serif",
                ),
            )

        fig.add_trace(
            go.Scatter(
                x=merged["date"],
                y=merged["Close"],
                mode="lines",
                name="Price",
                showlegend=False,
                line=dict(color="#f8fafc", width=2.3),
                hovertemplate=(
                    f"Price: {cur_sym}%{{y:,.0f}}<extra></extra>"
                    if currency == "KRW"
                    else f"Price: {cur_sym}%{{y:,.2f}}<extra></extra>"
                ),
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=[last_date],
                y=[last_price],
                mode="markers",
                showlegend=False,
                marker=dict(color="#f8fafc", size=6, line=dict(color="#0ea5e9", width=1.5)),
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx,
        )

        y_max = max(top_vals) * 1.08
        fig.update_xaxes(
            range=[x_start, x_pad_end],
            showgrid=False,
            zeroline=False,
            linecolor="rgba(148,163,184,0.22)",
            tickfont=dict(size=10, color="#94a3b8"),
            dtick="M12",
            tickformat="%Y",
            row=1,
            col=col_idx,
        )
        fig.update_yaxes(
            range=[0, y_max],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.10)",
            zeroline=False,
            tickfont=dict(size=10, color="#94a3b8"),
            tickprefix="" if currency == "KRW" else "$",
            separatethousands=True,
            row=1,
            col=col_idx,
        )

    add_panel(1, valid_pe, "eps", pe_bands, is_pbr=False)
    add_panel(2, valid_pb, "bps", pb_bands, is_pbr=True)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#191919",
        plot_bgcolor="#191919",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            color="#e2e8f0",
        ),
        title=dict(
            text=f"<b>{company_name}</b> <span style='color:#94a3b8;font-size:13px'>({market}:{ticker})  ·  Last {price_str}  ·  {basis_tag}</span>",
            x=0.01,
            y=0.96,
            font=dict(size=15, color="#f8fafc"),
        ),
        height=410,
        margin=dict(l=48, r=42, t=68, b=32),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="#334155",
            font=dict(size=11, color="#f8fafc"),
        ),
    )
    for ann in fig.layout.annotations:
        if "Band" in (ann.text or ""):
            ann.yshift = 6

    inner_html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
    )
    full_html = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
html, body {{ margin: 0; padding: 0; background: #191919; overflow: hidden; width: 100%; height: 100%; }}
.plotly-graph-div {{ width: 100% !important; height: 100vh !important; }}
</style>
</head>
<body>{inner_html}</body>
</html>"""

    filename = f"{market}_{ticker}.html"
    (CHARTS_DIR / filename).write_text(full_html, encoding="utf-8")
    return filename


def ensure_chart_embed_on_page(page_id: str, chart_url: str) -> None:
    if not chart_url:
        return
    data = notion_request("GET", f"https://api.notion.com/v1/blocks/{page_id}/children?page_size=50")
    for blk in data.get("results", []):
        if blk.get("type") == "embed":
            existing_url = blk.get("embed", {}).get("url", "")
            if chart_url in existing_url:
                return
    notion_request(
        "PATCH",
        f"https://api.notion.com/v1/blocks/{page_id}/children",
        {
            "children": [
                {
                    "object": "block",
                    "type": "heading_3",
                    "heading_3": {
                        "rich_text": [{"type": "text", "text": {"content": "5Y PER / PBR Valuation Band"}}]
                    },
                },
                {
                    "object": "block",
                    "type": "embed",
                    "embed": {"url": chart_url},
                },
            ]
        },
    )


def fetch_recent_dart_filings(corp_code: str, limit: int = 3) -> list[dict]:
    bgn_de = (datetime.now(KST) - timedelta(days=180)).strftime("%Y%m%d")
    url = "https://opendart.fss.or.kr/api/list.json"
    params = {
        "crtfc_key": DART_API_KEY,
        "corp_code": corp_code.zfill(8),
        "bgn_de": bgn_de,
        "page_count": 30,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "000":
        return []

    keywords = ("사업보고서", "반기보고서", "분기보고서", "잠정", "영업실적", "단일판매", "유상증자", "자기주식", "배당", "합병", "분할")
    selected = []
    for item in data.get("list", []):
        rnm = (item.get("report_nm") or "").strip()
        if not any(k in rnm for k in keywords):
            continue
        rcept_no = item.get("rcept_no", "")
        rcept_dt = item.get("rcept_dt", "")
        date_iso = f"{rcept_dt[:4]}-{rcept_dt[4:6]}-{rcept_dt[6:8]}" if len(rcept_dt) == 8 else ""
        selected.append({
            "key": f"DART_{rcept_no}",
            "title": rnm,
            "form": "DART_정기" if any(k in rnm for k in ("사업보고서", "반기보고서", "분기보고서")) else "DART_주요",
            "date": date_iso,
            "url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}",
            "snippet": f"공시명: {rnm} / 공시일: {date_iso} / 비고: {item.get('rm', '')}",
        })
        if len(selected) >= limit:
            break
    return selected


def fetch_recent_sec_filings(cik: str, limit: int = 3) -> list[dict]:
    cik10 = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    recent = resp.json().get("filings", {}).get("recent", {})

    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accs = recent.get("accessionNumber", [])
    docs = recent.get("primaryDocument", [])
    descs = recent.get("primaryDocDescription", [])

    selected = []
    cik_int = str(int(cik10))
    for form, fdate, acc, doc, desc in zip(forms, dates, accs, docs, descs):
        if form not in ("10-K", "10-Q", "8-K", "20-F", "6-K"):
            continue
        acc_clean = acc.replace("-", "")
        doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}"
        snippet = f"Form: {form} / Date: {fdate} / Description: {desc}"
        try:
            r_doc = requests.get(doc_url, headers=SEC_HEADERS, timeout=20)
            if r_doc.status_code == 200:
                raw_txt = re.sub(r"<[^>]+>", " ", r_doc.text[:35000])
                raw_txt = re.sub(r"\s+", " ", raw_txt).strip()
                if raw_txt:
                    snippet = raw_txt[:4000]
        except Exception:
            pass

        selected.append({
            "key": f"SEC_{acc}",
            "title": f"{form} ({fdate}) {desc or ''}".strip(),
            "form": form,
            "date": fdate,
            "url": doc_url,
            "snippet": snippet,
        })
        time.sleep(0.15)
        if len(selected) >= limit:
            break
    return selected


def summarize_filing_with_gemini(
    company: str, filing: dict, latest_fin: dict | None, model_name: str | None
) -> dict:
    if not GEMINI_API_KEY or not model_name:
        return {
            "sentiment": "Neutral",
            "summary": "Gemini 모델 미확인으로 자동 요약 생략",
            "key_risk": "",
        }

    fin_ctx = ""
    if latest_fin:
        fin_ctx = (
            f"최근 실적({latest_fin['year']} {latest_fin.get('quarter_label', 'FY')}): "
            f"OPM={latest_fin.get('opm')}, ROE={latest_fin.get('roe')}, "
            f"RevYoY={latest_fin.get('rev_yoy')}, OPYoY={latest_fin.get('op_yoy')}"
        )

    prompt = (
        f"너는 기관 주식 리서치 애널리스트다. 아래 공시 정보를 한국어로 간결하고 객관적으로 요약하라.\n"
        f"기업명: {company}\n"
        f"공시유형: {filing['form']} | 날짜: {filing['date']} | 제목: {filing['title']}\n"
        f"재무 맥락: {fin_ctx}\n"
        f"원문 발췌:\n{filing['snippet']}\n\n"
        f"반드시 아래 JSON 스키마만 출력하라:\n"
        f'{{"sentiment": "Positive|Neutral|Negative", "summary": "핵심 내용 2~3문장(최대 350자)", "key_risk": "체크할 리스크 또는 확인 포인트 1~2문장(최대 250자)"}}'
    )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={GEMINI_API_KEY}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, json=body, timeout=40)
    resp.raise_for_status()
    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE)
    parsed = json.loads(txt)
    sentiment = parsed.get("sentiment", "Neutral")
    if sentiment not in ("Positive", "Neutral", "Negative"):
        sentiment = "Neutral"
    return {
        "sentiment": sentiment,
        "summary": str(parsed.get("summary", ""))[:1800],
        "key_risk": str(parsed.get("key_risk", ""))[:1800],
    }


def write_docs_index(chart_entries: list[tuple[str, str]]) -> None:
    items = "\n".join(
        f'<li><a href="charts/{fname}">{label}</a></li>'
        for label, fname in sorted(chart_entries)
    )
    html = f"""<!doctype html>
<html lang="ko">
<head><meta charset="utf-8"><title>Equity Valuation Bands</title>
<style>body{{background:#191919;color:#e5e5e5;font-family:sans-serif;padding:32px;}}a{{color:#60a5fa;}}</style>
</head>
<body>
<h2>5Y PER / PBR Valuation Band Charts</h2>
<ul>{items}</ul>
</body></html>"""
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    comp_db_id = clean_notion_id(COMPANIES_DB_ID)
    fin_db_id = clean_notion_id(FINANCIALS_DB_ID)
    fil_db_id = clean_notion_id(FILINGS_DB_ID)
    pages_base_url = get_pages_base_url()
    gemini_model = resolve_gemini_model()

    # 기존 자동화 속성 + Forward 컨센서스 속성 + 수동 추정 입력 속성 자동 보장
    # (수동 입력 속성은 스키마 생성만 수행하며, sync 시 기존 값을 절대 덮어쓰지 않음)
    ensure_db_properties(
        comp_db_id,
        {
            "PBR": {"number": {"format": "number"}},
            "ROE": {"number": {"format": "percent"}},
            "Rev_YoY": {"number": {"format": "percent"}},
            "OP_YoY": {"number": {"format": "percent"}},
            "Debt_Ratio": {"number": {"format": "percent"}},
            "Chart_URL": {"url": {}},
            # Forward 컨센서스 자동 적재 구역
            "Cons_EPS_FY1": {"number": {"format": "number"}},
            "Cons_EPS_FY2": {"number": {"format": "number"}},
            "Fwd_PER": {"number": {"format": "number"}},
            "Cons_Rev_Growth": {"number": {"format": "percent"}},
            "Cons_TP": {"number": {"format": "number"}},
            # 본인 추정 및 의사결정 수동 입력 구역 (덮어쓰기 제외)
            "Stage": {
                "select": {
                    "options": [
                        {"name": "Watchlist", "color": "gray"},
                        {"name": "Research", "color": "blue"},
                        {"name": "Ready", "color": "yellow"},
                        {"name": "Holding", "color": "green"},
                        {"name": "Pass", "color": "red"},
                    ]
                }
            },
            "Val_Method": {
                "select": {
                    "options": [
                        {"name": "Fwd PER", "color": "blue"},
                        {"name": "Fwd PBR", "color": "purple"},
                        {"name": "Manual TP", "color": "orange"},
                    ]
                }
            },
            "My_EPS_FY1": {"number": {"format": "number"}},
            "My_BPS_FY1": {"number": {"format": "number"}},
            "Target_Multiple": {"number": {"format": "number"}},
            "Manual_TP": {"number": {"format": "number"}},
        },
    )

    fin_props_meta = ensure_db_properties(
        fin_db_id,
        {
            "Ticker": {"rich_text": {}},
            "Period_Type": {
                "select": {
                    "options": [
                        {"name": "Annual", "color": "blue"},
                        {"name": "Quarterly", "color": "purple"},
                    ]
                }
            },
            "Year": {"number": {"format": "number"}},
            "Quarter": {
                "select": {
                    "options": [
                        {"name": "FY"},
                        {"name": "Q1"},
                        {"name": "Q2"},
                        {"name": "Q3"},
                        {"name": "Q4"},
                    ]
                }
            },
            "Period_End": {"date": {}},
            "Currency": {"select": {"options": [{"name": "KRW"}, {"name": "USD"}]}},
            "Revenue_B": {"number": {"format": "number"}},
            "OpIncome_B": {"number": {"format": "number"}},
            "NetIncome_B": {"number": {"format": "number"}},
            "Equity_B": {"number": {"format": "number"}},
            "OPM": {"number": {"format": "percent"}},
            "ROE": {"number": {"format": "percent"}},
            "Debt_Ratio": {"number": {"format": "percent"}},
            "Rev_YoY": {"number": {"format": "percent"}},
            "OP_YoY": {"number": {"format": "percent"}},
            "Rev_QoQ": {"number": {"format": "percent"}},
            "OP_QoQ": {"number": {"format": "percent"}},
            "EPS": {"number": {"format": "number"}},
            "BPS": {"number": {"format": "number"}},
        },
    )
    fin_title_col = find_prop_by_type(fin_props_meta, "title")
    fin_rel_col = find_prop_by_type(fin_props_meta, "relation", comp_db_id)

    fil_props_meta = ensure_db_properties(
        fil_db_id,
        {
            "Filing_Key": {"rich_text": {}},
            "Filing_Date": {"date": {}},
            "Market": {"select": {"options": [{"name": "KR"}, {"name": "US"}]}},
            "Form_Type": {"select": {}},
            "Sentiment": {
                "select": {
                    "options": [
                        {"name": "Positive", "color": "green"},
                        {"name": "Neutral", "color": "gray"},
                        {"name": "Negative", "color": "red"},
                    ]
                }
            },
            "AI_Summary": {"rich_text": {}},
            "Key_Risk": {"rich_text": {}},
            "Source_URL": {"url": {}},
        },
    )
    fil_title_col = find_prop_by_type(fil_props_meta, "title")
    fil_rel_col = find_prop_by_type(fil_props_meta, "relation", comp_db_id)

    companies = query_all_pages(comp_db_id)
    existing_fin: dict[str, dict] = {}
    for p in query_all_pages(fin_db_id):
        k = get_text(p["properties"], fin_title_col)
        if k:
            existing_fin[k] = {
                "id": p["id"],
                "has_meta": bool(get_text(p["properties"], "Period_Type")),
            }

    existing_fil = {
        get_text(p["properties"], "Filing_Key")
        for p in query_all_pages(fil_db_id)
        if get_text(p["properties"], "Filing_Key")
    }

    usdkrw = get_usdkrw_rate()
    now_kst = datetime.now(KST)
    today_kst = now_kst.strftime("%Y-%m-%d")
    cur_year = now_kst.year
    dart_map = sec_map = None
    chart_entries = []

    print(f"Sync start | Companies={len(companies)} | USD/KRW={usdkrw:.2f} | Gemini={gemini_model}")

    for page in companies:
        page_id = page["id"]
        props = page["properties"]
        name = get_text(props, "Company")
        market = get_text(props, "Market").upper()
        exchange = get_text(props, "Exchange").upper()
        ticker = get_text(props, "Ticker")
        filing_id = get_text(props, "Filing_ID")
        currency = get_text(props, "Currency").upper() or ("KRW" if market == "KR" else "USD")
        sync_status = get_text(props, "Sync_Status")

        if sync_status == "Manual" or not ticker or market not in ("KR", "US"):
            continue

        try:
            if not filing_id:
                if market == "KR":
                    if dart_map is None:
                        dart_map = load_dart_corp_map()
                    filing_id = dart_map.get(ticker.zfill(6), "")
                else:
                    if sec_map is None:
                        sec_map = load_sec_cik_map()
                    filing_id = sec_map.get(ticker.upper(), "")

            yf_symbol = to_yf_symbol(market, exchange, ticker)
            mkt = fetch_market_and_history(yf_symbol, currency)
            price = mkt["price"]
            mcap_local = mkt["market_cap"]
            if price is None:
                raise RuntimeError(f"Price unavailable for {yf_symbol}")

            raw_ann, raw_q = [], []
            if filing_id:
                if market == "KR":
                    raw_ann, raw_q = fetch_dart_history(filing_id, max_years=6)
                else:
                    raw_ann, raw_q = fetch_sec_history(filing_id, max_years=6)
                    time.sleep(0.15)

            annual_5y = enrich_annual_records(raw_ann, mkt["shares"])
            quarterly_20q = enrich_quarterly_records(raw_q, mkt["shares"])
            latest_a = annual_5y[-1] if annual_5y else None
            latest_q = quarterly_20q[-1] if quarterly_20q else None

            for r in annual_5y + quarterly_20q:
                is_q = r["period_type"] == "Quarterly"
                rec_key = f"{ticker}_{r['year']}_{r['quarter_label']}" if is_q else f"{ticker}_{r['year']}"

                if (
                    rec_key in existing_fin
                    and existing_fin[rec_key]["has_meta"]
                    and r["year"] < cur_year - 1
                ):
                    continue

                fin_payload = {
                    fin_title_col: {"title": [{"text": {"content": rec_key}}]},
                    "Ticker": rt(ticker),
                    "Period_Type": {"select": {"name": r["period_type"]}},
                    "Year": {"number": r["year"]},
                    "Quarter": {"select": {"name": r["quarter_label"]}},
                    "Period_End": {"date": {"start": r["end_date"]}},
                    "Currency": {"select": {"name": currency}},
                    "Revenue_B": {"number": round(r["revenue"] / 1e9, 2) if r["revenue"] is not None else None},
                    "OpIncome_B": {"number": round(r["op_income"] / 1e9, 2) if r["op_income"] is not None else None},
                    "NetIncome_B": {"number": round(r["net_income"] / 1e9, 2) if r["net_income"] is not None else None},
                    "Equity_B": {"number": round(r["equity"] / 1e9, 2) if r["equity"] is not None else None},
                    "OPM": {"number": r["opm"]},
                    "ROE": {"number": r["roe"]},
                    "Debt_Ratio": {"number": r["debt_ratio"]},
                    "Rev_YoY": {"number": r["rev_yoy"]},
                    "OP_YoY": {"number": r["op_yoy"]},
                    "Rev_QoQ": {"number": r["rev_qoq"]},
                    "OP_QoQ": {"number": r["op_qoq"]},
                    "EPS": {"number": round(r["eps"], 2) if r["eps"] is not None else None},
                    "BPS": {"number": round(r["bps"], 2) if r["bps"] is not None else None},
                }
                if fin_rel_col:
                    fin_payload[fin_rel_col] = {"relation": [{"id": page_id}]}

                if rec_key in existing_fin:
                    notion_request(
                        "PATCH",
                        f"https://api.notion.com/v1/pages/{existing_fin[rec_key]['id']}",
                        {"properties": fin_payload},
                    )
                    existing_fin[rec_key]["has_meta"] = True
                else:
                    created = notion_request(
                        "POST",
                        "https://api.notion.com/v1/pages",
                        {"parent": {"database_id": fin_db_id}, "properties": fin_payload},
                    )
                    existing_fin[rec_key] = {"id": created["id"], "has_meta": True}
                time.sleep(0.35)

            chart_fname = build_band_chart(
                name, market, ticker, currency, mkt["hist"], annual_5y, quarterly_20q
            )
            chart_url = f"{pages_base_url}/charts/{chart_fname}" if (chart_fname and pages_base_url) else None
            if chart_fname:
                chart_entries.append((f"{name} ({market}:{ticker})", chart_fname))
            if chart_url:
                ensure_chart_embed_on_page(page_id, chart_url)

            if filing_id:
                try:
                    filings = (
                        fetch_recent_dart_filings(filing_id, limit=3)
                        if market == "KR"
                        else fetch_recent_sec_filings(filing_id, limit=3)
                    )
                    for f in filings:
                        if f["key"] in existing_fil:
                            continue
                        try:
                            ai = summarize_filing_with_gemini(name, f, latest_q or latest_a, gemini_model)
                        except Exception as ai_err:
                            print(f"[WARN] Gemini failed for {name} {f['key']}: {ai_err}")
                            continue
                        fil_payload = {
                            fil_title_col: {"title": [{"text": {"content": f"[{ticker}] {f['title']}"[:180]}}]},
                            "Filing_Key": rt(f["key"]),
                            "Market": {"select": {"name": market}},
                            "Form_Type": {"select": {"name": f["form"]}},
                            "Sentiment": {"select": {"name": ai["sentiment"]}},
                            "AI_Summary": rt(ai["summary"]),
                            "Key_Risk": rt(ai["key_risk"]),
                            "Source_URL": {"url": f["url"]},
                        }
                        if f["date"]:
                            fil_payload["Filing_Date"] = {"date": {"start": f["date"]}}
                        if fil_rel_col:
                            fil_payload[fil_rel_col] = {"relation": [{"id": page_id}]}

                        notion_request(
                            "POST",
                            "https://api.notion.com/v1/pages",
                            {"parent": {"database_id": fil_db_id}, "properties": fil_payload},
                        )
                        existing_fil.add(f["key"])
                        time.sleep(0.5)
                except Exception as fil_err:
                    print(f"[WARN] Filings sync failed for {name}: {fil_err}")

            ttm_ni = latest_q.get("ttm_net_income") if latest_q else None
            ttm_rev = latest_q.get("ttm_revenue") if latest_q else None
            ttm_op = latest_q.get("ttm_op_income") if latest_q else None
            latest_eq = (
                latest_q.get("equity")
                if (latest_q and latest_q.get("equity"))
                else (latest_a.get("equity") if latest_a else None)
            )

            if ttm_rev and ttm_op is not None and ttm_rev > 0:
                opm = ttm_op / ttm_rev
            elif latest_a and latest_a.get("opm") is not None:
                opm = latest_a["opm"]
            else:
                opm = mkt["yf_opm"]

            if latest_q and latest_q.get("roe") is not None:
                roe = latest_q["roe"]
            elif latest_a and latest_a.get("roe") is not None:
                roe = latest_a["roe"]
            else:
                roe = mkt["yf_roe"]

            rev_yoy = (
                latest_q.get("rev_yoy")
                if (latest_q and latest_q.get("rev_yoy") is not None)
                else (latest_a.get("rev_yoy") if latest_a else None)
            )
            op_yoy = (
                latest_q.get("op_yoy")
                if (latest_q and latest_q.get("op_yoy") is not None)
                else (latest_a.get("op_yoy") if latest_a else None)
            )
            debt_ratio = (
                latest_q.get("debt_ratio")
                if (latest_q and latest_q.get("debt_ratio") is not None)
                else (latest_a.get("debt_ratio") if latest_a else None)
            )

            ni_for_per = ttm_ni if (ttm_ni and ttm_ni > 0) else (latest_a.get("net_income") if latest_a else None)
            if mcap_local and ni_for_per and ni_for_per > 0:
                per = sanitize_ratio(mcap_local / ni_for_per, 500.0)
            else:
                per = sanitize_ratio(mkt["yf_pe"], 500.0)

            if mcap_local and latest_eq and latest_eq > 0:
                pbr = sanitize_ratio(mcap_local / latest_eq, 200.0)
            else:
                pbr = sanitize_ratio(mkt["yf_pb"], 200.0)

            mcap_usd_b = None
            if mcap_local is not None:
                mcap_usd_b = round((mcap_local / usdkrw if currency == "KRW" else mcap_local) / 1e9, 2)

            price_val = round(price, 0) if currency == "KRW" else round(price, 2)

            # 자동화 구역만 갱신 (Stage, Val_Method, My_EPS_FY1, My_BPS_FY1, Target_Multiple, Manual_TP 보호)
            comp_update = {
                "Price": {"number": price_val},
                "Market_Cap_USD_B": {"number": mcap_usd_b},
                "PER": {"number": per},
                "PBR": {"number": pbr},
                "OPM": {"number": round(opm, 4) if opm is not None else None},
                "ROE": {"number": round(roe, 4) if roe is not None else None},
                "Rev_YoY": {"number": rev_yoy},
                "OP_YoY": {"number": op_yoy},
                "Debt_Ratio": {"number": debt_ratio},
                "Cons_EPS_FY1": {"number": mkt["cons_eps_fy1"]},
                "Cons_EPS_FY2": {"number": mkt["cons_eps_fy2"]},
                "Fwd_PER": {"number": mkt["fwd_per"]},
                "Cons_Rev_Growth": {"number": mkt["cons_rev_growth"]},
                "Cons_TP": {"number": mkt["cons_tp"]},
                "Last_Updated": {"date": {"start": today_kst}},
                "Sync_Status": {"select": {"name": "OK"}},
            }
            if filing_id:
                comp_update["Filing_ID"] = rt(filing_id)
            if chart_url:
                comp_update["Chart_URL"] = {"url": chart_url}

            notion_request(
                "PATCH",
                f"https://api.notion.com/v1/pages/{page_id}",
                {"properties": comp_update},
            )
            print(
                f"[OK] {name} | Annual={len(annual_5y)} | Quarterly={len(quarterly_20q)} "
                f"| PER={per} | FwdPER={mkt['fwd_per']} | ConsEPS={mkt['cons_eps_fy1']} | ConsTP={mkt['cons_tp']}"
            )
            time.sleep(0.35)

        except Exception as e:
            print(f"[ERROR] {name} ({ticker}): {e}")
            try:
                notion_request(
                    "PATCH",
                    f"https://api.notion.com/v1/pages/{page_id}",
                    {
                        "properties": {
                            "Last_Updated": {"date": {"start": today_kst}},
                            "Sync_Status": {"select": {"name": "Error"}},
                        }
                    },
                )
            except Exception as inner_e:
                print(f"[ERROR-UPDATE-FAIL] {name}: {inner_e}")

    write_docs_index(chart_entries)
    print(f"Sync done | Charts generated={len(chart_entries)}")


if __name__ == "__main__":
    main()
