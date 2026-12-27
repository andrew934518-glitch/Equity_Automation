import io
import os
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta

import requests
import yfinance as yf

NOTION_TOKEN = os.environ["NOTION_TOKEN"].strip()
COMPANIES_DB_ID = os.environ["NOTION_COMPANIES_DB_ID"].strip()
DART_API_KEY = os.environ["DART_API_KEY"].strip()
SEC_USER_AGENT = os.environ["SEC_USER_AGENT"].strip()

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
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Notion API failed after retries: {url}")


def query_all_companies(db_id: str) -> list[dict]:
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
        xml_name = zf.namelist()[0]
        root = ET.fromstring(zf.read(xml_name))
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


def fetch_dart_financials(corp_code: str) -> tuple[float | None, float | None, float | None]:
    cur_year = datetime.now(KST).year
    for year in (cur_year, cur_year - 1, cur_year - 2):
        for fs_div in ("CFS", "OFS"):
            url = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
            params = {
                "crtfc_key": DART_API_KEY,
                "corp_code": corp_code.zfill(8),
                "bsns_year": str(year),
                "reprt_code": "11011",
                "fs_div": fs_div,
            }
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "000":
                continue

            rev = op_inc = net_parent = net_total = None
            for row in data.get("list", []):
                if row.get("sj_div") not in ("IS", "CIS"):
                    continue
                aid = (row.get("account_id") or "").strip()
                anm = (row.get("account_nm") or "").replace(" ", "").strip()
                amt = parse_amount(row.get("thstrm_amount"))
                if amt is None:
                    continue

                if rev is None and (
                    aid in ("ifrs-full_Revenue", "ifrs_Revenue")
                    or anm in ("매출액", "영업수익", "수익(매출액)")
                ):
                    rev = amt
                elif op_inc is None and (
                    aid == "dart_OperatingIncomeLoss"
                    or anm in ("영업이익", "영업이익(손실)")
                ):
                    op_inc = amt
                elif net_parent is None and (
                    aid in (
                        "ifrs-full_ProfitLossAttributableToOwnersOfParent",
                        "ifrs_ProfitLossAttributableToOwnersOfParent",
                    )
                    or ("지배기업" in anm and "순이익" in anm)
                ):
                    net_parent = amt
                elif net_total is None and (
                    aid in ("ifrs-full_ProfitLoss", "ifrs_ProfitLoss")
                    or anm in ("당기순이익", "당기순이익(손실)")
                ):
                    net_total = amt

            net_inc = net_parent if net_parent is not None else net_total
            if rev is not None and op_inc is not None:
                return rev, op_inc, net_inc
    return None, None, None


def extract_latest_sec_annual(facts: dict, concepts: list[str]) -> float | None:
    candidates = []
    for taxonomy in ("us-gaap", "ifrs-full"):
        tax_dict = facts.get(taxonomy, {})
        for concept in concepts:
            units = tax_dict.get(concept, {}).get("units", {}).get("USD", [])
            for item in units:
                if item.get("form") not in ("10-K", "10-K/A", "20-F", "20-F/A"):
                    continue
                val = item.get("val")
                end = item.get("end")
                start = item.get("start")
                filed = item.get("filed", "")
                if val is None or not end:
                    continue
                if start:
                    try:
                        days = (
                            datetime.strptime(end, "%Y-%m-%d")
                            - datetime.strptime(start, "%Y-%m-%d")
                        ).days
                        if days < 330:
                            continue
                    except ValueError:
                        continue
                candidates.append((end, filed, float(val)))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def fetch_sec_financials(cik: str) -> tuple[float | None, float | None, float | None]:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    facts = resp.json().get("facts", {})

    rev = extract_latest_sec_annual(
        facts,
        [
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "Revenue",
        ],
    )
    op_inc = extract_latest_sec_annual(
        facts,
        ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    )
    net_inc = extract_latest_sec_annual(
        facts,
        ["NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss"],
    )
    return rev, op_inc, net_inc


def to_yf_symbol(market: str, exchange: str, ticker: str) -> str:
    if market == "KR":
        suffix = ".KQ" if exchange.upper() == "KOSDAQ" else ".KS"
        return f"{ticker.zfill(6)}{suffix}"
    return ticker.upper().replace(".", "-")


def fetch_market_data(symbol: str) -> tuple[float | None, float | None, float | None, float | None]:
    t = yf.Ticker(symbol)
    price = market_cap = yf_pe = yf_opm = None
    try:
        fi = t.fast_info
        price = fi.get("lastPrice") or fi.get("previousClose")
        market_cap = fi.get("marketCap")
    except Exception:
        pass

    try:
        info = t.info or {}
        if price is None:
            price = info.get("currentPrice") or info.get("regularMarketPrice")
        if market_cap is None:
            market_cap = info.get("marketCap")
        yf_pe = info.get("trailingPE")
        yf_opm = info.get("operatingMargins")
    except Exception:
        pass

    if price is None:
        hist = t.history(period="5d")
        if not hist.empty:
            price = float(hist["Close"].dropna().iloc[-1])

    return (
        float(price) if price is not None else None,
        float(market_cap) if market_cap is not None else None,
        float(yf_pe) if yf_pe is not None else None,
        float(yf_opm) if yf_opm is not None else None,
    )


def sanitize_per(per: float | None) -> float | None:
    if per is None or per <= 0 or per > 500:
        return None
    return round(per, 2)


def main() -> None:
    db_id = clean_notion_id(COMPANIES_DB_ID)
    pages = query_all_companies(db_id)
    usdkrw = get_usdkrw_rate()
    today_kst = datetime.now(KST).strftime("%Y-%m-%d")

    dart_map: dict[str, str] | None = None
    sec_map: dict[str, str] | None = None

    print(f"Found {len(pages)} rows | USD/KRW={usdkrw:.2f}")

    for page in pages:
        page_id = page["id"]
        props = page["properties"]
        name = get_text(props, "Company")
        market = get_text(props, "Market").upper()
        exchange = get_text(props, "Exchange").upper()
        ticker = get_text(props, "Ticker")
        filing_id = get_text(props, "Filing_ID")
        currency = get_text(props, "Currency").upper()
        sync_status = get_text(props, "Sync_Status")

        if sync_status == "Manual" or not ticker or market not in ("KR", "US"):
            print(f"[SKIP] {name or page_id} (status={sync_status}, market={market}, ticker={ticker})")
            continue

        try:
            if not filing_id:
                if market == "KR":
                    if dart_map is None:
                        dart_map = load_dart_corp_map()
                    filing_id = dart_map.get(ticker.zfill(6), "")
                elif market == "US":
                    if sec_map is None:
                        sec_map = load_sec_cik_map()
                    filing_id = sec_map.get(ticker.upper(), "")

            yf_symbol = to_yf_symbol(market, exchange, ticker)
            price, mcap_local, yf_pe, yf_opm = fetch_market_data(yf_symbol)
            if price is None:
                raise RuntimeError(f"Price not found for {yf_symbol}")

            rev = op_inc = net_inc = None
            if filing_id:
                if market == "KR":
                    rev, op_inc, net_inc = fetch_dart_financials(filing_id)
                elif market == "US":
                    rev, op_inc, net_inc = fetch_sec_financials(filing_id)
                    time.sleep(0.2)

            opm = (op_inc / rev) if (rev and op_inc is not None and rev > 0) else yf_opm
            if mcap_local and net_inc and net_inc > 0:
                per = sanitize_per(mcap_local / net_inc)
            else:
                per = sanitize_per(yf_pe)

            mcap_usd_b = None
            if mcap_local is not None:
                is_krw = (currency == "KRW") or (not currency and market == "KR")
                mcap_usd_b = round((mcap_local / usdkrw if is_krw else mcap_local) / 1e9, 2)

            price_val = round(price, 0) if (currency == "KRW" or market == "KR") else round(price, 2)
            opm_val = round(opm, 4) if opm is not None else None

            update_props = {
                "Price": {"number": price_val},
                "Market_Cap_USD_B": {"number": mcap_usd_b},
                "PER": {"number": per},
                "OPM": {"number": opm_val},
                "Last_Updated": {"date": {"start": today_kst}},
                "Sync_Status": {"select": {"name": "OK"}},
            }
            if filing_id:
                update_props["Filing_ID"] = {
                    "rich_text": [{"text": {"content": filing_id}}]
                }

            notion_request(
                "PATCH",
                f"https://api.notion.com/v1/pages/{page_id}",
                {"properties": update_props},
            )
            print(
                f"[OK] {name} ({yf_symbol}) | Price={price_val} | MCap($B)={mcap_usd_b} | PER={per} | OPM={opm_val}"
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


if __name__ == "__main__":
    main()
