import argparse
import io
import os
import re
import shutil
import time
import warnings
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta, date
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore", category=DeprecationWarning)

DART_API_KEY = os.environ.get("DART_API_KEY", "").strip()
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "EquityResearch/1.0 (contact@example.com)").strip()
KST = timezone(timedelta(hours=9))

TEMPLATE_PATH = Path("templates/기업분석_모델_템플릿.xlsx")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        if isinstance(val, str):
            s = val.replace(",", "").replace("%", "").strip()
            if s in ("", "-", "N/A", "nan", "None"):
                return None
            val = float(s)
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def to_yf_symbol(market: str, exchange: str, ticker: str) -> str:
    if market == "KR":
        code = ticker.zfill(6)
        if exchange.upper() == "KOSDAQ":
            return f"{code}.KQ"
        return f"{code}.KS"
    return ticker.upper().replace(".", "-")


def resolve_kr_yf_symbol(ticker: str, exchange: str) -> tuple[str, str]:
    code = ticker.zfill(6)
    if exchange.upper() in ("KOSPI", "KOSDAQ"):
        return to_yf_symbol("KR", exchange, code), exchange.upper()
    for ex, suf in (("KOSPI", ".KS"), ("KOSDAQ", ".KQ")):
        sym = f"{code}{suf}"
        try:
            hist = yf.Ticker(sym).history(period="5d")
            if not hist.empty:
                return sym, ex
        except Exception:
            continue
    return f"{code}.KS", "KOSPI"


def load_dart_corp_info(ticker: str) -> tuple[str, str]:
    if not DART_API_KEY:
        return "", ""
    url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={DART_API_KEY}"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    code6 = ticker.zfill(6)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        root = ET.fromstring(zf.read(zf.namelist()[0]))
        for item in root.findall("list"):
            if (item.findtext("stock_code") or "").strip() == code6:
                return (
                    (item.findtext("corp_code") or "").strip(),
                    (item.findtext("corp_name") or "").strip(),
                )
    return "", ""


def fetch_dart_annual_detail(corp_code: str, year: int) -> dict | None:
    if not DART_API_KEY or not corp_code:
        return None
    for fs_div in ("CFS", "OFS"):
        url = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
        params = {
            "crtfc_key": DART_API_KEY,
            "corp_code": corp_code.zfill(8),
            "bsns_year": str(year),
            "reprt_code": "11011",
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

        rows = data.get("list", [])
        if not rows:
            continue

        def pick(sj_list, ids, exact_nms, contains_nms=()):
            for r in rows:
                if r.get("sj_div") not in sj_list:
                    continue
                aid = (r.get("account_id") or "").strip()
                if aid and aid in ids:
                    v = safe_float(r.get("thstrm_amount"))
                    if v is not None:
                        return v
            for r in rows:
                if r.get("sj_div") not in sj_list:
                    continue
                anm = (r.get("account_nm") or "").replace(" ", "").strip()
                if anm in exact_nms:
                    v = safe_float(r.get("thstrm_amount"))
                    if v is not None:
                        return v
            if contains_nms:
                for r in rows:
                    if r.get("sj_div") not in sj_list:
                        continue
                    anm = (r.get("account_nm") or "").replace(" ", "").strip()
                    if any(k in anm for k in contains_nms):
                        v = safe_float(r.get("thstrm_amount"))
                        if v is not None:
                            return v
            return None

        is_sj, bs_sj, cf_sj = ("IS", "CIS"), ("BS",), ("CF",)

        rev = pick(is_sj, ("ifrs-full_Revenue", "ifrs_Revenue"), ("매출액", "영업수익", "수익(매출액)"))
        cogs = pick(is_sj, ("ifrs-full_CostOfSales", "ifrs_CostOfSales"), ("매출원가", "영업비용"))
        op = pick(is_sj, ("dart_OperatingIncomeLoss",), ("영업이익", "영업이익(손실)"))
        sga = pick(is_sj, ("dart_TotalSellingGeneralAdministrativeExpenses",), ("판매비와관리비", "판매비및관리비"))
        if sga is None and rev is not None and cogs is not None and op is not None:
            sga = rev - cogs - op
        elif cogs is None and rev is not None and op is not None:
            cogs = rev - op - (sga or 0.0)
        if rev is None and op is None:
            continue

        fin_inc = pick(is_sj, ("ifrs-full_FinanceIncome", "ifrs_FinanceIncome"), ("금융수익", "금융이익")) or 0.0
        fin_cost = pick(is_sj, ("ifrs-full_FinanceCosts", "ifrs_FinanceCosts"), ("금융비용", "금융원가")) or 0.0
        oth_inc = pick(is_sj, ("dart_OtherGains", "ifrs-full_OtherIncome"), ("기타수익", "기타영업외수익", "기타이익")) or 0.0
        oth_exp = pick(is_sj, ("dart_OtherLosses", "ifrs-full_OtherExpenseByFunction"), ("기타비용", "기타영업외비용", "기타손실")) or 0.0
        eq_inc = pick(
            is_sj,
            ("ifrs-full_ShareOfProfitLossOfAssociatesAndJointVenturesAccountedForUsingEquityMethod",),
            ("지분법손익", "관계기업투자손익", "종속기업,공동지배기업및관계기업관련손익"),
            ("지분법", "관계기업"),
        ) or 0.0
        ebt = pick(is_sj, ("ifrs-full_ProfitLossBeforeTax", "ifrs_ProfitLossBeforeTax"), ("법인세비용차감전순이익", "법인세비용차감전계속사업이익", "법인세차감전순이익"))
        tax = pick(is_sj, ("ifrs-full_IncomeTaxExpenseContinuingOperations", "ifrs_IncomeTaxExpenseContinuingOperations"), ("법인세비용", "법인세비용(수익)")) or 0.0
        ni_total = pick(is_sj, ("ifrs-full_ProfitLoss", "ifrs_ProfitLoss"), ("당기순이익", "당기순이익(손실)", "연결당기순이익"))
        ni_parent = pick(
            is_sj,
            ("ifrs-full_ProfitLossAttributableToOwnersOfParent", "ifrs_ProfitLossAttributableToOwnersOfParent"),
            ("지배기업소유주지분", "지배기업의소유주에게귀속되는당기순이익"),
            ("지배기업",),
        )
        ni_nci = pick(
            is_sj,
            ("ifrs-full_ProfitLossAttributableToNoncontrollingInterests", "ifrs_ProfitLossAttributableToNoncontrollingInterests"),
            ("비지배지분", "비지배지분에귀속되는당기순이익"),
            ("비지배",),
        )
        if ni_nci is None and ni_total is not None and ni_parent is not None:
            ni_nci = ni_total - ni_parent
        ni_nci = ni_nci or 0.0

        oth_non_op = oth_inc - oth_exp
        if ebt is not None and op is not None:
            oth_non_op = ebt - (op + fin_inc - fin_cost + eq_inc)

        assets = pick(bs_sj, ("ifrs-full_Assets", "ifrs_Assets"), ("자산총계",)) or 0.0
        cur_assets = pick(bs_sj, ("ifrs-full_CurrentAssets", "ifrs_CurrentAssets"), ("유동자산",)) or 0.0
        noncur_assets = pick(bs_sj, ("ifrs-full_NoncurrentAssets", "ifrs_NoncurrentAssets"), ("비유동자산",))
        if noncur_assets is None:
            noncur_assets = max(0.0, assets - cur_assets)

        cash = pick(bs_sj, ("ifrs-full_CashAndCashEquivalents", "ifrs_CashAndCashEquivalents"), ("현금및현금성자산",)) or 0.0
        st_fin = pick(bs_sj, ("dart_ShortTermDepositsNotClassifiedAsCashEquivalents",), ("단기금융상품", "단기금융자산"), ("단기금융",)) or 0.0
        ar = pick(
            bs_sj,
            ("ifrs-full_TradeAndOtherCurrentReceivables", "dart_ShortTermTradeReceivable"),
            ("매출채권", "매출채권및기타채권", "매출채권및기타유동채권"),
            ("매출채권",),
        ) or 0.0
        inv = pick(bs_sj, ("ifrs-full_Inventories", "ifrs_Inventories"), ("재고자산",)) or 0.0
        other_ca = cur_assets - (cash + st_fin + ar + inv)

        ppe = pick(bs_sj, ("ifrs-full_PropertyPlantAndEquipment", "ifrs_PropertyPlantAndEquipment"), ("유형자산",)) or 0.0
        intang = pick(bs_sj, ("ifrs-full_IntangibleAssetsOtherThanGoodwill", "ifrs-full_IntangibleAssetsAndGoodwill"), ("무형자산",)) or 0.0
        inv_assets = pick(
            bs_sj,
            ("ifrs-full_InvestmentsInSubsidiariesJointVenturesAndAssociates", "ifrs-full_InvestmentsInAssociates"),
            ("관계기업투자", "관계기업및공동기업투자", "투자자산"),
            ("관계기업",),
        ) or 0.0
        other_nca = noncur_assets - (ppe + intang + inv_assets)

        liab = pick(bs_sj, ("ifrs-full_Liabilities", "ifrs_Liabilities"), ("부채총계",)) or 0.0
        cur_liab = pick(bs_sj, ("ifrs-full_CurrentLiabilities", "ifrs_CurrentLiabilities"), ("유동부채",)) or 0.0
        noncur_liab = pick(bs_sj, ("ifrs-full_NoncurrentLiabilities", "ifrs_NoncurrentLiabilities"), ("비유동부채",))
        if noncur_liab is None:
            noncur_liab = max(0.0, liab - cur_liab)

        st_debt = pick(bs_sj, ("ifrs-full_ShorttermBorrowings", "dart_ShortTermBorrowings"), ("단기차입금",)) or 0.0
        curr_ltd = pick(bs_sj, ("ifrs-full_CurrentPortionOfLongtermBorrowings",), ("유동성장기부채", "유동성장기차입금"), ("유동성장기",)) or 0.0
        ap = pick(
            bs_sj,
            ("ifrs-full_TradeAndOtherCurrentPayables", "dart_ShortTermTradePayables"),
            ("매입채무", "매입채무및기타채무", "매입채무및기타유동채무"),
            ("매입채무",),
        ) or 0.0
        other_cl = cur_liab - (st_debt + curr_ltd + ap)

        bonds = pick(bs_sj, ("dart_BondsIssued",), ("사채", "비유동사채")) or 0.0
        lt_debt = pick(bs_sj, ("ifrs-full_LongtermBorrowings", "dart_LongTermBorrowingsGross"), ("장기차입금", "비유동차입금")) or 0.0
        other_ncl = noncur_liab - (bonds + lt_debt)

        eq_total = pick(bs_sj, ("ifrs-full_Equity", "ifrs_Equity"), ("자본총계",))
        if eq_total is None:
            eq_total = assets - liab
        eq_parent = pick(
            bs_sj,
            ("ifrs-full_EquityAttributableToOwnersOfParent", "ifrs_EquityAttributableToOwnersOfParent"),
            ("지배기업소유주지분", "지배기업의소유주에게귀속되는자본"),
            ("지배기업",),
        )
        eq_nci = pick(bs_sj, ("ifrs-full_NoncontrollingInterests", "ifrs_NoncontrollingInterests"), ("비지배지분", "비지배주주지분"))
        if eq_parent is None:
            eq_parent = eq_total - (eq_nci or 0.0)
        if eq_nci is None:
            eq_nci = eq_total - eq_parent

        cap_stock = pick(bs_sj, ("ifrs-full_IssuedCapital", "ifrs_IssuedCapital"), ("자본금",)) or 0.0
        cap_surp = pick(bs_sj, ("ifrs-full_SharePremium", "dart_CapitalSurplus"), ("자본잉여금", "주식발행초과금")) or 0.0
        ret_earn = pick(bs_sj, ("ifrs-full_RetainedEarnings", "ifrs_RetainedEarnings"), ("이익잉여금", "결손금", "이익잉여금(결손금)")) or 0.0
        other_eq = eq_parent - (cap_stock + cap_surp + ret_earn)

        # 대차일치(Check=0) 자동 보정
        calc_a = cash + st_fin + ar + inv + other_ca + ppe + intang + inv_assets + other_nca
        calc_le = st_debt + curr_ltd + ap + other_cl + bonds + lt_debt + other_ncl + cap_stock + cap_surp + ret_earn + other_eq + eq_nci
        other_ca -= (calc_a - calc_le)

        ocf = pick(cf_sj, ("ifrs-full_CashFlowsFromUsedInOperatingActivities",), ("영업활동현금흐름", "영업활동으로인한현금흐름")) or 0.0
        icf = pick(cf_sj, ("ifrs-full_CashFlowsFromUsedInInvestingActivities",), ("투자활동현금흐름", "투자활동으로인한현금흐름")) or 0.0
        fcf = pick(cf_sj, ("ifrs-full_CashFlowsFromUsedInFinancingActivities",), ("재무활동현금흐름", "재무활동으로인한현금흐름")) or 0.0
        dep_ppe = abs(pick(cf_sj, ("dart_DepreciationExpense", "ifrs-full_DepreciationExpense"), ("감가상각비", "유형자산감가상각비"), ("감가상각비",)) or 0.0)
        amort_int = abs(pick(cf_sj, ("dart_AmortisationExpense", "ifrs-full_AmortisationExpense"), ("무형자산상각비", "기타무형자산상각비"), ("무형자산상각",)) or 0.0)
        capex_ppe = abs(pick(cf_sj, ("ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",), ("유형자산의취득", "유형자산의증가"), ("유형자산의취득", "유형자산취득")) or 0.0)
        capex_int = abs(pick(cf_sj, ("ifrs-full_PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities",), ("무형자산의취득", "무형자산의증가"), ("무형자산의취득", "무형자산취득")) or 0.0)

        return {
            "year": year,
            "revenue": rev or 0.0, "cogs": cogs or 0.0, "sga": sga or 0.0,
            "fin_inc": fin_inc, "fin_cost": fin_cost, "oth_non_op": oth_non_op,
            "eq_inc": eq_inc, "tax": tax, "ni_nci": ni_nci,
            "dep_ppe": dep_ppe, "amort_int": amort_int,
            "cash": cash, "st_fin": st_fin, "ar": ar, "inv": inv, "other_ca": other_ca,
            "ppe": ppe, "intang": intang, "inv_assets": inv_assets, "other_nca": other_nca,
            "st_debt": st_debt, "curr_ltd": curr_ltd, "ap": ap, "other_cl": other_cl,
            "bonds": bonds, "lt_debt": lt_debt, "other_ncl": other_ncl,
            "cap_stock": cap_stock, "cap_surp": cap_surp, "ret_earn": ret_earn,
            "other_eq": other_eq, "eq_nci": eq_nci,
            "ocf": ocf, "capex_ppe": capex_ppe, "capex_int": capex_int, "icf": icf, "fcf": fcf,
        }
    return None


def fetch_yf_annual_details(ticker_obj: yf.Ticker) -> dict[int, dict]:
    fin = ticker_obj.income_stmt
    bs = ticker_obj.balance_sheet
    cf = ticker_obj.cashflow
    if fin is None or fin.empty:
        return {}

    def get_val(df, col, keys):
        if df is None or df.empty or col not in df.columns:
            return None
        idx_map = {str(k).strip().lower(): k for k in df.index}
        for k in keys:
            rk = idx_map.get(k.lower())
            if rk is not None:
                v = safe_float(df.loc[rk, col])
                if v is not None:
                    return v
        return None

    out = {}
    for col in sorted(fin.columns):
        yr = pd.to_datetime(col).year
        bs_col = next((c for c in (bs.columns if bs is not None else []) if pd.to_datetime(c).year == yr), None)
        cf_col = next((c for c in (cf.columns if cf is not None else []) if pd.to_datetime(c).year == yr), None)

        rev = get_val(fin, col, ("Total Revenue", "Operating Revenue")) or 0.0
        cogs = get_val(fin, col, ("Cost Of Revenue", "Reconciled Cost Of Revenue")) or 0.0
        op = get_val(fin, col, ("Operating Income", "Total Operating Income As Reported"))
        sga = get_val(fin, col, ("Operating Expense", "Selling General And Administration"))
        if op is None:
            op = rev - cogs - (sga or 0.0)
        if sga is None:
            sga = rev - cogs - op

        fin_inc = get_val(fin, col, ("Interest Income", "Interest Income Non Operating")) or 0.0
        fin_cost = abs(get_val(fin, col, ("Interest Expense", "Interest Expense Non Operating")) or 0.0)
        ebt = get_val(fin, col, ("Pretax Income",))
        tax = get_val(fin, col, ("Tax Provision",)) or 0.0
        ni_total = get_val(fin, col, ("Net Income Including Noncontrolling Interests", "Net Income")) or 0.0
        ni_parent = get_val(fin, col, ("Net Income Common Stockholders", "Net Income"))
        ni_nci = get_val(fin, col, ("Minority Interests",))
        if ni_nci is None and ni_parent is not None:
            ni_nci = ni_total - ni_parent
        ni_nci = ni_nci or 0.0
        oth_non_op = (ebt - (op + fin_inc - fin_cost)) if ebt is not None else 0.0

        assets = get_val(bs, bs_col, ("Total Assets",)) or 0.0
        cur_assets = get_val(bs, bs_col, ("Current Assets",)) or 0.0
        noncur_assets = get_val(bs, bs_col, ("Total Non Current Assets",))
        if noncur_assets is None:
            noncur_assets = max(0.0, assets - cur_assets)

        cash = get_val(bs, bs_col, ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")) or 0.0
        st_fin = get_val(bs, bs_col, ("Other Short Term Investments",)) or 0.0
        ar = get_val(bs, bs_col, ("Accounts Receivable", "Receivables")) or 0.0
        inv = get_val(bs, bs_col, ("Inventory",)) or 0.0
        other_ca = cur_assets - (cash + st_fin + ar + inv)

        ppe = get_val(bs, bs_col, ("Net PPE", "Properties")) or 0.0
        intang = get_val(bs, bs_col, ("Goodwill And Other Intangible Assets", "Other Intangible Assets")) or 0.0
        inv_assets = get_val(bs, bs_col, ("Investments And Advances", "Long Term Equity Investment")) or 0.0
        other_nca = noncur_assets - (ppe + intang + inv_assets)

        liab = get_val(bs, bs_col, ("Total Liabilities Net Minority Interest", "Total Liabilities")) or 0.0
        cur_liab = get_val(bs, bs_col, ("Current Liabilities",)) or 0.0
        noncur_liab = get_val(bs, bs_col, ("Total Non Current Liabilities Net Minority Interest",))
        if noncur_liab is None:
            noncur_liab = max(0.0, liab - cur_liab)

        st_debt = get_val(bs, bs_col, ("Current Debt", "Current Debt And Capital Lease Obligation")) or 0.0
        curr_ltd = 0.0
        ap = get_val(bs, bs_col, ("Accounts Payable", "Payables And Accrued Expenses")) or 0.0
        other_cl = cur_liab - (st_debt + curr_ltd + ap)

        bonds = 0.0
        lt_debt = get_val(bs, bs_col, ("Long Term Debt", "Long Term Debt And Capital Lease Obligation")) or 0.0
        other_ncl = noncur_liab - (bonds + lt_debt)

        eq_total = get_val(bs, bs_col, ("Total Equity Gross Minority Interest", "Stockholders Equity"))
        if eq_total is None:
            eq_total = assets - liab
        eq_parent = get_val(bs, bs_col, ("Stockholders Equity", "Common Stock Equity")) or eq_total
        eq_nci = eq_total - eq_parent

        cap_stock = get_val(bs, bs_col, ("Common Stock", "Capital Stock")) or 0.0
        cap_surp = get_val(bs, bs_col, ("Additional Paid In Capital",)) or 0.0
        ret_earn = get_val(bs, bs_col, ("Retained Earnings",)) or 0.0
        other_eq = eq_parent - (cap_stock + cap_surp + ret_earn)

        calc_a = cash + st_fin + ar + inv + other_ca + ppe + intang + inv_assets + other_nca
        calc_le = st_debt + curr_ltd + ap + other_cl + bonds + lt_debt + other_ncl + cap_stock + cap_surp + ret_earn + other_eq + eq_nci
        other_ca -= (calc_a - calc_le)

        ocf = get_val(cf, cf_col, ("Operating Cash Flow",)) or 0.0
        icf = get_val(cf, cf_col, ("Investing Cash Flow",)) or 0.0
        fcf = get_val(cf, cf_col, ("Financing Cash Flow",)) or 0.0
        dep_total = abs(get_val(cf, cf_col, ("Depreciation And Amortization", "Depreciation Amortization Depletion")) or 0.0)
        capex_ppe = abs(get_val(cf, cf_col, ("Capital Expenditure", "Purchase Of PPE")) or 0.0)

        out[yr] = {
            "year": yr,
            "revenue": rev, "cogs": cogs, "sga": sga,
            "fin_inc": fin_inc, "fin_cost": fin_cost, "oth_non_op": oth_non_op,
            "eq_inc": 0.0, "tax": tax, "ni_nci": ni_nci,
            "dep_ppe": dep_total, "amort_int": 0.0,
            "cash": cash, "st_fin": st_fin, "ar": ar, "inv": inv, "other_ca": other_ca,
            "ppe": ppe, "intang": intang, "inv_assets": inv_assets, "other_nca": other_nca,
            "st_debt": st_debt, "curr_ltd": curr_ltd, "ap": ap, "other_cl": other_cl,
            "bonds": bonds, "lt_debt": lt_debt, "other_ncl": other_ncl,
            "cap_stock": cap_stock, "cap_surp": cap_surp, "ret_earn": ret_earn,
            "other_eq": other_eq, "eq_nci": eq_nci,
            "ocf": ocf, "capex_ppe": capex_ppe, "capex_int": 0.0, "icf": icf, "fcf": fcf,
        }
    return out


def fetch_naver_kr_consensus(ticker: str) -> dict:
    code6 = ticker.zfill(6)
    url = f"https://finance.naver.com/item/main.naver?code={code6}"
    result = {"target_price": None, "by_year": {}}
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        tp_tbl = soup.select_one("table.rwidth")
        if tp_tbl:
            for tr in tp_tbl.select("tr"):
                th = tr.find("th")
                if th and "목표주가" in th.get_text():
                    em = tr.find("em")
                    if em:
                        result["target_price"] = safe_float(em.get_text())

        tbl = soup.select_one("div.section.cop_analysis table")
        if not tbl:
            return result
        thead_rows = tbl.select("thead tr")
        if len(thead_rows) < 2:
            return result
        col_labels = [th.get_text(" ", strip=True) for th in thead_rows[1].select("th")]
        annual_col_years = {}
        for idx, lbl in enumerate(col_labels[:4]):
            m = re.search(r"(20\d{2})\.", lbl)
            if m:
                annual_col_years[idx] = int(m.group(1))

        row_map = {
            "매출액": "rev", "영업이익": "op", "당기순이익": "ni",
            "EPS": "eps", "BPS": "bps", "주당배당금": "dps",
        }
        for tr in tbl.select("tbody tr"):
            th = tr.find("th")
            if not th:
                continue
            label = th.get_text(" ", strip=True)
            key = next((v for k, v in row_map.items() if k in label), None)
            if not key:
                continue
            tds = tr.select("td")
            for idx, yr in annual_col_years.items():
                if idx < len(tds):
                    val = safe_float(tds[idx].get_text(strip=True))
                    if val is not None:
                        result["by_year"].setdefault(yr, {})[key] = val
    except Exception as e:
        print(f"[WARN] Naver consensus parse skipped for {code6}: {e}")
    return result


def extract_df_cell(df, row_key: str, col_key: str) -> float | None:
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


def update_year_headers(wb: openpyxl.Workbook, hist_years: list[int], est_years: list[int]) -> None:
    all7 = hist_years + est_years
    dcf5 = [est_years[0] + i for i in range(5)]

    ws_in = wb["실적입력"]
    for j, y in enumerate(est_years, 7): ws_in.cell(5, j, y)
    for j, y in enumerate(hist_years, 7): ws_in.cell(15, j, y)
    for j, y in enumerate(hist_years, 3): ws_in.cell(23, j, y)

    for sname in ("재무제표", "손익", "대차", "현금"):
        ws = wb[sname]
        for j, y in enumerate(all7, 3): ws.cell(4, j, y)

    ws_op = wb["OP"]
    for row_hdr in (5, 14, 26):
        for j, y in enumerate(all7, 3): ws_op.cell(row_hdr, j, y)

    ws_val = wb["밸류에이션"]
    for j, y in enumerate(hist_years, 2): ws_val.cell(5, j, y)
    for j, y in enumerate(dcf5, 2): ws_val.cell(42, j, y)
    ws_val.cell(6, 8, f"FY1 ({est_years[0]}E) 비중")
    ws_val.cell(7, 8, f"FY2 ({est_years[1]}E) 비중")
    ws_val.cell(18, 1, f"  {est_years[0]}E EPS")
    ws_val.cell(19, 1, f"  {est_years[1]}E EPS")
    ws_val.cell(25, 1, f"  {est_years[0]}E BPS")
    ws_val.cell(26, 1, f"  {est_years[1]}E BPS")
    ws_val.cell(25, 4, f"  {est_years[0]}E ROE (%)")
    ws_val.cell(26, 4, f"  {est_years[1]}E ROE (%)")

    ws_sn = wb["스냅샷"]
    y1, y2, y3 = [str(y)[-2:] for y in est_years]
    comp_hdrs = [
        "항목", f"{y1}E 추정", f"{y1}E 컨센", f"{y1}E 괴리",
        f"{y2}E 추정", f"{y2}E 컨센", f"{y2}E 괴리",
        f"{y3}E 추정", f"{y3}E 컨센", f"{y3}E 괴리",
    ]
    for j, h in enumerate(comp_hdrs, 1):
        ws_sn.cell(20, j, h)


def initialize_new_model_assumptions(wb: openpyxl.Workbook, latest: dict, cons_rev_g: float | None, latest_dps: float) -> None:
    ws_op = wb["OP"]
    ws_op.cell(15, 1, "사업부 1 (전사 합계 — 사업부 분할 전)")
    ws_op.cell(16, 1, "사업부 2 (직접 입력)")
    ws_op.cell(17, 1, "사업부 3 (직접 입력)")
    ws_op.cell(18, 1, "사업부 4 (직접 입력)")

    for col_idx in range(3, 7):
        col = get_column_letter(col_idx)
        ws_op.cell(15, col_idx, f"=실적입력!{col}24")
        for r_zero in (16, 17, 18):
            ws_op.cell(r_zero, col_idx, 0)

    rev = latest.get("revenue") or 1.0
    cogs = latest.get("cogs") or 0.0
    sga = latest.get("sga") or 0.0
    op = rev - cogs - sga
    gpm = max(0.05, min(0.95, (rev - cogs) / rev)) if rev > 0 else 0.30
    opm = max(-0.50, min(0.80, op / rev)) if rev > 0 else 0.15
    g_def = cons_rev_g if (cons_rev_g is not None and -0.5 < cons_rev_g < 1.5) else 0.10

    for col_idx in range(7, 10):
        ws_op.cell(21, col_idx, round(g_def, 4))
        ws_op.cell(33, col_idx, round(opm, 4))
        for r_g in (22, 23, 24): ws_op.cell(r_g, col_idx, 0.0)
        for r_m in (34, 35, 36): ws_op.cell(r_m, col_idx, 0.0)

    ws_is = wb["손익"]
    scale = 1e8
    for col_idx in range(7, 10):
        ws_is.cell(40, col_idx, round(gpm, 4))
        ws_is.cell(41, col_idx, round((latest.get("fin_inc") or 0.0) / scale, 1))
        ws_is.cell(42, col_idx, round((latest.get("fin_cost") or 0.0) / scale, 1))
        ws_is.cell(43, col_idx, 0.0)
        ws_is.cell(44, col_idx, round((latest.get("eq_inc") or 0.0) / scale, 1))
        ws_is.cell(45, col_idx, 0.22)
        ws_is.cell(46, col_idx, 0.0)
        ws_is.cell(47, col_idx, round(latest_dps, 2))

    ws_bs = wb["대차"]
    dso = max(5.0, min(180.0, (latest.get("ar", 0.0) / rev) * 365)) if rev > 0 else 45.0
    dio = max(0.0, min(180.0, (latest.get("inv", 0.0) / rev) * 365)) if rev > 0 else 25.0
    dpo = max(5.0, min(180.0, (latest.get("ap", 0.0) / rev) * 365)) if rev > 0 else 35.0
    ppe = latest.get("ppe") or 0.0
    dep = latest.get("dep_ppe") or 0.0
    dep_rate = max(0.03, min(0.35, dep / ppe)) if ppe > 0 else 0.12
    capex = (latest.get("capex_ppe") or dep) / scale
    capex_int = (latest.get("capex_int") or 0.0) / scale
    amort_int = (latest.get("amort_int") or 0.0) / scale

    for col_idx in range(7, 10):
        ws_bs.cell(42, col_idx, round(dso, 1))
        ws_bs.cell(43, col_idx, round(dio, 1))
        ws_bs.cell(44, col_idx, round(dpo, 1))
        ws_bs.cell(47, col_idx, round(capex, 1))
        ws_bs.cell(48, col_idx, round(dep_rate, 4))
        ws_bs.cell(50, col_idx, round(capex_int, 1))
        ws_bs.cell(51, col_idx, round(amort_int, 1))
        ws_bs.cell(52, col_idx, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-populate Excel equity valuation model.")
    parser.add_argument("--market", required=True, choices=["KR", "US"])
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--exchange", default="AUTO")
    parser.add_argument("--name", default="")
    parser.add_argument("--bm_type", default="제조·하드웨어")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    market = args.market.upper().strip()
    ticker = args.ticker.strip().zfill(6) if market == "KR" else args.ticker.strip().upper()
    currency = "KRW" if market == "KR" else "USD"
    scale = 1e8  # KR: 억원(1e8 KRW) / US: 억달러(1e8 USD) → 천주(1e3)와 100,000 비율 일치

    if market == "KR":
        yf_symbol, exchange = resolve_kr_yf_symbol(ticker, args.exchange)
        corp_code, dart_name = load_dart_corp_info(ticker)
    else:
        exchange = args.exchange.upper() if args.exchange.upper() != "AUTO" else "NASDAQ"
        yf_symbol = to_yf_symbol("US", exchange, ticker)
        corp_code, dart_name = "", ""

    print(f"[INFO] Fetching data | {market}:{ticker} ({yf_symbol}) | DART={corp_code or 'N/A'}")

    t_obj = yf.Ticker(yf_symbol)
    info = {}
    try:
        info = t_obj.info or {}
    except Exception:
        pass

    company_name = args.name.strip() or dart_name or info.get("shortName") or info.get("longName") or ticker
    sector_str = info.get("industry") or info.get("sector") or ""
    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"))
    shares = safe_float(info.get("sharesOutstanding"))
    beta = safe_float(info.get("beta")) or 1.0
    high52 = safe_float(info.get("fiftyTwoWeekHigh"))
    low52 = safe_float(info.get("fiftyTwoWeekLow"))
    cons_tp = safe_float(info.get("targetMeanPrice"))

    hist_px = pd.DataFrame()
    try:
        hist_px = t_obj.history(period="6y", interval="1d")
        if price is None and not hist_px.empty:
            price = float(hist_px["Close"].dropna().iloc[-1])
        if not hist_px.empty:
            if high52 is None: high52 = float(hist_px["High"].tail(252).max())
            if low52 is None: low52 = float(hist_px["Low"].tail(252).min())
    except Exception:
        pass

    if shares is None:
        mcap = safe_float(info.get("marketCap"))
        if mcap and price and price > 0:
            shares = mcap / price

    div_by_yr: dict[int, float] = {}
    try:
        divs = t_obj.dividends
        if divs is not None and not divs.empty:
            for dt_idx, dv in divs.items():
                y = pd.to_datetime(dt_idx).year
                div_by_yr[y] = div_by_yr.get(y, 0.0) + float(dv)
    except Exception:
        pass

    yf_annual = fetch_yf_annual_details(t_obj)
    annual_map: dict[int, dict] = {}
    cur_year = datetime.now(KST).year

    if market == "KR" and corp_code:
        for y in range(cur_year - 5, cur_year + 1):
            rec = fetch_dart_annual_detail(corp_code, y)
            if rec:
                annual_map[y] = rec
            time.sleep(0.1)
    for y, rec in yf_annual.items():
        if y not in annual_map:
            annual_map[y] = rec

    if not annual_map:
        raise RuntimeError(f"No annual financial statements found for {market}:{ticker}")

    latest_yr = sorted(annual_map.keys())[-1]
    out_path = MODELS_DIR / f"{market}_{ticker}.xlsx"
    is_new = args.reset or (not out_path.exists())

    if is_new:
        if not TEMPLATE_PATH.exists():
            raise FileNotFoundError(f"Template not found at {TEMPLATE_PATH}")
        shutil.copy2(TEMPLATE_PATH, out_path)
        hist_years = [latest_yr - 3, latest_yr - 2, latest_yr - 1, latest_yr]
        est_years = [latest_yr + 1, latest_yr + 2, latest_yr + 3]
        wb = openpyxl.load_workbook(out_path)
        update_year_headers(wb, hist_years, est_years)
    else:
        wb = openpyxl.load_workbook(out_path)
        ws_in_tmp = wb["실적입력"]
        hist_years = [int(ws_in_tmp.cell(23, c).value) for c in range(3, 7)]
        est_years = [int(ws_in_tmp.cell(5, c).value) for c in range(7, 10)]

    cons_by_yr: dict[int, dict] = {}
    cons_rev_g = None
    if market == "KR":
        nv = fetch_naver_kr_consensus(ticker)
        if nv.get("target_price"):
            cons_tp = nv["target_price"]
        for y, vals in nv.get("by_year", {}).items():
            cons_by_yr[y] = vals

    try:
        ee = t_obj.earnings_estimate
        re_df = t_obj.revenue_estimate
        eps0 = extract_df_cell(ee, "0y", "avg")
        eps1 = extract_df_cell(ee, "+1y", "avg")
        rev0 = extract_df_cell(re_df, "0y", "avg")
        rev1 = extract_df_cell(re_df, "+1y", "avg")
        cons_rev_g = extract_df_cell(re_df, "0y", "growth")
        if eps0 is not None:
            cons_by_yr.setdefault(est_years[0], {}).setdefault("eps", eps0)
        if eps1 is not None:
            cons_by_yr.setdefault(est_years[1], {}).setdefault("eps", eps1)
        if rev0 is not None:
            cons_by_yr.setdefault(est_years[0], {}).setdefault("rev", rev0 / scale)
        if rev1 is not None:
            cons_by_yr.setdefault(est_years[1], {}).setdefault("rev", rev1 / scale)
    except Exception:
        pass

    # 실적입력 시트만 갱신 (리프레시 시 OP·밸류에이션·희석 수동 작업 영구 보호)
    ws_in = wb["실적입력"]
    unit_lbl = "억원, 원, 천주" if market == "KR" else "억달러($100M), 달러, 천주"
    ws_in.cell(2, 1, f"자동 갱신 완료 ({datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')}) | 단위: {unit_lbl}")

    ws_in.cell(5, 3, company_name)
    ws_in.cell(6, 3, ticker)
    ws_in.cell(7, 3, market)
    ws_in.cell(8, 3, exchange)
    ws_in.cell(9, 3, sector_str)
    if is_new:
        ws_in.cell(10, 3, args.bm_type)
    ws_in.cell(11, 3, currency)
    if price is not None:
        ws_in.cell(12, 3, round(price, 0 if currency == "KRW" else 2))
    if shares is not None:
        ws_in.cell(13, 3, round(shares / 1000.0, 3))
    if is_new:
        ws_in.cell(14, 3, 0.0)
    ws_in.cell(15, 3, round(beta, 2))
    if high52 is not None:
        ws_in.cell(16, 3, round(high52, 0 if currency == "KRW" else 2))
    if low52 is not None:
        ws_in.cell(17, 3, round(low52, 0 if currency == "KRW" else 2))
    if cons_tp is not None:
        ws_in.cell(18, 3, round(cons_tp, 0 if currency == "KRW" else 2))
    ws_in.cell(20, 3, date.today())

    cons_row_keys = [(6, "rev"), (7, "op"), (8, "ebt"), (9, "ni"), (10, "eps"), (11, "bps"), (12, "dps")]
    for j, y in enumerate(est_years, 7):
        cdata = cons_by_yr.get(y, {})
        for r_idx, k in cons_row_keys:
            v = cdata.get(k)
            if v is not None:
                ws_in.cell(r_idx, j, round(v, 1 if k in ("rev", "op", "ebt", "ni") else (0 if currency == "KRW" else 2)))
            elif is_new:
                ws_in.cell(r_idx, j, 0)

    if not hist_px.empty:
        px_df = hist_px.copy()
        px_df["yr"] = pd.to_datetime(px_df.index).year
        for j, y in enumerate(hist_years, 7):
            sub = px_df[px_df["yr"] == y]
            if not sub.empty:
                nd = 0 if currency == "KRW" else 2
                ws_in.cell(16, j, round(float(sub["Close"].dropna().iloc[-1]), nd))
                ws_in.cell(17, j, round(float(sub["High"].dropna().max()), nd))
                ws_in.cell(18, j, round(float(sub["Low"].dropna().min()), nd))
                ws_in.cell(19, j, round(float(sub["Close"].dropna().mean()), nd))
            elif is_new:
                for rr in range(16, 20):
                    ws_in.cell(rr, j, 0)

    row_field_map = [
        (24, "revenue"), (25, "cogs"), (26, "sga"), (27, "fin_inc"), (28, "fin_cost"),
        (29, "oth_non_op"), (30, "eq_inc"), (31, "tax"), (32, "ni_nci"),
        (33, "dep_ppe"), (34, "amort_int"),
        (36, "cash"), (37, "st_fin"), (38, "ar"), (39, "inv"), (40, "other_ca"),
        (41, "ppe"), (42, "intang"), (43, "inv_assets"), (44, "other_nca"),
        (45, "st_debt"), (46, "curr_ltd"), (47, "ap"), (48, "other_cl"),
        (49, "bonds"), (50, "lt_debt"), (51, "other_ncl"),
        (52, "cap_stock"), (53, "cap_surp"), (54, "ret_earn"), (55, "other_eq"), (56, "eq_nci"),
        (57, "ocf"), (58, "capex_ppe"), (59, "capex_int"), (60, "icf"), (61, "fcf"),
    ]
    for j, y in enumerate(hist_years, 3):
        rec = annual_map.get(y)
        if not rec:
            if is_new:
                for r_idx, _ in row_field_map:
                    ws_in.cell(r_idx, j, 0.0)
                ws_in.cell(35, j, 0.0)
            continue
        for r_idx, fkey in row_field_map:
            ws_in.cell(r_idx, j, round((rec.get(fkey) or 0.0) / scale, 2))
        ws_in.cell(35, j, round(div_by_yr.get(y, 0.0), 0 if currency == "KRW" else 2))

    # 미국(USD) 종목: 반올림(소수점 2자리) 및 시총 구간($10B/$5B) 자동 전환
    if currency == "USD":
        ws_sn = wb["스냅샷"]
        ws_sn["B13"] = "=ROUND(F5*0.7,2)"
        ws_sn["B14"] = "=ROUND(F5*0.9,2)"
        ws_sn["G10"] = "=ROUND(밸류에이션!B15,2)"
        ws_sn["G11"] = "=ROUND(밸류에이션!B22,2)"
        ws_sn["G12"] = "=ROUND(밸류에이션!B29,2)"
        ws_sn["G13"] = "=ROUND(밸류에이션!B35,2)"
        ws_sn["F17"] = "=ROUND(손익!G33,2)"
        ws_sn["G17"] = "=ROUND(대차!G39,2)"
        wb["밸류에이션"]["E17"] = "=IF(실적입력!C12*실적입력!C13/100000>=100,0,IF(실적입력!C12*실적입력!C13/100000>=50,-1,-2))"

        for cell_ref in ("C12", "C16", "C17", "C18"):
            ws_in[cell_ref].number_format = "#,##0.00"
        for sname, coords in [
            ("스냅샷", ["C5", "F5", "B13", "B14", "G10", "G11", "G12", "G13", "G14", "F17", "G17", "I17"]),
            ("밸류에이션", ["B15", "B17", "B18", "B19", "B22", "B24", "B25", "B26", "B29", "B35"]),
        ]:
            ws_t = wb[sname]
            for ref in coords:
                ws_t[ref].number_format = "#,##0.00"
        for c_i in range(3, 10):
            wb["손익"].cell(33, c_i).number_format = "#,##0.00"
            wb["손익"].cell(34, c_i).number_format = "#,##0.00"
            wb["대차"].cell(39, c_i).number_format = "#,##0.00"
            wb["재무제표"].cell(23, c_i).number_format = "#,##0.00"
            wb["재무제표"].cell(24, c_i).number_format = "#,##0.00"
            wb["재무제표"].cell(25, c_i).number_format = "#,##0.00"

    if is_new:
        initialize_new_model_assumptions(wb, annual_map[latest_yr], cons_rev_g, div_by_yr.get(latest_yr, 0.0))

    wb.save(out_path)
    mode_str = "CREATED" if is_new else "REFRESHED (실적입력 only)"
    print(f"[OK] {mode_str} | {out_path} | Company={company_name} | Years={hist_years[0]}A-{est_years[-1]}E | Price={price}")


if __name__ == "__main__":
    main()
