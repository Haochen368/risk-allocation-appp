import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
from pathlib import Path
from typing import List


# ============ 全局设置 ============
DATA_DIR = Path("data")     # 本地兜底数据目录
DATA_DIR.mkdir(exist_ok=True)

# yfinance 代码映射（上交所 .SS，深交所 .SZ）
YF_MAP = {
    "510050": "510050.SS",   # 上证50ETF
    "159919": "159919.SZ",   # 沪深300ETF
    "563300": "563300.SS",   # 中证2000ETF
    "588000": "588000.SS",   # 科创50ETF
    "518880": "518880.SS",   # 黄金ETF
}

# 资产池（代码与展示名称）
CODES = ["510050", "159919", "563300", "588000", "518880"]
NAMES = ["上证50ETF | SSE 50", "沪深300ETF | CSI 300",
         "中证2000ETF | CSI 2000", "科创50ETF | STAR 50",
         "黄金ETF | Gold"]

# 样本窗口（按你之前用的时间）
START = dt.date(2022, 10, 31)
END   = dt.date(2025, 9, 30)

@st.cache_data(ttl=3600)  # 缓存 1 小时，减少接口请求
def fetch_monthly_series(code: str, start: dt.date, end: dt.date) -> pd.Series:
    """三保险：akshare -> yfinance -> 本地CSV；返回月末收盘价序列。"""
    ser = _try_akshare(code, start, end)
    if ser is None:
        ser = _try_yfinance(code, start, end)
    if ser is None:
        ser = _try_csv(code)

    if ser is None or ser.empty:
        raise ValueError(f"获取失败：{code}")

    _save_csv(code, ser)  # 写缓存
    monthly = ser.resample("M").last().dropna()   # 月末收盘
    return monthly


def _try_akshare(code: str, start: dt.date, end: dt.date):
    try:
        import akshare as ak
        s = start.strftime("%Y%m%d"); e = end.strftime("%Y%m%d")
        df = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=s, end_date=e)
        if df is None or df.empty:
            return None
        ser = pd.Series(df["收盘"].astype(float).values,
                        index=pd.to_datetime(df["日期"])).sort_index()
        return ser
    except Exception:
        return None


def _try_yfinance(code: str, start: dt.date, end: dt.date):
    try:
        import yfinance as yf
        ticker = YF_MAP.get(code)
        if not ticker:
            return None
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df is None or df.empty:
            return None
        ser = df["Adj Close"].dropna()
        ser.index = pd.to_datetime(ser.index)
        return ser.sort_index()
    except Exception:
        return None


def _try_csv(code: str):
    p = DATA_DIR / f"{code}.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p)
        cols = {c.strip().lower(): c for c in df.columns}
        date_col = cols.get("date", cols.get("日期"))
        close_col = cols.get("close", cols.get("收盘"))
        ser = pd.Series(df[close_col].astype(float).values,
                        index=pd.to_datetime(df[date_col])).sort_index()
        return ser
    except Exception:
        return None


def _save_csv(code: str, ser: pd.Series):
    try:
        df = pd.DataFrame({"date": ser.index, "close": ser.values})
        (DATA_DIR / f"{code}.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    except Exception:
        pass

def build_mu_cov(codes, names, start, end):
    """
    用取数函数 fetch_monthly_series() 拉各资产月线，
    生成年化收益向量 mu 和年化协方差矩阵 Sigma。
    返回：mu, Sigma, assets(可用资产名列表), failed(获取失败列表)
    """
    ser_list, failed = [], []
    for code, name in zip(codes, names):
        try:
            s = fetch_monthly_series(code, start, end)  # ← 第3步写好的“稳健取数”
            if len(s) < 24:         # 至少 24 个点（两年），你也可改 36 更严
                raise ValueError("样本点过少")
            s.name = name
            ser_list.append(s)
        except Exception:
            failed.append(f"{name}（{code}）")

    # 至少要有 3 只资产才有意义
    if len(ser_list) < 3:
        return None, None, [], failed

    # 对齐成一个 DataFrame：每列一个资产，行是月份
    df = pd.concat(ser_list, axis=1).dropna(how="any")

    # 月度简单收益率
    rets = df.pct_change().dropna()

    # 月度均值 / 协方差
    mu_m = rets.mean().values
    cov_m = rets.cov().values

    # 年化（粗略 *12）
    mu = mu_m * 12
    Sigma = cov_m * 12

    assets = list(df.columns)
    return mu, Sigma, assets, failed


# -*- coding: utf-8 -*-
# app.py — 单文件最终版（不显示Score）
# 流程：问卷(中英+5秒解锁) → 打分映射到 λ → 取真实数据(AkShare) → 切点组合 → 约束投影 → 叠加现金 → 展示
# 资产池：上证50(510050)、沪深300(159919)、中证2000(563300)、科创50(588000)、黄金(518880)
# 约束：单资产≤30%，股票组≤50%，黄金≤30%，现金≤20%(由 λ≥0.80 保证)

import streamlit as st
import numpy as np
import pandas as pd
import datetime as dt
import time

# -------------------- 基础参数与资产池 --------------------
RF = 0.02  # 无风险利率（年化 2%）
ASSET_CAP = 0.30        # 单资产上限
STOCK_GROUP_CAP = 0.50  # 股票合计上限
GOLD_CAP = 0.30         # 黄金上限
MIX_EQ = 0.10           # 与等权混合，防极端

UNIVERSE = [
    {"name": "上证50ETF | SSE 50",    "code": "510050"},
    {"name": "沪深300ETF | CSI 300",  "code": "159919"},
    {"name": "中证2000ETF | CSI 2000","code": "563300"},
    {"name": "科创50ETF | STAR 50",   "code": "588000"},
    {"name": "黄金ETF | Gold",        "code": "518880"},
]
STOCK_IDX = [0, 1, 2, 3]
GOLD_IDX = 4

# =========================================================
#                    问卷（锁定版）
# =========================================================

def render_questionnaire():
    import time
    st.markdown(
        "<h2 style='text-align:center;'>投资者风险评估与配置建议<br/>"
        "<span style='font-weight:400;'>Investor Risk Assessment & Allocation</span></h2>",
        unsafe_allow_html=True
    )

    with st.expander("阅读须知 | Important Notice", expanded=True):
        st.write(
            "本问卷用于评估您的风险承受能力与投资偏好，以生成示范性的资产配置建议。\n"
            "结果仅用于教育和演示，不构成投资建议或收益承诺。\n"
            "请如实作答，并结合自身财务状况、流动性需求与投资期限进行判断。\n\n"
            "This questionnaire is designed to assess your risk tolerance and investment preferences, "
            "in order to generate an illustrative portfolio allocation.\n"
            "Results are for educational and illustrative purposes only and do not constitute investment advice or guarantees.\n"
            "Please answer truthfully, taking into account your financial situation, liquidity needs, and investment horizon."
        )

    # —— 可见倒计时（必须在函数内部并保持缩进）——
    if "qn_unlock" not in st.session_state:
        t = 5
        ph = st.empty()
        while t > 0:
            ph.info(f"请阅读须知，问卷将在 {t} 秒后开放 | Unlocks in {t}s")
            time.sleep(1)
            t -= 1
        st.session_state["qn_unlock"] = True
        ph.success("已解锁 | Unlocked")

    st.write("---")
    st.subheader("风险评估问卷 | Risk Questionnaire")

    # 辅助提问函数（在函数内部定义，避免未定义错误）
    def _ask(label: str, options: List[str]):
        return st.radio(label, options, index=None)

    q1 = _ask(
        "Q1. 最大峰谷回撤容忍度 | Maximum Drawdown Tolerance\n"
        "您在投资过程中，能接受的最大账面跌幅（从阶段最高点到最低点）是多少？\n"
        "例如：从 100,000 元跌到 90,000 元为 10% 回撤；从 100,000 元跌到 70,000 元为 30% 回撤。\n"
        "What is the maximum drop (from peak to trough) you can tolerate in your portfolio?\n"
        "For example: a fall from 100,000 to 90,000 is a 10% drawdown; from 100,000 to 70,000 is a 30% drawdown.",
        ["<5%", "≤10%", "≤20%", "≤30%", "≥40%"]
    )
    q2 = _ask(
        "Q2. 流动性需求与锁定期 | Liquidity Needs and Lock-up Period\n"
        "在不影响日常生活的情况下，您希望多久能动用这笔投资资金？\n"
        "提示：锁定期越长，通常预期回报会更高，但短期灵活性降低。\n"
        "How frequently would you like to access this capital without affecting daily life?\n"
        "Note: Longer lock-up usually means higher expected return but lower flexibility.",
        ["随时赎回 | Anytime", "每月一次 | Monthly", "每季度一次 | Quarterly",
         "每年一次 | Yearly", "两年锁定 | 2-year lock"]
    )
    q3 = _ask(
        "Q3. 收益与波动的取舍 | Trade-off Between Return and Volatility\n"
        "投资往往存在“高收益–高风险”和“低收益–低风险”的权衡。\n"
        "低风险方案：年化收益约 6%，波动率约 6%（月度波动 ±2–3%）。\n"
        "高风险方案：年化收益约 10%，波动率约 18%（月度波动 ±5–8%）。\n"
        "Which profile do you prefer: low risk/low return vs. high risk/high return?\n"
        "Low risk: ~6% annual return, ~6% volatility (±2–3% monthly).\n"
        "High risk: ~10% annual return, ~18% volatility (±5–8% monthly).",
        ["低风险方案 | Low-risk option", "均可接受 | Both acceptable", "高风险方案 | High-risk option"]
    )
    q4 = _ask(
        "Q4. 市场下跌时的反应 | Reaction to Market Decline\n"
        "如果您的投资组合在短期内下跌超过 10%，您最可能采取的行动是？（假设这些资金不是生活刚需）\n"
        "If your portfolio falls by more than 10% in the short term, what would you do? "
        "(Assume this money is not urgently needed for living expenses.)",
        ["减仓或清仓 | Sell / Reduce holdings", "继续持有 | Hold", "逢低加仓 | Buy more"]
    )
    q5 = _ask(
        "Q5. 投资期限 | Investment Horizon\n"
        "您计划这笔资金保持投资状态多久？\n"
        "提示：投资期限越长，通常越能平滑波动，承担风险的能力更强。\n"
        "How long do you plan to keep this money invested without withdrawal?\n"
        "Note: Longer horizon usually allows better risk absorption.",
        ["<1 年 | <1 year", "1–3 年 | 1–3 years", "3–5 年 | 3–5 years",
         "5–10 年 | 5–10 years", ">10 年 | >10 years"]
    )
    q6 = _ask(
        "Q6. 收入稳定性与备用资金 | Income Stability and Emergency Fund\n"
        "除了投资资金以外，您的收入是否稳定？若失去收入，备用资金能维持多久？\n"
        "例如：若您月支出 10,000 元，存款 50,000 元，则安全垫=5 个月。\n"
        "How stable is your income? If income stops, how long can your emergency fund support you?\n"
        "Example: if monthly expenses are 10,000 and you have 50,000 saved, buffer = 5 months.",
        ["收入不稳定，安全垫 <3 个月 | Unstable, buffer <3m",
         "稍不稳定，安全垫 3–6 个月 | Slightly unstable, buffer 3–6m",
         "稳定，安全垫 6–12 个月 | Stable, buffer 6–12m",
         "稳定，安全垫 12–24 个月 | Stable, buffer 12–24m",
         "非常稳定，安全垫 >24 个月 | Very stable, buffer >24m"]
    )
    q7 = _ask(
        "Q7. 投资金额占净资产比例 | Investment Amount vs. Net Worth\n"
        "本次投入的资金约占您净资产的比例是多少？（净资产 = 可投资资产 + 房产净值 – 负债，估算即可）\n"
        "What percentage of your net worth does this investment represent?\n"
        "Net worth = investable assets + home equity – liabilities (rough estimate is fine).",
        [">60%", "40–60%", "20–40%", "10–20%", "<10%"]
    )
    q8 = _ask(
        "Q8. 衍生品与杠杆使用意愿 | Willingness to Use Derivatives/Leverage\n"
        "您是否愿意使用衍生品（期权、期货）或杠杆（借贷投资）？\n"
        "例如：少量增强≤1.2x；适度杠杆≤1.5x；积极使用>1.5x。\n"
        "Are you willing to use derivatives (options, futures) or leverage (borrowed funds)?\n"
        "Examples: limited enhancement ≤1.2x; moderate leverage ≤1.5x; active use >1.5x.",
        ["不接受 | Never", "仅用于对冲 | Hedging only",
         "少量增强（≤1.2x） | Limited enhancement (≤1.2x)",
         "适度杠杆（≤1.5x） | Moderate leverage (≤1.5x)",
         "积极使用（>1.5x） | Active use (>1.5x)"]
    )
    q9 = _ask(
        "Q9. 目标或所需年化回报率 | Target or Required Annual Return\n"
        "为了实现您的财务目标（退休、教育、购房等），您期望/需要的年化回报是多少？\n"
        "参考：历史上成熟市场股票风险溢价约 4–6%/年，债券约 1–2%/年（以人民币资产为准）。\n"
        "What annualized return do you expect or require to reach your goals?\n"
        "Reference: historically, equity risk premium ~4–6%/year; bonds ~1–2%/year.",
        ["<4%", "4–6%", "6–8%", "8–12%", ">12%"]
    )
    q10 = _ask(
        "Q10. 投资知识与实战经验 | Investment Knowledge and Experience\n"
        "您对投资的理解与经验程度如何？\n"
        "例如：入门=买过基金定投；一般=有独立选股并记录；较高=经历过完整牛熊并做过再平衡；专业=具备从业或量化经验。\n"
        "How would you rate your investment knowledge and experience?\n"
        "Example: Basic = bought index funds; Intermediate = stock picking with records; "
        "Advanced = experienced bull & bear cycles and rebalancing; Professional = finance/quant experience.",
        ["无经验 | None", "入门 | Basic", "一般 | Intermediate", "较高 | Advanced", "专业/从业 | Professional"]
    )

    submitted = st.button("✅ 提交问卷 | Submit Questionnaire")
    if not submitted:
        return None   # 这里在函数内，有缩进

    qa = {
        "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5,
        "Q6": q6, "Q7": q7, "Q8": q8, "Q9": q9, "Q10": q10
    }

    if any(v is None for v in qa.values()):
        st.warning("请完成所有题目后再提交 | Please answer all questions before submitting.")
        return None

    st.success("问卷已提交 | Questionnaire submitted.")
    return qa


# =========================================================
#                    评分 → λ（锁定版）
# =========================================================
WEIGHTS = {"Q1":1.5,"Q2":1.0,"Q3":1.3,"Q4":1.2,"Q5":1.0,"Q6":1.0,"Q7":1.1,"Q8":0.9,"Q9":0.8,"Q10":0.7}
_WEIGHT_SUM = sum(WEIGHTS.values())
_SCORE_MIN = 1.0 * _WEIGHT_SUM
_SCORE_MAX = 5.0 * _WEIGHT_SUM
OPTION_SCORES = {
    "Q1": ["<5%","≤10%","≤20%","≤30%","≥40%"],
    "Q2": ["随时赎回 | Anytime","每月一次 | Monthly","每季度一次 | Quarterly","每年一次 | Yearly","两年锁定 | 2-year lock"],
    "Q3": ["低风险方案 | Low-risk option","均可接受 | Both acceptable","高风险方案 | High-risk option"],
    "Q4": ["减仓或清仓 | Sell / Reduce holdings","继续持有 | Hold","逢低加仓 | Buy more"],
    "Q5": ["<1 年 | <1 year","1–3 年 | 1–3 years","3–5 年 | 3–5 years","5–10 年 | 5–10 years",">10 年 | >10 years"],
    "Q6": ["收入不稳定，安全垫 <3 个月 | Unstable, buffer <3m","稍不稳定，安全垫 3–6 个月 | Slightly unstable, buffer 3–6m",
           "稳定，安全垫 6–12 个月 | Stable, buffer 6–12m","稳定，安全垫 12–24 个月 | Stable, buffer 12–24m",
           "非常稳定，安全垫 >24 个月 | Very stable, buffer >24m"],
    "Q7": [">60%","40–60%","20–40%","10–20%","<10%"],
    "Q8": ["不接受 | Never","仅用于对冲 | Hedging only","少量增强（≤1.2x） | Limited enhancement (≤1.2x)",
           "适度杠杆（≤1.5x） | Moderate leverage (≤1.5x)","积极使用（>1.5x） | Active use (>1.5x)"],
    "Q9": ["<4%","4–6%","6–8%","8–12%",">12%"],
    "Q10":["无经验 | None","入门 | Basic","一般 | Intermediate","较高 | Advanced","专业/从业 | Professional"],
}
_THREE_LEVEL_MAP = {0:1, 1:3, 2:5}
LAMBDA_MIN, LAMBDA_MAX, ALPHA = 0.75, 0.95, 1.35

def _score_single(qid: str, answer: str) -> float:
    opts = OPTION_SCORES[qid]
    idx = opts.index(answer)
    base = _THREE_LEVEL_MAP[idx] if len(opts)==3 else (idx+1)
    return base * WEIGHTS[qid]

def _consistency_flags(ans: dict) -> list[str]:
    flags = []
    low_dd = ans["Q1"] in ["<5%", "≤10%"]
    high_lev = ans["Q8"] in ["适度杠杆（≤1.5x） | Moderate leverage (≤1.5x)", "积极使用（>1.5x） | Active use (>1.5x)"]
    if low_dd and high_lev:
        flags.append("回撤容忍度很低但杠杆意愿较高：建议人工复核")
    anytime = ans["Q2"] == "随时赎回 | Anytime"
    long_h  = ans["Q5"] == ">10 年 | >10 years"
    if anytime and long_h:
        flags.append("高流动性诉求与超长期限并存：提示权衡流动性与收益")
    heavy = ans["Q7"] == ">60%"
    high_ret = ans["Q9"] == ">12%"
    if heavy and high_ret:
        flags.append("大额重仓且高回报目标：期望与承载能力可能不匹配")
    return flags

def score_to_lambda(answers: dict):
    score = 0.0
    for qid in [f"Q{i}" for i in range(1,11)]:
        score += _score_single(qid, answers[qid])
    S = 100.0 * (score - _SCORE_MIN) / (_SCORE_MAX - _SCORE_MIN)
    S = max(0.0, min(100.0, S))
    lam = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * ((S/100.0) ** ALPHA)
    lam = max(LAMBDA_MIN, min(LAMBDA_MAX, lam))
    flags = _consistency_flags(answers)
    return {"lambda_": float(lam), "flags": flags}

# =========================================================
#                  数据获取（实时 ONLY，AkShare）
# =========================================================
ALT_CODE = {
    # 如需允许尝试备选代码，可在这里添加映射（仍然是真实数据，而非本地/演示）
    # "563300": "159966",
    # "159919": "510300",
}
# ========== 替换以下两段（其余不动） ==========

def _fetch_series_online(code: str, start: str, end: str) -> pd.Series:
    """
    仅用 AkShare 拉一条时间序列（开放式基金累积净值 / ETF 历史行情）。
    成功则返回 Series（DatetimeIndex, close），失败返回空 Series。
    """
    try:
        import akshare as ak
    except Exception:
        return pd.Series(dtype=float)

    def _clip(s: pd.Series) -> pd.Series:
        return s.loc[(s.index >= pd.to_datetime(start)) & (s.index <= pd.to_datetime(end))]

    # 1) 开放式基金累计净值
    try:
        df = ak.fund_em_open_fund_info(fund=code, indicator="累计净值走势")
        if df is not None and not df.empty:
            df = df.rename(columns={"净值日期":"date","累计净值":"close"})
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["close"].astype(float).sort_index()
            s = _clip(s)
            if not s.empty:
                return s
    except Exception:
        pass

    # 2) ETF 历史行情（东方财富）
    try:
        start_em = pd.to_datetime(start).strftime("%Y%m%d")
        end_em   = pd.to_datetime(end).strftime("%Y%m%d")
        df = ak.fund_etf_hist_em(symbol=code, start_date=start_em, end_date=end_em)
        if df is not None and not df.empty:
            df = df.rename(columns={"日期":"date","收盘":"close"})
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["close"].astype(float).sort_index()
            s = _clip(s)
            if not s.empty:
                return s
    except Exception:
        pass

    return pd.Series(dtype=float)


def get_mu_cov(years: int = 3):
    """
    优先使用 AkShare 实时数据；若不足 3 只资产成功，自动回退到三保险（ak→yf→csv）。
    返回：(mu, cov, beg, end, source_label, failed_list)
    """
    end = dt.date.today()
    beg = end - dt.timedelta(days=365*years)

    # ---------- 优先：AkShare 实时 ----------
    panel = pd.DataFrame()
    failed_online = []
    for it in UNIVERSE:
        s = _fetch_series_online(it["code"], beg.isoformat(), end.isoformat())
        if s.empty:
            failed_online.append(f"{it['name']}（{it['code']}）")
            continue
        s = s.resample("M").last()
        panel = s.to_frame(it["name"]) if panel.empty else panel.join(s.rename(it["name"]), how="outer")

    if panel.shape[1] >= 3:
        ret = panel.pct_change().dropna().clip(-0.15, 0.15)
        if not ret.empty:
            mu  = ret.mean() * 12
            cov = ret.cov()  * 12
            return mu, cov, panel.index.min(), panel.index.max(), "实时数据（AkShare）", failed_online

    # ---------- 回退：三保险（你已经写好的 build_mu_cov） ----------
    mu2, cov2, assets, failed_fallback = build_mu_cov(CODES, NAMES, beg, end)
    if mu2 is None:
        # 三保险也失败：把两个失败列表合并，给出清晰报错
        all_failed = (failed_online or []) + (failed_fallback or [])
        raise RuntimeError("实时与回退数据均不足以计算（<3 只资产可用）。获取失败：\n- " + "\n- ".join(all_failed))

    # build_mu_cov 返回的是 numpy 向量/矩阵；包装成 Series/DataFrame 以便后续沿用
    mu_series = pd.Series(mu2, index=assets, name="mu")
    cov_df    = pd.DataFrame(cov2, index=assets, columns=assets)

    # 找到回退数据的起止时间（用对齐后的面板时间）
    # 注意：build_mu_cov 内部已 dropna 对齐过，这里再给出一个保守范围
    beg2 = beg
    end2 = end
    return mu_series, cov_df, beg2, end2, "回退数据（AkShare/YFinance/本地CSV）", failed_fallback


# =========================================================
#           优化器：切点组合 + 约束投影 + 指标
# =========================================================
def tangency_direction(mu: pd.Series, cov: pd.DataFrame, rf: float) -> np.ndarray:
    names = list(mu.index)
    cov_mat = cov.loc[names, names].values
    mu_vec = mu.values
    inv_cov = np.linalg.pinv(cov_mat)
    raw = inv_cov @ (mu_vec - rf)  # Σ^{-1}(μ - Rf·1)
    w = np.clip(raw, 0, None)
    if w.sum() <= 1e-12:
        w = np.ones_like(w)
    return w / w.sum()

import numpy as np

def _project_with_upper_bounds(w, u, mass=1.0, tol=1e-12, max_iter=50):
    """
    把向量 w 投影到：w >= 0, w <= u, sum(w) = mass 的集合内。
    u 是逐资产上界（如 0.30；黄金用 min(资产cap, GOLD_CAP)）。
    """
    w = np.clip(w, 0, None)
    if w.sum() <= tol:
        w = np.ones_like(w) * (mass / len(w))
    else:
        w *= mass / w.sum()

    fixed = np.zeros_like(w, dtype=bool)
    for _ in range(max_iter):
        overflow = (w > u + tol)
        if not overflow.any():
            break
        # 固定超上界的为上界
        w[overflow] = u[overflow]
        fixed |= overflow

        # 只在“未固定”的自由集合里按比例分配剩余质量
        free = ~fixed
        mass_free = mass - w[fixed].sum()
        if mass_free <= tol:
            # 全部都卡在上界了，按比例缩回到总和=mass
            if w.sum() > tol:
                w *= mass / w.sum()
            else:
                w = np.ones_like(w) * (mass / len(w))
            break

        if free.any():
            s = w[free].sum()
            if s <= tol:
                w[free] = mass_free / free.sum()
            else:
                w[free] *= mass_free / s
        else:
            # 理论上不会走到这里
            break

    # 数值微调：强制满足总和=mass、上下界
    w = np.minimum(w, u)
    if w.sum() > tol:
        w *= mass / w.sum()
    else:
        w = np.ones_like(w) * (mass / len(w))
    return w


def project_with_caps(w: np.ndarray,
                      stock_idx: list[int],
                      gold_idx: int,
                      asset_cap: float = ASSET_CAP,
                      stock_cap: float = STOCK_GROUP_CAP,
                      gold_cap: float = GOLD_CAP) -> np.ndarray:
    """
    严格版投影：
    1) 先做“单资产上限”的投影（含黄金≤gold_cap）。
    2) 若股票组和 > stock_cap，则把“股票子向量”单独投影到 sum=stock_cap，
       同时把“非股票子向量”投影到 sum=1-stock_cap。
    """
    n = len(w)
    # 与等权做少量混合，避免数值极端
    w = (1 - MIX_EQ) * np.clip(w, 0, None) + MIX_EQ * (np.ones(n) / n)

    # per-asset caps
    u = np.full(n, asset_cap)
    u[gold_idx] = min(asset_cap, gold_cap)

    # 第一步：先处理单资产上界
    w1 = _project_with_upper_bounds(w, u, mass=1.0)

    # 第二步：若股票组总和超过组上界，则对子集分别投影
    s = w1[stock_idx].sum()
    if s > stock_cap + 1e-12:
        # 股票子向量 → sum=stock_cap
        u_stock = u[stock_idx]
        w_stock = _project_with_upper_bounds(w1[stock_idx], u_stock, mass=stock_cap)

        # 非股票子向量 → sum=1-stock_cap
        mask_non = np.ones(n, dtype=bool)
        mask_non[stock_idx] = False
        u_non = u[mask_non]
        w_non = _project_with_upper_bounds(w1[mask_non], u_non, mass=1.0 - stock_cap)

        w_new = np.zeros(n)
        w_new[stock_idx] = w_stock
        w_new[mask_non] = w_non
        w1 = w_new

    # 最终再小幅归一/夹紧，确保总和=1且不越界
    w1 = np.minimum(w1, u)
    w1 = np.maximum(w1, 0)
    if abs(w1.sum() - 1.0) > 1e-9:
        w1 /= w1.sum()
    return w1


def portfolio_stats(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame) -> tuple[float, float]:
    names = list(mu.index)
    mu_vec = mu.values
    cov_mat = cov.loc[names, names].values
    mu_p = float(mu_vec @ w)
    sig_p = float(np.sqrt(w @ cov_mat @ w))
    return mu_p, sig_p

# =========================================================
#                      Streamlit 主流程
# =========================================================
st.set_page_config(page_title="投资者风险评估与配置建议", layout="centered")

answers = render_questionnaire()
if not answers:
    st.stop()

# ---- 风险参数（仅显示 λ）----
score_info = score_to_lambda(answers)
lam   = score_info["lambda_"]
flags = score_info["flags"]

st.write("---")
st.subheader("风险参数 | Risk Parameters")
st.metric("风险资产比例 λ", f"{lam*100:.2f}%")
if flags:
    st.warning("一致性提示 | Consistency flags:\n- " + "\n- ".join(flags))

# ---- 真实数据 ----
try:
    mu, cov, beg, end, src_label, failed_list = get_mu_cov(years=3)
    st.info(f"✅ 数据来源：{src_label}（样本期：{beg.date()} → {end.date()}，频率：月度，指标：年化）")
    if failed_list:
        st.warning("以下标的取数失败（已自动回退或剔除）：\n- " + "\n- ".join(failed_list))
except Exception as e:
    st.error(f"❌ 数据获取失败：{e}")
    st.stop()


# ---- 切点组合 → 约束投影 ----
w_dir = tangency_direction(mu, cov, RF)
w_tan = project_with_caps(w_dir, stock_idx=STOCK_IDX, gold_idx=GOLD_IDX)

# ---- 叠加现金 ----
w_final_risk = lam * w_tan
cash = 1 - lam

# ---- 指标（年化）----
mu_T, sig_T = portfolio_stats(w_tan, mu, cov)
mu_final = lam * mu_T + cash * RF
sig_final = lam * sig_T


st.subheader("最终组合 | Final Portfolio")
st.table(pd.DataFrame({
    "资产 | Asset": [it["name"] for it in UNIVERSE] + ["现金 | Cash"],
    "权重 | Weight": [f"{x*100:.2f}%" for x in w_final_risk] + [f"{cash*100:.2f}%"]
}))

st.subheader("组合指标（年化）| Portfolio Metrics (Annualized)")
st.table(pd.DataFrame({
    "指标 | Metric": ["预期收益 Exp. return", "波动 Volatility"],
    "数值 | Value": [f"{mu_final*100:.2f}%", f"{sig_final*100:.2f}%"]
}))