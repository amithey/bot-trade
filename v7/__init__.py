"""BotTrade V7. Isolated US equity and ETF paper engine."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "v7"
GROUPS = {
    "Technology": "AAPL MSFT NVDA AVGO AMD INTC QCOM TXN AMAT LRCX ADI MU ORCL CRM ADBE IBM CSCO ACN INTU NOW XLK SMH",
    "Communication": "GOOGL META NFLX DIS VZ T CMCSA TMUS EA TTWO XLC",
    "Financials": "JPM BAC WFC GS MS C AXP V MA BLK SCHW SPGI CB PGR USB XLF",
    "Healthcare": "LLY JNJ UNH MRK PFE ABBV TMO ABT AMGN GILD MDT SYK ISRG BMY XLV",
    "Discretionary": "AMZN HD LOW NKE TSLA SBUX MCD TJX BKNG GM F ROST XLY",
    "Staples": "WMT COST KO PEP PG MDLZ KMB CL GIS KHC SYY XLP",
    "Energy": "XOM CVX COP SLB EOG OXY MPC VLO XLE",
    "Industrials": "CAT GE HON UPS UNP RTX LMT BA DE MMM GD EMR XLI",
    "Materials": "LIN NEM FCX APD SHW XLB",
    "Utilities": "NEE DUK SO AEP XEL XLU",
    "Property": "PLD AMT SPG O EQIX XLRE",
    "Broad": "SPY QQQ IWM DIA VTI EEM",
    "Defensive": "GLD SHY IEF TLT AGG",
}
SECTOR = {s: g for g, names in GROUPS.items() for s in names.split()}
ETFS = {
    "XLK",
    "SMH",
    "XLC",
    "XLF",
    "XLV",
    "XLY",
    "XLP",
    "XLE",
    "XLI",
    "XLB",
    "XLU",
    "XLRE",
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "VTI",
    "EEM",
    "GLD",
    "SHY",
    "IEF",
    "TLT",
    "AGG",
}
SYMBOLS = sorted(SECTOR)
