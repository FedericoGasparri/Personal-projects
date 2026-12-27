"""Loading of the market-data workbook.

The workbook holds values only (no live links); its first sheet describes the
contents and the date of every input.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ("AAPL", "MSFT", "SAP")
DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "market_data.xlsx"
VALUATION_DATE = pd.Timestamp("2026-12-22")
STRIKE_DATE = pd.Timestamp("2026-02-13")
SAP_SURFACE_DATE = pd.Timestamp("2026-12-23")


@dataclass
class MarketData:
    prices: pd.DataFrame          # daily closes: AAPL, MSFT, SAP, EURUSD
    schedule: pd.DataFrame        # observation date, payment date, trigger
    usd_curve: pd.Series          # annually compounded zero rates by date
    eur_curve: pd.Series
    surfaces: dict                # asset -> (surface date, forwards, vol frame)
    yields: dict                  # continuous-yield assets
    sap_dividends: pd.Series      # forecast cash dividends by ex-date
    fx_vol: pd.Series             # EUR/USD ATM vol by tenor in years
    cds: pd.Series                # BNP Paribas CDS spread by tenor in years
    quote: tuple                  # (bid, ask) of the certificate


def load_market_data(path: Path | str = DATA_FILE) -> MarketData:
    book = pd.read_excel(path, sheet_name=None)
    prices = book["Prices"].set_index("Date").astype(float).sort_index()
    s = book["Schedule"]
    schedule = pd.DataFrame({"obs": s["Observation"].values, "pay": s["Payment"].values,
                             "trigger": s["Autocall trigger"].values}, index=s["Number"].values)

    rates = book["Rates"]
    curve = {c: g.set_index("Maturity")["Rate"] for c, g in rates.groupby("Currency")}

    surfaces = {}
    for name in ASSETS:
        v = book[f"Vol_{name}"].set_index("Expiry")
        forwards = v.pop("Forward")
        v.columns = v.columns.astype(float)
        date = SAP_SURFACE_DATE if name == "SAP" else VALUATION_DATE
        surfaces[name] = (date, forwards, v)

    div = book["Dividends"]
    yields = div[div["Type"] == "yield"].set_index("Asset")["Value"].to_dict()
    sap_dividends = div[div["Type"] == "cash"].set_index("Ex-date")["Value"]
    fx_vol = book["FX_vol"].set_index("Tenor")["Volatility"]
    cds = book["CDS"].set_index("Tenor")["Spread"]
    quote = tuple(float(x) for x in book["Quote"].loc[0, ["Bid", "Ask"]])
    return MarketData(prices, schedule, curve["USD"], curve["EUR"], surfaces, yields,
                      sap_dividends, fx_vol, cds, quote)


def year_fraction(dates, start=VALUATION_DATE) -> np.ndarray:
    """ACT/365 year fractions from ``start``."""
    d = pd.to_datetime(pd.Index(np.atleast_1d(dates)))
    return np.asarray((d - pd.Timestamp(start)).days, dtype=float) / 365.0
