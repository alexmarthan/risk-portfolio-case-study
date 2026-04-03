"""
data_loader.py
--------------
Data ingestion and computation utilities for the NVDA Earnings Dashboard.

Required packages: pandas, numpy
"""

import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent

FACTORS = [
    "Beta", "Dividend Yield", "Earnings Yield", "Excess Beta",
    "Growth", "Leverage", "Liquidity", "Market", "Mid Cap",
    "Momentum", "Quality", "Semiconductors", "Size", "Value", "Volatility",
]


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_returns() -> pd.DataFrame:
    """
    Load daily NVDA and factor returns.
    Columns: NVDA, Beta, Dividend Yield, ..., Volatility
    """
    df = pd.read_csv(BASE_DIR / "01_case_study_returns.csv", skiprows=2, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.columns = df.columns.str.strip()
    return df


def load_loadings() -> pd.DataFrame:
    """
    Load daily NVDA factor loadings (exposures).
    Columns: Beta, Dividend Yield, ..., Volatility
    The loadings on date t represent beginning-of-day-t+1 exposures.
    """
    df = pd.read_csv(BASE_DIR / "02_case_study_factor_loadings.csv", skiprows=2, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.columns = df.columns.str.strip()
    return df


def load_earnings() -> pd.Series:
    """
    Load quarterly NVDA earnings announcement dates.
    NVIDIA reports after market close at 4:20 PM ET — the market reaction
    is captured on the NEXT trading day.
    """
    df = pd.read_csv(
        BASE_DIR / "03_case_study_earnings_dates.csv",
        skiprows=3, header=None, names=["date"],
    )
    return pd.to_datetime(df["date"].dropna()).sort_values().reset_index(drop=True)


# ── Return decomposition ───────────────────────────────────────────────────────

def compute_decomposition(returns: pd.DataFrame, loadings: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose NVDA daily returns into factor-based and idiosyncratic components.

    Factor return  = sum_i ( loading_i[t-1] * factor_return_i[t] )
    Idiosyncratic  = NVDA_return[t] - factor_return[t]

    We use t-1 (beginning-of-day) loadings so exposures are known before
    the return is realised.  The loadings file already leads returns by one
    calendar entry, so a single .shift(1) on the index aligns them correctly.
    """
    # Shift loadings forward by one period so that loading[t-1] aligns with return[t].
    # This enforces the "beginning-of-day" convention: we only use exposures that
    # were known before the return was realised, preventing look-ahead bias.
    loadings_lagged = loadings[FACTORS].shift(1)

    common_dates = returns.index.intersection(loadings_lagged.index)

    # Factor return = dot product of lagged loadings and factor returns.
    # Multiplying element-wise then summing across columns gives the
    # systematic portion of NVDA's return on each day.
    factor_return = (
        loadings_lagged.loc[common_dates, FACTORS]
        * returns.loc[common_dates, FACTORS]
    ).sum(axis=1)

    idio_return = returns.loc[common_dates, "NVDA"] - factor_return

    return pd.DataFrame(
        {
            "total_return": returns.loc[common_dates, "NVDA"],
            "factor_return": factor_return,
            "idio_return": idio_return,
        }
    )


# ── Individual factor contributions ───────────────────────────────────────────

def compute_factor_contributions(returns: pd.DataFrame, loadings: pd.DataFrame) -> pd.DataFrame:
    """
    Return a daily DataFrame of each factor's individual contribution to NVDA's return.

    contrib_i[t] = loading_i[t-1] * factor_return_i[t]

    Columns: one per factor (same names as FACTORS), plus idio_return and total_return.
    Summing all factor columns reproduces the factor_return from compute_decomposition.
    """
    loadings_lagged = loadings[FACTORS].shift(1)
    common_dates = returns.index.intersection(loadings_lagged.index)

    # Element-wise product: each cell is the contribution of factor i on day t
    contribs = loadings_lagged.loc[common_dates, FACTORS].multiply(
        returns.loc[common_dates, FACTORS]
    )

    factor_return = contribs.sum(axis=1)
    idio_return = returns.loc[common_dates, "NVDA"] - factor_return

    contribs["total_return"] = returns.loc[common_dates, "NVDA"]
    contribs["idio_return"] = idio_return

    return contribs


# ── Event study ────────────────────────────────────────────────────────────────

def get_event_study(
    decomp: pd.DataFrame, earnings: pd.Series, window: int = 10
) -> pd.DataFrame:
    """
    Build an event-study panel centred on each earnings announcement.
    """
    # Create a list of all valid trading dates from our decomposition dataframe
    trading_days = decomp.index.tolist()
    records = []

    # Loop through earnings dates
    for i, earn_date in enumerate(earnings):
        
        # 4:20 PM ADJUSTMENT: Find all trading days strictly AFTER the earnings date.
        # Since NVDA reports after-close, the first day in this list is 'Reaction Day'.
        future = [d for d in trading_days if d > earn_date]
        
        if not future:
            continue

        day0 = future[0]
        
        # Find the integer position (index) of day0 in the full calendar.
        day0_pos = trading_days.index(day0)

        # Iterate through the window
        for offset in range(-window, window + 1):
            
            # Calculate the actual position in the trading calendar for this specific offset.
            pos = day0_pos + offset
            
            # Ensure we don't try to look up a date outside the dataset range.
            if 0 <= pos < len(trading_days):
                d = trading_days[pos]
                
                # Retrieve the pre-calculated returns (Total, Factor, Idio) for this date.
                row = decomp.loc[d]
                
                # Append a dictionary for this specific event-day to our records list.
                records.append(
                    {
                        "earnings_date": earn_date,
                        "event_num": i + 1,
                        "date": d,
                        "relative_day": offset,
                        "total_return": row["total_return"],
                        "factor_return": row["factor_return"],
                        "idio_return": row["idio_return"],
                    }
                )

    return pd.DataFrame(records)
