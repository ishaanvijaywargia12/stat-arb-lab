"""Load the Kaggle NIFTY 100 15-minute bars and turn them into a clean daily close panel.

Source: Kaggle dataset ``debashis74017/stock-market-data-nifty-100-stocks-15-min-data``
(licence CC0: Public Domain). See README "Data" for provenance, caveats and survivorship bias.

Daily close = close of the 15:15 bar (the last regular-session bar, covering 15:15-15:30 IST).
Bars outside 09:15-15:15 (Muhurat and post-close prints) are dropped, so special evening-only
sessions disappear from the calendar.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_SLUG = "debashis74017/stock-market-data-nifty-100-stocks-15-min-data"
KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}"
INDEX_FILES = {
    "NIFTY100": "NIFTY 100_15minutedata.csv",
    "NIFTY50": "NIFTY 50_15minutedata.csv",
    "NIFTYBANK": "NIFTY BANK_15minutedata.csv",
}
LAST_BAR = "15:15"
FIRST_BAR = "09:15"
# A one-day move this large in a NIFTY 100 name is a data error or a structural break, not news.
JUMP_LOG_THRESHOLD = float(np.log(1 / 0.6))
# Smaller moves are only treated as errors when they reverse (a +x then -x "blip").
BLIP_LOG_THRESHOLD = 0.35


@dataclass(frozen=True)
class JumpEvent:
    symbol: str
    date: str
    prev_close: float
    open: float
    close: float
    log_return: float


def _session_daily(path: Path) -> pd.DataFrame:
    """Daily open (09:15 bar open) and close (15:15 bar close) from a 15-minute file."""
    df = pd.read_csv(path, usecols=["date", "open", "close"], parse_dates=["date"])
    # Zero prices appear in the raw file (placeholder rows); they are missing data, not trades.
    df = df[(df["close"] > 0)]
    df.loc[df["open"] <= 0, "open"] = np.nan
    hhmm = df["date"].dt.strftime("%H:%M")
    df = df[(hhmm >= FIRST_BAR) & (hhmm <= LAST_BAR)].copy()
    df["day"] = df["date"].dt.normalize()
    df = df.sort_values("date")
    g = df.groupby("day")
    out = pd.DataFrame({"open": g["open"].first(), "close": g["close"].last()})
    # Require the closing bar itself to exist; otherwise the "close" is an intraday print.
    has_last = g["date"].max().dt.strftime("%H:%M") == LAST_BAR
    out = out[has_last.reindex(out.index).fillna(False).to_numpy()]
    out.index.name = "date"
    return out


def detect_jumps(symbol: str, daily: pd.DataFrame) -> list[JumpEvent]:
    """Flag close-to-close moves with |log r| > BLIP_LOG_THRESHOLD as cleaning candidates."""
    lr = np.log(daily["close"]).diff()
    events = []
    for day in lr.index[lr.abs() > BLIP_LOG_THRESHOLD]:
        i = daily.index.get_loc(day)
        events.append(
            JumpEvent(
                symbol=symbol,
                date=str(day.date()),
                prev_close=float(daily["close"].iloc[i - 1]),
                open=float(daily["open"].iloc[i]),
                close=float(daily["close"].iloc[i]),
                log_return=float(lr.loc[day]),
            )
        )
    return events


REVERSAL_WINDOW = 15  # trading days


@dataclass(frozen=True)
class CleaningAction:
    symbol: str
    kind: str  # "masked_blip" or "truncated_before"
    start: str
    end: str


def clean_jumps(
    symbol: str, close: pd.Series, events: list[JumpEvent]
) -> tuple[pd.Series, list[CleaningAction]]:
    """Mechanical cleaning of flagged jumps. The vendor series is already split/bonus adjusted,
    so remaining jumps are data errors or structural breaks:

    * a jump reversed by an opposite jump of similar size within ``REVERSAL_WINDOW`` days is a
      blip of unadjusted/stale prints -> that segment is set to NaN;
    * any other (persistent) jump -> history before it is dropped (pre-listing junk, demergers),
      i.e. the stock enters the panel on the jump day.
    """
    close = close.copy()
    actions: list[CleaningAction] = []
    pos = {pd.Timestamp(e.date): close.index.get_loc(pd.Timestamp(e.date)) for e in events}
    used: set[int] = set()
    for i, a in enumerate(events):
        if i in used:
            continue
        for j in range(i + 1, len(events)):
            b = events[j]
            da, db = pd.Timestamp(a.date), pd.Timestamp(b.date)
            if (
                j not in used
                and pos[db] - pos[da] <= REVERSAL_WINDOW
                and np.sign(a.log_return) != np.sign(b.log_return)
                and abs(a.log_return + b.log_return) < 0.2
            ):
                close.iloc[pos[da] : pos[db]] = np.nan
                actions.append(CleaningAction(symbol, "masked_blip", a.date, b.date))
                used.update({i, j})
                break
    for i, e in enumerate(events):
        if i not in used and abs(e.log_return) > JUMP_LOG_THRESHOLD:
            close.loc[close.index < pd.Timestamp(e.date)] = np.nan
            actions.append(CleaningAction(symbol, "truncated_before", e.date, e.date))
    return close, actions


def build_panel(
    raw_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[JumpEvent], list[CleaningAction]]:
    """Return (stock close panel, index close panel, jump events). Dates are trading days."""
    stocks: dict[str, pd.Series] = {}
    events: list[JumpEvent] = []
    actions: list[CleaningAction] = []
    for path in sorted(raw_dir.glob("*_15minute.csv")):
        sym = path.name.removesuffix("_15minute.csv")
        daily = _session_daily(path)
        ev = detect_jumps(sym, daily)
        events.extend(ev)
        stocks[sym], act = clean_jumps(sym, daily["close"], ev)
        actions.extend(act)
    indices = {k: _session_daily(raw_dir / f)["close"] for k, f in INDEX_FILES.items()}
    idx = pd.DataFrame(indices).sort_index()
    # Trading calendar = days on which the NIFTY 100 index has a regular-session close.
    calendar = idx["NIFTY100"].dropna().index
    px = pd.DataFrame(stocks).reindex(calendar).sort_index(axis=1)
    # The index files start a few weeks before the stock files; start where stocks start.
    px = px.loc[px.notna().any(axis=1).idxmax() :]
    px = px[px.notna().mean(axis=1) >= 0.5]  # drop the stub last day present only in indices
    return px, idx.reindex(px.index), events, actions


def save_panel(raw_dir: Path, out_dir: Path) -> dict[str, object]:
    px, idx, events, actions = build_panel(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    px.to_parquet(out_dir / "close.parquet")
    idx.to_parquet(out_dir / "index_close.parquet")
    first_valid = px.apply(lambda s: s.first_valid_index())
    stats: dict[str, object] = {
        "source": KAGGLE_SLUG,
        "licence": "CC0: Public Domain",
        "n_symbols": int(px.shape[1]),
        "n_days": int(px.shape[0]),
        "start": str(px.index.min().date()),
        "end": str(px.index.max().date()),
        "symbols_listed_after_start": {
            s: str(d.date()) for s, d in first_valid.items() if d > px.index.min()
        },
        "missing_cells_after_listing": int(
            sum(px[s].loc[first_valid[s] :].isna().sum() for s in px.columns)
        ),
        "jump_events": [asdict(e) for e in events],
        "cleaning_actions": [asdict(a) for a in actions],
    }
    (out_dir / "data_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_panel(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_parquet(processed_dir / "close.parquet"),
        pd.read_parquet(processed_dir / "index_close.parquet"),
    )
