"""Freqtrade results: a backtest, or every epoch of a hyperopt, as daily account returns.

    run = tokio_ai.read_freqtrade("user_data/hyperopt_results")
    print(tokio_ai.check_backtest(run.returns, periods_per_year=365))

or from the shell, ``tokio-ai-backtest user_data/hyperopt_results``.

Accepts a backtest result (``backtest-result-*.zip``, or the ``.json`` older
versions wrote), a hyperopt result (``strategy_*.fthypt``), or the folder
holding them, where ``.last_result.json`` names the latest run.

A hyperopt file stores the trades of every epoch, so every epoch becomes a
variant: the best one is judged against all the others it was picked from,
with their correlation taken into account. An epoch that made no trades is
left out, like a Lab variant that never trades (it can't come out ahead by
luck).

Each variant is the account's daily return: the profit of the trades closed
that day over the balance at the start of the day, on every calendar day of
the backtest (crypto trades every day, so 365 a year). Trades are booked on
the day they close, as freqtrade's own daily profit does; open positions are
not marked to market. Several trades are often open at once, on pairs that
move together, so testing trade by trade would overstate the evidence; the
account's day is the unit that is independent enough to test.
"""

from __future__ import annotations

import json
import os
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

PERIODS_PER_YEAR = 365.0


@dataclass(frozen=True)
class FreqtradeRun:
    returns: dict[str, list[float]]  # variant -> daily account returns, all on `days`
    days: list[date]
    kind: str  # "backtest" or "hyperopt"
    source: str
    trades: dict[str, int] = field(default_factory=dict)
    idle: list[str] = field(default_factory=list)  # variants that never traded (left out)
    best: str | None = None  # hyperopt: the epoch freqtrade picked (lowest loss)
    params: dict[str, dict] = field(default_factory=dict)  # hyperopt: epoch -> parameters
    notes: list[str] = field(default_factory=list)
    periods_per_year: float = PERIODS_PER_YEAR

    @property
    def tried(self) -> int:
        """Every variant in the file, the idle ones included."""
        return len(self.returns) + len(self.idle)


def freqtrade_report(run: FreqtradeRun, res: Any) -> str:
    """The text verdict for a freqtrade run: a header, check_backtest's result, the notes, and the pick's numbers."""
    what = "hyperopt epochs" if run.kind == "hyperopt" else "strategies"
    lines = [f"freqtrade {run.kind}: {run.source}, {len(run.returns)} {what} that traded, "
             f"{len(run.days)} days, daily account returns", "", str(res), *run.notes]
    pick = next((x for x in res.strategies if x.name == run.best), None)
    if pick is not None and len(res.strategies) > 1:
        lines.append(f"Its Sharpe is {pick.sharpe:.2f}, p={pick.p_alone:.4f} alone and "
                     f"p={pick.p_adjusted:.4f} after the {res.trials} trials.")
    return "\n".join(lines)


def is_freqtrade_path(path: str) -> bool:
    """True for a freqtrade result file, or a folder with a `.last_result.json`."""
    if os.path.isdir(path):
        return os.path.isfile(os.path.join(path, ".last_result.json"))
    low = path.lower()
    if low.endswith(".fthypt"):
        return True
    if low.endswith(".zip"):
        try:
            stem = os.path.splitext(os.path.basename(path))[0]
            with zipfile.ZipFile(path) as z:
                return any(_is_result_member(n) or os.path.basename(n) == stem + ".json" for n in z.namelist())
        except (OSError, zipfile.BadZipFile):
            return False
    if low.endswith(".json"):
        try:
            with open(path, encoding="utf-8-sig") as f:
                head = f.read(4096)
            return '"strategy":{' in "".join(head.split())
        except OSError:
            return False
    return False


def read_freqtrade(path: str) -> FreqtradeRun:
    """Daily account returns of every strategy in a backtest, or every epoch of a hyperopt."""
    path = _resolve(path)
    try:
        if path.lower().endswith(".fthypt"):
            return _read_hyperopt(path)
        return _read_backtest(path)
    except (AttributeError, TypeError, KeyError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"{path}: not a freqtrade result this version can read ({type(e).__name__}: {e})") from e


def _resolve(path: str) -> str:
    if not os.path.isdir(path):
        if not os.path.exists(path):
            raise ValueError(f"{path}: no such file or folder")
        return path
    pointer = os.path.join(path, ".last_result.json")
    try:
        with open(pointer, encoding="utf-8-sig") as f:
            last = json.load(f)
    except (OSError, ValueError):
        raise ValueError(f"{path}: no .last_result.json; pass the result file itself") from None
    name = (last.get("latest_hyperopt") or last.get("latest_backtest")) if isinstance(last, dict) else None
    if not name:
        raise ValueError(f"{pointer}: names no backtest or hyperopt result")
    out = os.path.join(path, name)
    if not os.path.exists(out):
        raise ValueError(f"{pointer} points to {name}, which isn't in {path}")
    return out


def _is_result_member(name: str) -> bool:
    base = os.path.basename(name)
    return base.startswith("backtest-result-") and base.endswith(".json") and base.count("_") <= 1 \
        and not base.endswith(("_config.json",))


def _read_backtest(path: str) -> FreqtradeRun:
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            stem = os.path.splitext(os.path.basename(path))[0]
            names = z.namelist()
            members = [n for n in names if os.path.basename(n) == stem + ".json"] or \
                [n for n in names if _is_result_member(n)]
            if not members:
                raise ValueError(f"{path}: no backtest-result json inside the zip")
            data = json.loads(z.read(members[0]).decode("utf-8-sig"))
    else:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    strategies = data.get("strategy") if isinstance(data, dict) else None
    if not isinstance(strategies, dict) or not strategies or \
            not all(isinstance(v, dict) for v in strategies.values()):
        raise ValueError(f"{path}: not a freqtrade backtest result (no 'strategy' block)")
    days = _calendar(_bounds(strategies.values()), path)
    returns, counts, idle, notes, dead = {}, {}, [], [], []
    for name, s in strategies.items():
        r, n, died = _daily(s, days, f"{path}: {name}")
        if n == 0:
            idle.append(name)
            continue
        returns[name], counts[name] = r, n
        if died:
            dead.append(name)
    _idle_note(idle, notes, "strateg", "ies", "y")
    _dead_note(dead, notes)
    if not returns:
        raise ValueError(f"{path}: no strategy made a closed trade")
    return FreqtradeRun(returns, days, "backtest", os.path.basename(path), counts, idle, notes=notes)


def _epochs(path: str, notes: list[str]):
    """Each epoch of a .fthypt as (number in file, epoch dict), one at a time.

    The last line may be cut short while hyperopt is still writing; it's
    skipped with a note. Any other unreadable line is an error.
    """
    with open(path, encoding="utf-8-sig") as f:
        lines = iter(f)
        prev = next(lines, None)
        i = 0
        while prev is not None:
            cur = next(lines, None)
            text = prev.strip()
            if text:
                i += 1
                try:
                    e = json.loads(text)
                except ValueError:
                    if cur is None:
                        notes.append(f"The last line of {os.path.basename(path)} is incomplete (hyperopt "
                                     "still running?) and was skipped.")
                        return
                    raise ValueError(f"{path}: line {i} is not JSON") from None
                if not isinstance(e, dict):
                    raise ValueError(f"{path}: line {i} is not a hyperopt epoch")
                m = e.get("results_metrics")
                yield i, e, (m if isinstance(m, dict) else {})
            prev = cur


_FT_START_LOSS = 100.0  # freqtrade's current_best_loss before the first epoch


def _read_hyperopt(path: str) -> FreqtradeRun:
    # One pass that keeps only each epoch's profit per day, not its trades:
    # a long hyperopt file runs to hundreds of MB.
    notes: list[str] = []
    rows, bounds, any_trades = [], [], False
    for i, e, m in _epochs(path, notes):
        bounds.extend(_bounds([m]))
        pnl, n, start = _pnl(m, f"{path}: epoch {e.get('current_epoch', i)}")
        any_trades = any_trades or n > 0
        rows.append((i, e.get("current_epoch", i), pnl, n, start, e.get("params_dict"), e.get("loss"),
                     e.get("is_best") is True))
    if not rows:
        raise ValueError(f"{path}: empty hyperopt file")
    if not any_trades:
        raise ValueError(f"{path}: the epochs carry no trades, so there's nothing to test "
                         "(freqtrade writes them in results_metrics; this file has none)")
    days = _calendar(bounds, path)
    returns, counts, idle, params, dead = {}, {}, [], {}, []
    # Freqtrade's pick is the epoch it flagged is_best last: the first to reach the lowest
    # loss below its starting bar of 100 (an epoch under hyperopt_min_trades gets loss 100000).
    # Older files without the flag fall back to that same rule.
    flagged, by_loss, low = None, None, _FT_START_LOSS
    for i, num, pnl, n, start, pd_, loss, is_best in rows:
        name = f"epoch {num}"
        if name in returns or name in idle:
            name = f"{name} ({i})"
        if is_best:
            flagged = name
        if isinstance(loss, (int, float)) and not isinstance(loss, bool) and loss < low:
            by_loss, low = name, loss
        params[name] = pd_ if isinstance(pd_, dict) else {}
        if n == 0:
            idle.append(name)
            continue
        r, died = _compound(pnl, start, days)
        returns[name], counts[name] = r, n
        if died:
            dead.append(name)
    _idle_note(idle, notes, "epoch", "s", "")
    _dead_note(dead, notes)
    if not returns:
        raise ValueError(f"{path}: no epoch made a closed trade")
    pick = flagged or by_loss
    best = pick if pick in returns else None
    if pick is None:
        notes.append(f"Freqtrade picked no epoch: none got a loss below {_FT_START_LOSS:g}.")
    else:
        shown = ", ".join(f"{k}={v}" for k, v in params[pick].items())
        notes.append(f"Freqtrade's pick (lowest loss) is {pick}" + (f": {shown}." if shown else ".")
                     + ("" if best else " It made no trades, so it isn't among the variants tested."))
    params = {k: v for k, v in params.items() if k in returns}
    return FreqtradeRun(returns, days, "hyperopt", os.path.basename(path), counts, idle, best, params, notes)


def _dead_note(dead: list[str], notes: list[str]) -> None:
    if dead:
        k = len(dead)
        shown = ", ".join(dead[:5]) + (", ..." if k > 5 else "")
        notes.append(f"{k} variant{'s' if k != 1 else ''} lost the whole account ({shown}); counted as "
                     "-100% that day and flat after.")


def _idle_note(idle: list[str], notes: list[str], word: str, plural: str, single: str) -> None:
    if idle:
        k = len(idle)
        notes.append(f"{k} {word}{plural if k != 1 else single} made no trades and "
                     f"{'are' if k != 1 else 'is'} not counted.")


def _day(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):  # milliseconds since the epoch
        return datetime.fromtimestamp(value / 1000 if value > 1e11 else value, timezone.utc).date()
    s = str(value).strip().replace("T", " ").replace("Z", "+00:00")
    if len(s) < 10:
        return None
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        t = datetime.fromisoformat(s[:19])
    # Freqtrade writes UTC; a timestamp with another offset is moved to UTC before its day is taken.
    return (t.astimezone(timezone.utc) if t.tzinfo else t).date()


def _bounds(blocks: Iterable[dict]) -> list[tuple[date | None, date | None]]:
    """(first, last) day of each block: its backtest range, widened to its closed trades."""
    out = []
    for s in blocks:
        a = _day(s.get("backtest_start")) or _day(s.get("backtest_start_ts"))
        b = _day(s.get("backtest_end")) or _day(s.get("backtest_end_ts"))
        trades = s.get("trades")
        for t in trades if isinstance(trades, list) else []:
            if not isinstance(t, dict) or t.get("is_open"):
                continue
            c = _day(t.get("close_date")) or _day(t.get("close_timestamp"))
            o = _day(t.get("open_date")) or _day(t.get("open_timestamp"))
            if c:
                b = max(b, c) if b else c
            if o:
                a = min(a, o) if a else o
        out.append((a, b))
    return out


def _calendar(bounds: list[tuple[date | None, date | None]], path: str) -> list[date]:
    starts = [a for a, _ in bounds if a]
    ends = [b for _, b in bounds if b]
    if not starts or not ends:
        raise ValueError(f"{path}: no backtest dates or trade dates to build a calendar from")
    first, last = min(starts), max(ends)
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _pnl(block: dict, where: str) -> tuple[dict[date, float], int, float]:
    """Profit closed per day, the number of closed trades, and the starting balance."""
    pnl: dict[date, float] = {}
    n = 0
    trades = block.get("trades")
    for t in trades if isinstance(trades, list) else []:
        if not isinstance(t, dict) or t.get("is_open"):
            continue
        c = _day(t.get("close_date")) or _day(t.get("close_timestamp"))
        p = t.get("profit_abs")
        if c is None or not isinstance(p, (int, float)):
            raise ValueError(f"{where}: a closed trade without close_date or profit_abs")
        pnl[c] = pnl.get(c, 0.0) + float(p)
        n += 1
    start = block.get("starting_balance", block.get("dry_run_wallet"))
    if n and (not isinstance(start, (int, float)) or start <= 0):
        raise ValueError(f"{where}: no starting_balance")
    return pnl, n, float(start) if n else 1.0


def _compound(pnl: dict[date, float], start: float, days: list[date]) -> tuple[list[float], bool]:
    """Each day's profit over the balance at the start of the day.

    An account that loses everything books -100% that day and is flat after
    (a blown-up variant is the outcome that matters most, not one to drop).
    """
    out, bal, died = [], start, False
    for d in days:
        if died:
            out.append(0.0)
            continue
        p = pnl.get(d, 0.0)
        if bal + p <= 0:
            out.append(-1.0)
            died = True
            continue
        out.append(p / bal)
        bal += p
    return out, died


def _daily(block: dict, days: list[date], where: str) -> tuple[list[float], int, bool]:
    pnl, n, start = _pnl(block, where)
    r, died = _compound(pnl, start, days)
    return r, n, died
