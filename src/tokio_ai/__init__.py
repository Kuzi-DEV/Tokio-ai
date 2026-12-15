"""TokIO AI: an open-source financial research agent that runs every claim
through honest statistical testing before trusting it."""

__version__ = "0.7.4"

from .check import CheckResult, check  # noqa: E402  (needs __version__ defined first)
from .backtest import BacktestResult, check_backtest  # noqa: E402
from .family import FamilyResult, check_many  # noqa: E402
from .overfit import OverfitResult, probability_of_overfitting  # noqa: E402
from .contracts import ContractsResult, check_contracts  # noqa: E402
from .sharpe import SharpeStats, deflated_sharpe_ratio, min_track_record_length, probabilistic_sharpe_ratio  # noqa: E402
from .trades import TradeList, read_tradingview  # noqa: E402
from .freqtrade import FreqtradeRun, read_freqtrade  # noqa: E402
from .lab import Lab, LookaheadError, load_prices  # noqa: E402
from .rigor.ledger import TestLedger  # noqa: E402
from .volsurface import VolSurface, fetch_option_chain, vol_surface  # noqa: E402
from .putcall import load_put_call  # noqa: E402

__all__ = ["check", "check_many", "check_backtest", "BacktestResult", "probability_of_overfitting", "OverfitResult", "check_contracts", "ContractsResult", "CheckResult", "FamilyResult", "TestLedger", "deflated_sharpe_ratio", "probabilistic_sharpe_ratio", "min_track_record_length", "SharpeStats", "read_tradingview", "TradeList", "read_freqtrade", "FreqtradeRun", "Lab", "LookaheadError", "load_prices", "vol_surface", "VolSurface", "fetch_option_chain", "load_put_call", "__version__"]
