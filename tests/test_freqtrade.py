import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import tokio_ai
from tokio_ai.backtest_cli import main as cli_main
from tokio_ai.freqtrade import is_freqtrade_path, read_freqtrade

REAL = Path(__file__).parent / "data" / "freqtrade-backtest-result.zip"


def _trade(day, profit, is_open=False):
    return {"pair": "BTC/USDT", "open_date": f"{day} 01:00:00+00:00", "close_date": f"{day} 05:00:00+00:00",
            "profit_abs": profit, "profit_ratio": profit / 100, "is_open": is_open}


def _block(trades, start=1000):
    return {"starting_balance": start, "backtest_start": "2024-01-01 00:00:00",
            "backtest_end": "2024-01-10 00:00:00", "trades": trades}


def test_real_backtest_compounds_to_freqtrades_final_balance():
    run = read_freqtrade(str(REAL))
    with zipfile.ZipFile(REAL) as z:
        data = json.loads(z.read(z.namelist()[0]))
    assert run.kind == "backtest" and set(run.returns) == {"SampleStrategy", "SampleStrategyB"}
    for name, r in run.returns.items():
        s = data["strategy"][name]
        assert len(r) == len(run.days)
        assert s["starting_balance"] * np.prod(1 + np.array(r)) == pytest.approx(s["final_balance"], rel=1e-9)
        assert run.trades[name] == s["total_trades"]


def test_daily_returns_are_profit_over_the_days_starting_balance(tmp_path):
    p = tmp_path / "backtest-result-x.json"
    p.write_text(json.dumps({"strategy": {
        "A": _block([_trade("2024-01-02", 100), _trade("2024-01-02", -50), _trade("2024-01-05", 105),
                     _trade("2024-01-09", 7, is_open=True)]),
    }}))
    run = read_freqtrade(str(p))
    r = dict(zip(run.days, run.returns["A"]))
    assert len(run.days) == 10  # every calendar day of the backtest, flat days included
    assert r[run.days[1]] == pytest.approx(50 / 1000)
    assert r[run.days[4]] == pytest.approx(105 / 1050)
    assert sum(1 for x in run.returns["A"] if x) == 2
    assert run.trades["A"] == 3  # the open trade is left out


def test_a_strategy_that_never_traded_is_not_counted(tmp_path):
    p = tmp_path / "backtest-result-x.json"
    p.write_text(json.dumps({"strategy": {"A": _block([_trade("2024-01-02", 10)]), "B": _block([])}}))
    run = read_freqtrade(str(p))
    assert list(run.returns) == ["A"] and run.idle == ["B"] and run.tried == 2
    assert "1 strategy made no trades and is not counted." in run.notes


def _fthypt(path, epochs):
    with open(path, "w") as f:
        for i, (loss, trades, params) in enumerate(epochs, start=1):
            f.write(json.dumps({"loss": loss, "current_epoch": i, "params_dict": params, "is_best": False,
                                "results_metrics": _block(trades)}) + "\n")


def test_every_hyperopt_epoch_is_a_variant_and_the_pick_is_the_lowest_loss(tmp_path):
    p = tmp_path / "strategy_S_2024.fthypt"
    _fthypt(p, [(0.5, [_trade("2024-01-02", 10)], {"rsi": 30}),
                (-1.2, [_trade("2024-01-03", 30), _trade("2024-01-06", -5)], {"rsi": 20}),
                (9.0, [], {"rsi": 90})])
    (tmp_path / ".last_result.json").write_text(json.dumps({"latest_hyperopt": p.name}))
    assert is_freqtrade_path(str(tmp_path))
    run = read_freqtrade(str(tmp_path))
    assert run.kind == "hyperopt"
    assert list(run.returns) == ["epoch 1", "epoch 2"] and run.idle == ["epoch 3"]
    assert run.best == "epoch 2" and run.params["epoch 2"] == {"rsi": 20}
    assert any("epoch 2: rsi=20" in n for n in run.notes)


def test_hyperopt_without_trades_is_refused(tmp_path):
    p = tmp_path / "s.fthypt"
    p.write_text(json.dumps({"loss": 1, "current_epoch": 1, "results_metrics": {"sharpe": 1.0}}) + "\n")
    with pytest.raises(ValueError, match="carry no trades"):
        read_freqtrade(str(p))


def test_folder_without_pointer_and_plain_csv_are_not_freqtrade(tmp_path):
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    assert not is_freqtrade_path(str(tmp_path))
    assert not is_freqtrade_path(str(tmp_path / "x.csv"))
    assert is_freqtrade_path(str(REAL))


def test_cli_reads_a_hyperopt_folder(tmp_path, capsys):
    rng = np.random.default_rng(0)
    epochs = []
    for k in range(8):
        trades = [_trade(f"2024-01-{d:02d}", float(rng.normal(0, 10))) for d in range(1, 11) for _ in range(2)]
        epochs.append((float(k), trades, {"rsi": 20 + k}))
    _fthypt(tmp_path / "strategy_S.fthypt", epochs)
    (tmp_path / ".last_result.json").write_text(json.dumps({"latest_hyperopt": "strategy_S.fthypt"}))
    assert cli_main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("freqtrade hyperopt: strategy_S.fthypt, 8 hyperopt epochs that traded")
    assert "Freqtrade's pick (lowest loss) is epoch 1: rsi=20." in out
    assert cli_main([str(tmp_path), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["trials"] == 8 and d["freqtrade"]["best"] == "epoch 1" and d["freqtrade"]["params"] == {"rsi": 20}


def test_long_variant_tables_are_cut_but_every_variant_counts():
    rng = np.random.default_rng(1)
    many = {f"v{i}": rng.normal(0, 0.01, 300) for i in range(40)}
    res = tokio_ai.check_backtest(many)
    text = str(res)
    assert res.trials == 40 and len(res.strategies) == 40
    assert "... and 20 more, all counted" in text
    few = str(tokio_ai.check_backtest({k: many[k] for k in list(many)[:25]}))
    assert "more, all counted" not in few


def test_a_variant_that_loses_the_account_is_minus_100_and_flat_after(tmp_path):
    p = tmp_path / "backtest-result-x.json"
    p.write_text(json.dumps({"strategy": {"A": _block([_trade("2024-01-02", -400), _trade("2024-01-04", -700),
                                                       _trade("2024-01-06", 50)])}}))
    run = read_freqtrade(str(p))
    r = run.returns["A"]
    assert r[1] == pytest.approx(-0.4) and r[3] == -1.0 and all(x == 0 for x in r[4:])
    assert any("lost the whole account" in n for n in run.notes)


def test_an_incomplete_last_line_is_skipped_but_a_broken_middle_line_is_an_error(tmp_path):
    p = tmp_path / "s.fthypt"
    _fthypt(p, [(0.5, [_trade("2024-01-02", 10)], {}), (0.4, [_trade("2024-01-03", 10)], {})])
    with open(p, "a") as f:
        f.write('{"loss": 0.1, "current_epoch": 3, "results_met')
    run = read_freqtrade(str(p))
    assert len(run.returns) == 2 and any("incomplete" in n for n in run.notes)
    p.write_text('{"loss": 1\n' + p.read_text())
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        read_freqtrade(str(p))


@pytest.mark.parametrize("body", ['{"strategy": []}', '{"strategy": {"x": 1}}'])
def test_malformed_backtests_are_clear_errors(tmp_path, body):
    p = tmp_path / "backtest-result-x.json"
    p.write_text(body)
    with pytest.raises(ValueError):
        read_freqtrade(str(p))


def test_malformed_hyperopt_lines_are_clear_errors(tmp_path, capsys):
    p = tmp_path / "s.fthypt"
    p.write_text('[1]\n{"loss": 1}\n')
    with pytest.raises(ValueError, match="not a hyperopt epoch"):
        read_freqtrade(str(p))
    assert cli_main([str(p)]) == 2
    assert "not a hyperopt epoch" in capsys.readouterr().err


def test_cli_refuses_flags_that_dont_apply_to_freqtrade(capsys):
    assert cli_main([str(REAL), "--columns", "SampleStrategy"]) == 2
    assert "--columns don't apply to freqtrade" in capsys.readouterr().err


def _fthypt_rows(path, rows):
    with open(path, "w") as f:
        for i, (loss, trades, is_best) in enumerate(rows, start=1):
            f.write(json.dumps({"loss": loss, "current_epoch": i, "params_dict": {"k": i}, "is_best": is_best,
                                "results_metrics": _block(trades)}) + "\n")


def test_the_pick_follows_freqtrades_is_best_flag_and_its_starting_bar(tmp_path):
    t = [_trade("2024-01-02", 10)]
    p = tmp_path / "s.fthypt"
    _fthypt_rows(p, [(5.0, t, True), (-2.0, t, False), (-1.0, t, True)])  # the flag wins over our own min
    assert read_freqtrade(str(p)).best == "epoch 3"
    _fthypt_rows(p, [(150.0, t, False), (120.0, t, False)])  # nothing beat freqtrade's starting loss of 100
    run = read_freqtrade(str(p))
    assert run.best is None and any("picked no epoch" in n for n in run.notes)
    _fthypt_rows(p, [(3.0, t, False), (-4.0, [], True)])  # its pick made no trades
    run = read_freqtrade(str(p))
    assert run.best is None and any("epoch 2" in n and "made no trades" in n for n in run.notes)
    assert list(run.params) == ["epoch 1"]


def test_timestamps_with_an_offset_are_dated_in_utc(tmp_path):
    p = tmp_path / "backtest-result-x.json"
    tr = _trade("2024-01-02", 10)
    tr["close_date"] = "2024-01-02T23:30:00-05:00"  # 04:30 UTC on Jan 3
    p.write_text(json.dumps({"strategy": {"A": _block([tr])}}))
    r = read_freqtrade(str(p)).returns["A"]
    assert r[1] == 0 and r[2] == pytest.approx(0.01)
