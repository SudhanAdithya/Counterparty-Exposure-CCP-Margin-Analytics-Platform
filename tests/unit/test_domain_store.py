"""Domain validation rejects bad input before compute; the trade store versions trades."""
from datetime import date

import pytest
from pydantic import ValidationError

from ccr.domain.models import CSA, FXForward, IRSwap
from ccr.engine.store import TradeStore
from ccr.service.schemas import AddTradeIn, SwapSpec


def test_bad_trades_rejected():
    with pytest.raises(ValidationError):
        IRSwap(trade_id="x", netting_set_id="N", notional=-1, start=date(2026, 1, 1), maturity=date(2030, 1, 1),
               fixed_rate=0.04, pay_fixed=True)
    with pytest.raises(ValidationError):
        IRSwap(trade_id="x", netting_set_id="N", notional=1e6, start=date(2030, 1, 1), maturity=date(2026, 1, 1),
               fixed_rate=0.04, pay_fixed=True)
    with pytest.raises(ValidationError):
        FXForward(trade_id="x", netting_set_id="N", notional=1e6, start=date(2026, 1, 1), maturity=date(2027, 1, 1),
                  strike=11.0, buy_base=True)
    with pytest.raises(ValidationError):
        CSA(threshold_cpty=-5)


def test_tool_schema_rejects_out_of_range():
    with pytest.raises(ValidationError):
        SwapSpec(tenor_years=45, notional=1e7, direction="payer")
    with pytest.raises(ValidationError):
        AddTradeIn.model_validate({"counterparty_id": "CPTY_A", "trade": {"trade_type": "IRSwap", "tenor_years": 5,
                                                                          "notional": 1e7, "direction": "sideways"}})


def test_store_round_trip_and_versioning(book):
    st = TradeStore(":memory:")
    st.save_book(book, {"CPTY_A": {"0-1y": 1.0}})
    loaded = st.load_book()
    assert len(loaded.trades) == len(book.trades)
    assert {t.trade_id for t in loaded.trades} == {t.trade_id for t in book.trades}
    t0 = book.trades[0]
    st.book_trade(t0.model_copy(update={"notional": t0.notional * 2}))
    hist = st.history(t0.trade_id)
    assert [h["status"] for h in hist] == ["amended", "active"]
    reloaded = {t.trade_id: t for t in st.load_book().trades}
    assert reloaded[t0.trade_id].notional == t0.notional * 2 and reloaded[t0.trade_id].version == 2
    st.cancel_trade(t0.trade_id)
    assert t0.trade_id not in {t.trade_id for t in st.load_book().trades}
    assert st.limits("CPTY_A") == {"0-1y": 1.0}
