"""A fake-money broker: tracks cash and shares, fills orders with slippage."""
from dataclasses import dataclass, field

MARGIN_SPREAD = 0.015  # borrowing costs the T-bill rate + 1.5% a year


@dataclass
class Trade:
    date: object
    ticker: str
    shares: float
    price: float


@dataclass
class PaperBroker:
    cash: float
    slippage_bps: float = 5.0  # 0.05% worse price on every fill
    positions: dict[str, float] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(sh * prices[t] for t, sh in self.positions.items())

    def accrue_interest(self, annual_rate: float, days: float = 1) -> None:
        """Idle cash earns the T-bill rate; borrowed cash (negative) pays rate + MARGIN_SPREAD."""
        rate = annual_rate if self.cash >= 0 else annual_rate + MARGIN_SPREAD
        self.cash *= 1 + rate * days / 252

    def rebalance(self, date, target_weights: dict[str, float], prices: dict[str, float],
                  max_gross: float = 1.0, min_trade_frac: float = 0.01) -> None:
        """Trade toward target weights (fractions of equity, long only, sum <= max_gross)."""
        target_weights = {t: max(w, 0.0) for t, w in target_weights.items()}
        total = sum(target_weights.values())
        if total > max_gross:
            target_weights = {t: w * max_gross / total for t, w in target_weights.items()}

        equity = self.equity(prices)
        tickers = sorted(set(self.positions) | set(target_weights))  # fixed order: identical results every run
        orders = {}
        for t in tickers:
            target_value = equity * target_weights.get(t, 0.0)
            diff = target_value - self.positions.get(t, 0.0) * prices[t]
            # Skip tiny trades unless fully exiting a position
            if abs(diff) >= equity * min_trade_frac or (target_value == 0 and self.positions.get(t)):
                orders[t] = diff

        # Sells first so the cash is available for buys
        borrow_limit = equity * (max_gross - 1)
        for t, diff in sorted(orders.items(), key=lambda kv: kv[1]):
            self._fill(date, t, diff, prices[t], borrow_limit)

    def _fill(self, date, ticker: str, dollar_amount: float, price: float, borrow_limit: float) -> None:
        slip = self.slippage_bps / 10_000
        if dollar_amount < 0:  # sell
            fill = price * (1 - slip)
            shares = min(-dollar_amount / price, self.positions.get(ticker, 0.0))
            self.cash += shares * fill
            shares = -shares
        else:  # buy, capped by cash plus any allowed borrowing
            fill = price * (1 + slip)
            shares = max(0.0, min(dollar_amount, self.cash + borrow_limit)) / fill
            self.cash -= shares * fill
        if abs(shares) < 1e-9:
            return
        self.positions[ticker] = self.positions.get(ticker, 0.0) + shares
        if abs(self.positions[ticker]) < 1e-9:
            del self.positions[ticker]
        self.trades.append(Trade(date, ticker, shares, fill))
