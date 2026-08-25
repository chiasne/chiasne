"""
回测引擎
使用历史数据验证策略表现
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field

from config import TRADE_CONFIG
from strategies.combined_strategy import StrategyEngine
from utils.indicators import TechnicalIndicators


@dataclass
class TradeRecord:
    """交易记录"""
    date: str
    action: str  # 'buy', 'sell'
    price: float
    shares: float = 0.0
    cost: float = 0.0
    reason: str = ""
    balance: float = 0.0
    profit_pct: float = 0.0
    cumulative_return: float = 0.0


@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    avg_profit: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    final_capital: float = 0.0
    total_return_pct: float = 0.0
    trade_records: List[TradeRecord] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    buy_hold_return: float = 0.0
    alpha: float = 0.0
    calmar_ratio: float = 0.0


class Backtester:
    """回测引擎"""

    def __init__(self, initial_capital: float = None):
        self.initial_capital = initial_capital or TRADE_CONFIG.get("initial_capital", 100000)
        self.commission_rate = TRADE_CONFIG.get("commission_rate", 0.00025)
        self.stamp_tax_rate = TRADE_CONFIG.get("stamp_tax_rate", 0.001)
        self.slippage = TRADE_CONFIG.get("slippage", 0.001)
        self.strategy_engine = StrategyEngine()

    def run(
        self,
        df: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None
    ) -> BacktestResult:
        """
        执行回测

        Args:
            df: 价格数据（需包含技术指标）
            params: 策略参数

        Returns:
            BacktestResult
        """
        if df.empty or len(df) < 50:
            raise ValueError("数据不足，无法回测")

        # 准备数据
        data = df.copy().reset_index(drop=True)
        result = BacktestResult()

        # 定义状态
        cash = self.initial_capital
        position = 0.0  # 持仓股数
        total_assets = []
        trade_records = []
        entry_price = 0.0

        # 模拟交易
        for i in range(50, len(data)):  # 从第50个数据点开始
            window = data.iloc[:i + 1]

            # 获取信号
            signal = self.strategy_engine.get_signal(window)
            current_price = float(data.iloc[i]['close'])
            current_date = str(data.iloc[i]['date'])

            # 交易逻辑
            if signal["signal"] == "buy" and cash > 0 and position == 0:
                # 买入信号
                buy_price = current_price * (1 + self.slippage)
                commission = max(
                    cash * self.commission_rate,
                    TRADE_CONFIG.get("min_commission", 5)
                )
                available = cash - commission
                shares = int(available / (buy_price * 100)) * 100  # 100股整数倍

                if shares >= 100:
                    cost = shares * buy_price + commission
                    cash -= cost
                    position = shares
                    entry_price = buy_price

                    trade_records.append(TradeRecord(
                        date=current_date,
                        action="buy",
                        price=buy_price,
                        shares=shares,
                        cost=cost,
                        reason=signal.get("reason", ""),
                        balance=cash + position * current_price
                    ))

            elif signal["signal"] == "sell" and position > 0:
                # 卖出信号
                sell_price = current_price * (1 - self.slippage)
                revenue = position * sell_price
                commission = max(
                    revenue * self.commission_rate,
                    TRADE_CONFIG.get("min_commission", 5)
                )
                stamp_tax = revenue * self.stamp_tax_rate
                net_revenue = revenue - commission - stamp_tax
                profit = net_revenue - (position * entry_price)

                cash += net_revenue
                profit_pct = (sell_price - entry_price) / entry_price * 100
                position = 0

                trade_records.append(TradeRecord(
                    date=current_date,
                    action="sell",
                    price=sell_price,
                    shares=position,
                    cost=0,
                    profit_pct=profit_pct,
                    balance=cash,
                    reason=signal.get("reason", ""),
                ))

            # 记录总资产
            total_assets.append(cash + position * current_price)

        # 计算回测指标
        result = self._calculate_metrics(
            data, total_assets, trade_records
        )

        return result

    def _calculate_metrics(
        self,
        data: pd.DataFrame,
        total_assets: List[float],
        trade_records: List[TradeRecord]
    ) -> BacktestResult:
        """计算回测指标"""
        result = BacktestResult()

        if not total_assets:
            return result

        assets = np.array(total_assets)
        final_capital = assets[-1]
        total_return = (final_capital - self.initial_capital) / self.initial_capital

        # 买卖点收益率
        buy_and_hold = (data.iloc[-1]['close'] - data.iloc[50]['close']) / data.iloc[50]['close']

        # 年化收益率
        trading_days = len(data) - 50
        years = trading_days / 252
        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

        # 最大回撤
        peak = np.maximum.accumulate(assets)
        drawdown = (assets - peak) / peak
        max_drawdown = abs(drawdown.min())

        # 夏普比率
        daily_returns = data['daily_return'].iloc[50:].dropna()
        if len(daily_returns) > 0:
            excess_returns = daily_returns - 0.02 / 252  # 无风险利率2%
            sharpe = np.sqrt(252) * excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0
        else:
            sharpe = 0

        # 交易统计
        buy_trades = [t for t in trade_records if t.action == "buy"]
        sell_trades = [t for t in trade_records if t.action == "sell"]
        total_trades = len(sell_trades)

        if total_trades > 0:
            profits = [t.profit_pct for t in sell_trades]
            winning = [p for p in profits if p > 0]
            losing = [p for p in profits if p <= 0]

            win_rate = len(winning) / total_trades if total_trades > 0 else 0
            avg_profit = np.mean(winning) if winning else 0
            avg_loss = abs(np.mean(losing)) if losing else 0

            # 盈亏比
            total_profit = sum(winning) if winning else 0
            total_loss = abs(sum(losing)) if losing else 0
            profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')

            # Calmar比率
            calmar = annual_return / max_drawdown if max_drawdown > 0 else 0

            # Alpha
            alpha = annual_return - (0.02 + (buy_and_hold / years - 0.02) * 1.0) if years > 0 else 0

            result.win_rate = win_rate
            result.total_trades = total_trades
            result.winning_trades = len(winning)
            result.losing_trades = len(losing)
            result.avg_profit = avg_profit
            result.avg_loss = avg_loss
            result.profit_factor = profit_factor
            result.calmar_ratio = calmar
            result.alpha = alpha

        result.total_return_pct = total_return * 100
        result.annual_return = annual_return * 100
        result.max_drawdown = max_drawdown * 100
        result.sharpe_ratio = sharpe
        result.final_capital = final_capital
        result.buy_hold_return = buy_and_hold * 100
        result.trade_records = trade_records
        result.equity_curve = assets.tolist()

        return result

    def print_report(self, result: BacktestResult) -> str:
        """打印回测报告"""
        text = f"""
======================== 回测报告 ========================
初始资金: ¥{self.initial_capital:,.2f}
最终资金: ¥{result.final_capital:,.2f}
总收益率: {result.total_return_pct:.2f}%
年化收益率: {result.annual_return:.2f}%
最大回撤: {result.max_drawdown:.2f}%
夏普比率: {result.sharpe_ratio:.2f}
Calmar比率: {result.calmar_ratio:.2f}
Alpha: {result.alpha:.2f}%

基准: 买入持有收益率 {result.buy_hold_return:.2f}%

交易统计:
总交易次数: {result.total_trades}
胜率: {result.win_rate:.2%}
盈利次数: {result.winning_trades}
亏损次数: {result.losing_trades}
平均盈利: {result.avg_profit:.2f}%
平均亏损: {result.avg_loss:.2f}%
盈亏比: {result.profit_factor:.2f}
========================================================
"""
        return text.strip()


if __name__ == "__main__":
    from data.data_fetcher import StockDataFetcher
    from utils.indicators import TechnicalIndicators

    # 获取数据
    fetcher = StockDataFetcher()
    df = fetcher.get_historical_data("000001", period="daily",
                                      start_date="20230101", end_date="20241231")

    if not df.empty:
        # 计算技术指标
        ti = TechnicalIndicators(df)
        df_with_indicators = ti.calculate_all()

        # 执行回测
        backtester = Backtester(initial_capital=100000)
        result = backtester.run(df_with_indicators)

        print(backtester.print_report(result))

        # 打印交易记录
        if result.trade_records:
            print("\n交易记录:")
            for t in result.trade_records:
                print(f"  {t.date} | {t.action.upper():4s} | 价格:{t.price:.2f} | "
                      f"盈亏:{t.profit_pct:+.2f}%" if t.profit_pct else "")
    else:
        print("获取数据失败")