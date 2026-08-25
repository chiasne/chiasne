"""
RSI/KDJ策略
基于超买超卖和指标背离信号
"""
import pandas as pd
import numpy as np
from typing import Optional
from strategies.strategy_base import BaseStrategy, StrategyResult, TradeSignal


class RSIStrategy(BaseStrategy):
    """RSI策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("RSI策略", params)
        self.rsi_period = self.get_param('rsi_period', 14)
        self.overbought = self.get_param('rsi_overbought', 70)
        self.oversold = self.get_param('rsi_oversold', 30)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < self.rsi_period + 5:
            return result

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        price = latest['close']

        rsi = latest.get('rsi', 50)
        prev_rsi = prev.get('rsi', 50) if len(df) > 1 else 50

        buy_strength = 0.0
        sell_strength = 0.0
        reasons_buy = []
        reasons_sell = []

        # 1. RSI超卖区域回升信号
        if rsi < self.oversold:
            buy_strength += 0.3
            reasons_buy.append(f"超卖(RSI={rsi:.1f})")

            # 从超卖区域回升加强
            if rsi > prev_rsi:
                buy_strength += 0.3
                reasons_buy.append("超卖回升")

        # 2. RSI超买区域回落信号
        if rsi > self.overbought:
            sell_strength += 0.3
            reasons_sell.append(f"超买(RSI={rsi:.1f})")

            if rsi < prev_rsi:
                sell_strength += 0.3
                reasons_sell.append("超买回落")

        # 3. RSI 50中轴穿越
        if rsi > 50 and prev_rsi <= 50:
            buy_strength += 0.2
            reasons_buy.append("上穿中轴")
        elif rsi < 50 and prev_rsi >= 50:
            sell_strength += 0.2
            reasons_sell.append("下穿中轴")

        # 4. RSI趋势方向
        if rsi > prev_rsi and rsi < 50:
            buy_strength += 0.1
        elif rsi < prev_rsi and rsi > 50:
            sell_strength += 0.1

        # 5. 价格与RSI背离 (简化版)
        if len(df) > 20:
            rsi_20 = df['rsi'].iloc[-20]
            price_20 = df['close'].iloc[-20]

            # 底背离: 价格新低但RSI不再新低
            if price < price_20 * 0.95 and rsi > rsi_20 * 1.05:
                buy_strength += 0.3
                reasons_buy.append("底背离")

            # 顶背离: 价格新高但RSI不再新高
            if price > price_20 * 1.05 and rsi < rsi_20 * 0.95:
                sell_strength += 0.3
                reasons_sell.append("顶背离")

        # 限制强度
        buy_strength = min(buy_strength, 1.0)
        sell_strength = min(sell_strength, 1.0)

        # 生成信号
        signals = []
        if buy_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="buy",
                strength=buy_strength,
                strategy_name=self.name,
                reason="+".join(reasons_buy),
                price=price,
                confidence=buy_strength
            ))
        elif sell_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="sell",
                strength=sell_strength,
                strategy_name=self.name,
                reason="+".join(reasons_sell),
                price=price,
                confidence=sell_strength
            ))

        if buy_strength > sell_strength and buy_strength > 0.5:
            result.overall_signal = "buy"
            result.buy_confidence = buy_strength
        elif sell_strength > buy_strength and sell_strength > 0.5:
            result.overall_signal = "sell"
            result.sell_confidence = sell_strength

        result.signals = signals
        result.indicators = {
            "rsi": rsi,
            "prev_rsi": prev_rsi,
            "oversold": self.oversold,
            "overbought": self.overbought,
            "rsi_position": "超卖" if rsi < self.oversold else ("超买" if rsi > self.overbought else "正常"),
        }

        return result


class KDJStrategy(BaseStrategy):
    """KDJ策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("KDJ策略", params)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < 20:
            return result

        latest = df.iloc[-1]
        price = latest['close']

        k = latest.get('k', 50)
        d = latest.get('d', 50)
        j = latest.get('j', 50)
        kdj_signal = latest.get('kdj_signal', 0)

        buy_strength = 0.0
        sell_strength = 0.0
        reasons_buy = []
        reasons_sell = []

        # KDJ信号
        if kdj_signal == 1:
            buy_strength += 0.6
            reasons_buy.append("KDJ金叉")
        elif kdj_signal == -1:
            sell_strength += 0.6
            reasons_sell.append("KDJ死叉")

        # KDJ超卖(<20)
        if k < 20 and j < 20:
            buy_strength += 0.3
            reasons_buy.append("KDJ超卖")
        # KDJ超买(>80)
        if k > 80 and j > 80:
            sell_strength += 0.3
            reasons_sell.append("KDJ超买")

        buy_strength = min(buy_strength, 1.0)
        sell_strength = min(sell_strength, 1.0)

        signals = []
        if buy_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="buy",
                strength=buy_strength,
                strategy_name=self.name,
                reason="+".join(reasons_buy),
                price=price,
                confidence=buy_strength
            ))
        elif sell_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="sell",
                strength=sell_strength,
                strategy_name=self.name,
                reason="+".join(reasons_sell),
                price=price,
                confidence=sell_strength
            ))

        if buy_strength > sell_strength and buy_strength > 0.5:
            result.overall_signal = "buy"
            result.buy_confidence = buy_strength
        elif sell_strength > buy_strength and sell_strength > 0.5:
            result.overall_signal = "sell"
            result.sell_confidence = sell_strength

        result.signals = signals
        result.indicators = {
            "k": k, "d": d, "j": j,
            "kdj_signal": kdj_signal,
            "kdj_status": "超买" if k > 80 else ("超卖" if k < 20 else "正常"),
        }

        return result