"""
MACD策略
基于MACD金叉死叉、背离信号
"""
import pandas as pd
import numpy as np
from typing import Optional
from strategies.strategy_base import BaseStrategy, StrategyResult, TradeSignal


class MACDStrategy(BaseStrategy):
    """MACD策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("MACD策略", params)
        self.fast = self.get_param('macd_fast', 12)
        self.slow = self.get_param('macd_slow', 26)
        self.signal_period = self.get_param('macd_signal', 9)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < self.slow + 10:
            return result

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        macd = latest.get('macd', 0)
        signal = latest.get('macd_signal', 0)
        hist = latest.get('macd_hist', 0)
        prev_hist = prev.get('macd_hist', 0) if len(df) > 1 else 0
        cross = latest.get('macd_signal_cross', 0)

        buy_strength = 0.0
        sell_strength = 0.0
        reasons_buy = []
        reasons_sell = []

        # 1. MACD金叉(上穿)信号
        if cross == 1:
            buy_strength += 0.6
            reasons_buy.append("MACD金叉")

        # 2. MACD死叉(下穿)信号
        if cross == -1:
            sell_strength += 0.6
            reasons_sell.append("MACD死叉")

        # 3. 红绿柱信号
        # 绿柱缩短 -> 多头信号
        if hist < 0 and hist > prev_hist:
            buy_strength += 0.2
            reasons_buy.append("绿柱缩短")

        # 红柱缩短 -> 空头信号
        if hist > 0 and hist < prev_hist:
            sell_strength += 0.2
            reasons_sell.append("红柱缩短")

        # 4. 零轴上方/下方
        if macd > 0:
            # 零轴上方，更支持多头
            if cross == 1:
                buy_strength += 0.2
        else:
            # 零轴下方，更支持空头
            if cross == -1:
                sell_strength += 0.2

        # 5. MACD上穿零轴，强势转多
        if latest.get('macd_zero_cross', 0) == 1:
            buy_strength += 0.3
            reasons_buy.append("上穿零轴")

        # 6. MACD下穿零轴，强势转空
        if latest.get('macd_zero_cross', 0) == -1:
            sell_strength += 0.3
            reasons_sell.append("下穿零轴")

        # 7. 趋势判断：MACD柱状图方向
        if hist > 0:
            # 多头
            if macd > 0:
                buy_strength += 0.1
        else:
            # 空头
            if macd < 0:
                sell_strength += 0.1

        # 限制强度范围
        buy_strength = min(buy_strength, 1.0)
        sell_strength = min(sell_strength, 1.0)

        # 生成信号
        signals = []
        price = latest['close']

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

        # 确定总体信号
        if buy_strength > sell_strength and buy_strength > 0.5:
            result.overall_signal = "buy"
            result.buy_confidence = buy_strength
        elif sell_strength > buy_strength and sell_strength > 0.5:
            result.overall_signal = "sell"
            result.sell_confidence = sell_strength

        result.signals = signals
        result.indicators = {
            "macd": macd,
            "signal": signal,
            "hist": hist,
            "cross": cross,
            "hist_trend": "缩" if (hist > 0 and hist < prev_hist) or (hist < 0 and hist > prev_hist) else "放",
            "above_zero": macd > 0,
        }

        return result