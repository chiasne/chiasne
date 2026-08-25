"""
均线策略
基于均线金叉/死叉和多周期均线排列
"""
import pandas as pd
import numpy as np
from typing import Optional
from strategies.strategy_base import BaseStrategy, StrategyResult, TradeSignal


class MAStrategy(BaseStrategy):
    """均线策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("均线策略", params)
        self.short_ma = self.get_param('ma_short', 5)
        self.long_ma = self.get_param('ma_long', 20)
        self.trend_ma = self.get_param('ma_trend', 60)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < self.long_ma + 5:
            return result

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        # 获取均线信号
        ma_signal = latest.get('ma_signal', 0)

        # 计算均线多头/空头排列
        short_ma_key = f'sma{self.short_ma}'
        long_ma_key = f'sma{self.long_ma}'
        trend_ma_key = f'sma{self.trend_ma}'

        # 检查均线是否在数据中
        if short_ma_key not in df.columns:
            short_ma_key = 'sma_short'
        if long_ma_key not in df.columns:
            long_ma_key = 'sma_long'
        if trend_ma_key not in df.columns:
            trend_ma_key = f'sma{self.trend_ma}'

        # 多头排列: 短期 > 中期 > 长期
        is_bullish = False
        is_bearish = False

        if short_ma_key in df.columns and long_ma_key in df.columns and trend_ma_key in df.columns:
            latest_short = latest.get(short_ma_key, 0)
            latest_long = latest.get(long_ma_key, 0)
            latest_trend = latest.get(trend_ma_key, 0)
            is_bullish = latest_short > latest_long > latest_trend
            is_bearish = latest_short < latest_long < latest_trend

        # 价格与均线位置
        price = latest['close']
        if short_ma_key in df.columns:
            price_above_short = price > latest.get(short_ma_key, price)
            price_above_long = price > latest.get(long_ma_key, price)
        else:
            price_above_short = True
            price_above_long = True

        # 信号强度计算
        buy_strength = 0.0
        sell_strength = 0.0

        # 金叉信号
        if ma_signal == 1:
            buy_strength += 0.7
            if is_bullish:
                buy_strength += 0.3
            if price_above_short and price_above_long:
                buy_strength += 0.2

        # 死叉信号
        if ma_signal == -1:
            sell_strength += 0.7
            if is_bearish:
                sell_strength += 0.3
            if not price_above_short:
                sell_strength += 0.2

        # 多头排列持续做多信号
        if is_bullish and ma_signal == 0:
            buy_strength += 0.3

        # 空头排列持续做空信号
        if is_bearish and ma_signal == 0:
            sell_strength += 0.3

        # 生成信号
        signals = []
        buy_strength = min(buy_strength, 1.0)
        sell_strength = min(sell_strength, 1.0)

        if buy_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="buy",
                strength=buy_strength,
                strategy_name=self.name,
                reason=self._get_buy_reason(latest, ma_signal, is_bullish),
                price=price,
                confidence=buy_strength
            ))
        elif sell_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="sell",
                strength=sell_strength,
                strategy_name=self.name,
                reason=self._get_sell_reason(latest, ma_signal, is_bearish),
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
            "short_ma": latest.get(short_ma_key, 0),
            "long_ma": latest.get(long_ma_key, 0),
            "trend_ma": latest.get(trend_ma_key, 0),
            "ma_signal": ma_signal,
            "is_bullish": is_bullish,
            "is_bearish": is_bearish,
            "price_above_short": price_above_short,
            "price_above_long": price_above_long,
        }

        return result

    def _get_buy_reason(self, latest, ma_signal, is_bullish):
        reasons = []
        if ma_signal == 1:
            reasons.append("均线金叉")
        if is_bullish:
            reasons.append("多头排列")
        return "+".join(reasons) if reasons else "均线形态偏多"

    def _get_sell_reason(self, latest, ma_signal, is_bearish):
        reasons = []
        if ma_signal == -1:
            reasons.append("均线死叉")
        if is_bearish:
            reasons.append("空头排列")
        return "+".join(reasons) if reasons else "均线形态偏空"