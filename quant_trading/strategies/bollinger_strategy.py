"""
布林带策略 + 成交量策略
基于布林带突破、缩口/开口和成交量异常
"""
import pandas as pd
import numpy as np
from typing import Optional
from strategies.strategy_base import BaseStrategy, StrategyResult, TradeSignal


class BollingerStrategy(BaseStrategy):
    """布林带策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("布林带策略", params)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < 30:
            return result

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        price = latest['close']

        bb_hband = latest.get('bb_hband', 0)
        bb_mband = latest.get('bb_mband', 0)
        bb_lband = latest.get('bb_lband', 0)
        bb_width = latest.get('bb_width', 0)
        prev_bb_width = prev.get('bb_width', 0) if len(df) > 1 else bb_width
        bb_signal = latest.get('bb_signal', 0)

        buy_strength = 0.0
        sell_strength = 0.0
        reasons_buy = []
        reasons_sell = []

        # 1. 价格触及下轨
        if bb_signal > 0:
            buy_strength += 0.5
            reasons_buy.append("触及下轨")

            # 如果缩口后价格突破下轨，信号更强
            if bb_width < prev_bb_width:
                buy_strength += 0.2
                reasons_buy.append("缩口触底")

        # 2. 价格触及上轨
        if bb_signal < 0:
            sell_strength += 0.5
            reasons_sell.append("触及上轨")

            if bb_width < prev_bb_width:
                sell_strength += 0.2
                reasons_sell.append("缩口触顶")

        # 3. 布林带开口扩大 (趋势增强)
        if bb_width > prev_bb_width * 1.1:
            if price > bb_mband:
                buy_strength += 0.2
                reasons_buy.append("开口向上")
            else:
                sell_strength += 0.2
                reasons_sell.append("开口向下")

        # 4. 布林带缩口 (变盘前兆)
        if bb_width < prev_bb_width * 0.9 and bb_width < 0.1:
            # 缩口到极低位，可能变盘
            if price > bb_mband:
                buy_strength += 0.1
                reasons_buy.append("缩口待变")
            else:
                sell_strength += 0.1
                reasons_sell.append("缩口待变")

        # 5. 价格回归中轨
        if price < bb_lband and prev['close'] < bb_lband:
            # 连续两天在下轨之下，反弹概率大
            buy_strength += 0.2
        if price > bb_hband and prev['close'] > bb_hband:
            sell_strength += 0.2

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
            "bb_upper": bb_hband,
            "bb_middle": bb_mband,
            "bb_lower": bb_lband,
            "bb_width": bb_width,
            "bb_signal": bb_signal,
            "price_position": "上轨" if price > bb_hband else ("下轨" if price < bb_lband else "中轨"),
        }

        return result


class VolumeStrategy(BaseStrategy):
    """成交量策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("成交量策略", params)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < 25:
            return result

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        price = latest['close']
        volume = latest['volume']

        vol_ratio = latest.get('volume_ratio', 1.0)
        vol_ma = latest.get('volume_ma', volume)

        buy_strength = 0.0
        sell_strength = 0.0
        reasons_buy = []
        reasons_sell = []

        # 1. 放量
        if vol_ratio > 2.0:
            change_pct = latest.get('change_pct', 0)
            if change_pct > 0:
                # 放量上涨 -> 强势信号
                if vol_ratio > 3.0:
                    buy_strength += 0.6
                    reasons_buy.append(f"放量上涨({vol_ratio:.1f}x)")
                else:
                    buy_strength += 0.3
                    reasons_buy.append("放量上涨")
            elif change_pct < 0:
                # 放量下跌 -> 弱势信号
                if vol_ratio > 3.0:
                    sell_strength += 0.6
                    reasons_sell.append(f"放量下跌({vol_ratio:.1f}x)")
                else:
                    sell_strength += 0.3
                    reasons_sell.append("放量下跌")

        # 2. 缩量
        elif vol_ratio < 0.5:
            change_pct = latest.get('change_pct', 0)
            if change_pct > 0:
                # 缩量上涨 -> 上涨乏力
                sell_strength += 0.2
                reasons_sell.append("缩量上涨")
            elif change_pct < 0:
                # 缩量下跌 -> 下跌趋缓/可能见底
                buy_strength += 0.3
                reasons_buy.append("缩量下跌")

        # 3. 成交量温和放大(1.5-2倍)
        elif 1.5 < vol_ratio < 2.0:
            change_pct = latest.get('change_pct', 0)
            if change_pct > 0:
                buy_strength += 0.2
                reasons_buy.append("温和放量上涨")

        # 4. 量价配合
        daily_return = latest.get('daily_return', 0)
        if daily_return > 0.02 and vol_ratio > 1.5:
            buy_strength += 0.2
        elif daily_return < -0.02 and vol_ratio > 1.5:
            sell_strength += 0.2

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
            "volume_ratio": vol_ratio,
            "volume_ma": vol_ma,
            "volume": volume,
            "volume_status": "放量" if vol_ratio > 1.5 else ("缩量" if vol_ratio < 0.5 else "正常"),
        }

        return result


class SARStrategy(BaseStrategy):
    """SAR策略"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("SAR策略", params)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        result = StrategyResult()

        if df.empty or len(df) < 20:
            return result

        latest = df.iloc[-1]
        price = latest['close']
        sar_signal = latest.get('sar_signal', 0)

        buy_strength = 0.0
        sell_strength = 0.0

        if sar_signal == 1:
            buy_strength = 0.6
        elif sar_signal == -1:
            sell_strength = 0.6

        signals = []
        if buy_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="buy",
                strength=buy_strength,
                strategy_name=self.name,
                reason="SAR转多",
                price=price,
                confidence=buy_strength
            ))
        elif sell_strength > 0.5:
            signals.append(TradeSignal(
                signal_type="sell",
                strength=sell_strength,
                strategy_name=self.name,
                reason="SAR转空",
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
            "sar": latest.get('sar', 0),
            "sar_signal": sar_signal,
        }

        return result