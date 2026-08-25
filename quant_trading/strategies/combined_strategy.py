"""
组合策略 - 多策略融合引擎
汇总所有策略信号，加权投票决定买卖点
"""
from typing import Dict, Any, List, Optional
import pandas as pd
from strategies.strategy_base import BaseStrategy, StrategyResult, TradeSignal
from strategies.ma_strategy import MAStrategy
from strategies.macd_strategy import MACDStrategy
from strategies.rsi_strategy import RSIStrategy, KDJStrategy
from strategies.bollinger_strategy import BollingerStrategy, VolumeStrategy, SARStrategy


class CombinedStrategy(BaseStrategy):
    """组合策略 - 多策略融合"""

    def __init__(self, params: Optional[dict] = None):
        super().__init__("组合策略", params)
        self.strategies: List[BaseStrategy] = []
        self._init_default_strategies()

    def _init_default_strategies(self):
        """初始化默认策略及权重"""
        self.add_strategy(MAStrategy(self.params), weight=0.25)
        self.add_strategy(MACDStrategy(self.params), weight=0.20)
        self.add_strategy(RSIStrategy(self.params), weight=0.15)
        self.add_strategy(KDJStrategy(self.params), weight=0.10)
        self.add_strategy(BollingerStrategy(self.params), weight=0.10)
        self.add_strategy(VolumeStrategy(self.params), weight=0.10)
        self.add_strategy(SARStrategy(self.params), weight=0.10)

    def add_strategy(self, strategy: BaseStrategy, weight: float = 1.0) -> 'CombinedStrategy':
        """添加子策略"""
        strategy.set_weight(weight)
        self.strategies.append(strategy)
        return self

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        """运行所有子策略，汇总信号"""
        result = StrategyResult()

        if df.empty:
            return result

        # 收集所有策略结果
        strategy_results: Dict[str, StrategyResult] = {}
        all_signals: List[TradeSignal] = []

        for strategy in self.strategies:
            try:
                sr = strategy.analyze(df)
                strategy_results[strategy.name] = sr
                all_signals.extend(sr.signals)
            except Exception as e:
                print(f"策略 {strategy.name} 分析失败: {e}")

        # 加权投票计算
        weighted_buy_score = 0.0
        weighted_sell_score = 0.0
        total_weight = 0.0

        strategy_votes = {}
        for strategy in self.strategies:
            sr = strategy_results.get(strategy.name)
            if sr is None:
                continue

            w = strategy.weight
            total_weight += w

            if sr.overall_signal == "buy":
                weighted_buy_score += w * sr.buy_confidence
                strategy_votes[strategy.name] = "buy"
            elif sr.overall_signal == "sell":
                weighted_sell_score += w * sr.sell_confidence
                strategy_votes[strategy.name] = "sell"
            else:
                strategy_votes[strategy.name] = "hold"

        # 归一化
        if total_weight > 0:
            weighted_buy_score /= total_weight
            weighted_sell_score /= total_weight

        # 综合决策
        buy_count = sum(1 for v in strategy_votes.values() if v == "buy")
        sell_count = sum(1 for v in strategy_votes.values() if v == "sell")
        total_strategies = len([s for s in self.strategies if s.name in strategy_results])
        agree_ratio = total_strategies > 0 and (
            max(buy_count, sell_count) / total_strategies
        )

        # 决策阈值判断
        buy_threshold = 0.15
        sell_threshold = 0.15
        consensus_threshold = 0.3  # 需要至少30%的策略同意

        final_signal = "hold"
        final_buy_conf = 0.0
        final_sell_conf = 0.0

        if (weighted_buy_score > weighted_sell_score and
                weighted_buy_score > buy_threshold and
                buy_count / total_strategies >= consensus_threshold):
            final_signal = "buy"
            final_buy_conf = weighted_buy_score
        elif (weighted_sell_score > weighted_buy_score and
              weighted_sell_score > sell_threshold and
              sell_count / total_strategies >= consensus_threshold):
            final_signal = "sell"
            final_sell_conf = weighted_sell_score

        # 汇总信号
        price = df.iloc[-1]['close'] if not df.empty else 0
        if final_signal == "buy":
            result.signals.append(TradeSignal(
                signal_type="buy",
                strength=final_buy_conf,
                strategy_name=self.name,
                reason=self._build_consensus_reason(strategy_votes, strategy_results),
                price=price,
                confidence=final_buy_conf
            ))
        elif final_signal == "sell":
            result.signals.append(TradeSignal(
                signal_type="sell",
                strength=final_sell_conf,
                strategy_name=self.name,
                reason=self._build_consensus_reason(strategy_votes, strategy_results),
                price=price,
                confidence=final_sell_conf
            ))

        result.overall_signal = final_signal
        result.buy_confidence = final_buy_conf
        result.sell_confidence = final_sell_conf
        result.indicators = {
            "buy_score": round(weighted_buy_score, 3),
            "sell_score": round(weighted_sell_score, 3),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "total_strategies": total_strategies,
            "agreement_ratio": round(agree_ratio, 2) if isinstance(agree_ratio, float) else 0,
            "strategy_votes": strategy_votes,
        }
        result.metadata = {
            "strategy_results": strategy_results,
            "all_signals": all_signals
        }

        return result

    def _build_consensus_reason(
        self, votes: Dict[str, str], results: Dict[str, StrategyResult]
    ) -> str:
        """构建共识理由"""
        buy_reasons = []
        sell_reasons = []
        hold_reasons = []

        for name, vote in votes.items():
            sr = results.get(name)
            if sr and sr.signals:
                reasons = [s.reason for s in sr.signals]
                if vote == "buy":
                    buy_reasons.append(f"{name}({','.join(reasons)})")
                elif vote == "sell":
                    sell_reasons.append(f"{name}({','.join(reasons)})")

        parts = []
        if buy_reasons:
            ratio = len(buy_reasons) / len([v for v in votes.values() if v == "buy" or v == "sell" or v == "hold"])
            parts.append(f"买入信号({len(buy_reasons)}票): {'; '.join(buy_reasons)}")
        if sell_reasons:
            parts.append(f"卖出信号({len(sell_reasons)}票): {'; '.join(sell_reasons)}")

        return " | ".join(parts) if parts else "无明确信号"


class StrategyEngine:
    """策略引擎 - 管理策略生命周期"""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        from config import DEFAULT_STRATEGY_PARAMS
        self.params = params or DEFAULT_STRATEGY_PARAMS.copy()
        self.combined_strategy = CombinedStrategy(self.params)

    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        """分析数据"""
        return self.combined_strategy.analyze(df)

    def get_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """获取简洁的交易信号"""
        result = self.analyze(df)
        latest = df.iloc[-1] if not df.empty else {}

        signal_info = {
            "signal": result.overall_signal,
            "buy_confidence": round(result.buy_confidence, 2),
            "sell_confidence": round(result.sell_confidence, 2),
            "current_price": float(latest.get('close', 0)),
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "details": {},
        }

        if result.indicators:
            votes = result.indicators.get("strategy_votes", {})
            signal_info["details"]["strategy_votes"] = votes
            signal_info["details"]["buy_score"] = result.indicators.get("buy_score", 0)
            signal_info["details"]["sell_score"] = result.indicators.get("sell_score", 0)

        if result.signals:
            signal_info["reason"] = result.signals[0].reason

        return signal_info

    def get_signal_summary(self, df: pd.DataFrame) -> str:
        """获取信号摘要文本"""
        signal = self.get_signal(df)
        text = f"""
【交易信号】{signal['signal'].upper()}
当前价格: {signal['current_price']:.2f}
买入信心: {signal['buy_confidence']:.0%}
卖出信心: {signal['sell_confidence']:.0%}
时间: {signal['timestamp']}
        """
        if signal.get('reason'):
            text += f"原因: {signal['reason']}\n"
        if signal.get('details', {}).get('strategy_votes'):
            votes = signal['details']['strategy_votes']
            buy_votes = [k for k, v in votes.items() if v == 'buy']
            sell_votes = [k for k, v in votes.items() if v == 'sell']
            text += f"买入策略: {', '.join(buy_votes) if buy_votes else '无'}\n"
            text += f"卖出策略: {', '.join(sell_votes) if sell_votes else '无'}\n"
        return text.strip()

    def get_detailed_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """获取详细报告"""
        result = self.analyze(df)
        report = {
            "overall_signal": result.overall_signal,
            "buy_confidence": result.buy_confidence,
            "sell_confidence": result.sell_confidence,
            "strategy_breakdown": {},
        }

        for name, strategy in self.combined_strategy.strategies:
            sr = result.metadata.get("strategy_results", {}).get(name)
            if sr:
                report["strategy_breakdown"][name] = {
                    "signal": sr.overall_signal,
                    "confidence": max(sr.buy_confidence, sr.sell_confidence),
                    "indicators": sr.indicators,
                }

        return report