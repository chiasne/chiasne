"""
策略基类
定义所有策略的统一接口
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class TradeSignal:
    """交易信号"""
    signal_type: str  # 'buy', 'sell', 'hold'
    strength: float  # 信号强度 0-1
    strategy_name: str
    reason: str = ""
    price: float = 0.0
    timestamp: str = ""
    confidence: float = 0.5  # 置信度

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class StrategyResult:
    """策略分析结果"""
    signals: list = field(default_factory=list)
    overall_signal: str = "hold"  # buy, sell, hold
    buy_confidence: float = 0.0
    sell_confidence: float = 0.0
    indicators: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """策略基类"""

    def __init__(self, name: str, params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.params = params or {}
        self.weight = 1.0  # 策略权重，用于组合策略评分

    @abstractmethod
    def analyze(self, df: pd.DataFrame) -> StrategyResult:
        """
        分析数据并生成交易信号
        参数:
            df: 包含技术指标的数据
        返回:
            StrategyResult
        """
        pass

    def get_param(self, key: str, default=None):
        """获取策略参数"""
        return self.params.get(key, default)

    def set_weight(self, weight: float):
        """设置策略权重"""
        self.weight = max(0.0, min(1.0, weight))
        return self

    def __repr__(self) -> str:
        return f"{self.name}(weight={self.weight})"