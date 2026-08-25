"""
量化交易系统配置文件
"""
import os
from pathlib import Path

# 项目路径
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# A股市场配置
STOCK_MARKET = "A股"
DEFAULT_STOCK_CODE = "000001"  # 平安银行
DEFAULT_STOCK_NAME = "平安银行"

# 数据获取配置
DATA_SOURCE = "akshare"  # 数据源
KLINE_PERIODS = {
    "日线": "daily",
    "周线": "weekly",
    "月线": "monthly",
    "5分钟": "5min",
    "15分钟": "15min",
    "30分钟": "30min",
    "60分钟": "60min",
}

# 实时监控配置
REALTIME_INTERVAL = 60  # 实时刷新间隔(秒)
TRADE_POLL_INTERVAL = 300  # 交易信号轮询间隔(秒)

# 策略默认参数
DEFAULT_STRATEGY_PARAMS = {
    "ma_short": 5,
    "ma_long": 20,
    "ma_trend": 60,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "rsi_period": 14,
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "bollinger_period": 20,
    "bollinger_std": 2,
    "volume_ma_period": 20,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.15,
}

# 交易配置
TRADE_CONFIG = {
    "initial_capital": 100000,  # 初始资金
    "commission_rate": 0.00025,  # 手续费率(万2.5)
    "stamp_tax_rate": 0.001,  # 印花税率(千1)
    "min_commission": 5,  # 最低手续费
    "slippage": 0.001,  # 滑点
}