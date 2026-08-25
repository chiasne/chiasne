"""
模拟数据生成器
当网络不可用时，生成模拟股票数据供测试
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, Any


class MockDataGenerator:
    """模拟数据生成器 - 产生逼真的股票OHLCV数据"""

    # 模拟股票列表
    MOCK_STOCKS = {
        "000001": {"name": "平安银行", "base_price": 12.0, "volatility": 0.02},
        "600519": {"name": "贵州茅台", "base_price": 1800.0, "volatility": 0.015},
        "000333": {"name": "美的集团", "base_price": 65.0, "volatility": 0.02},
        "600036": {"name": "招商银行", "base_price": 35.0, "volatility": 0.018},
        "601318": {"name": "中国平安", "base_price": 45.0, "volatility": 0.02},
        "300750": {"name": "宁德时代", "base_price": 220.0, "volatility": 0.025},
        "000858": {"name": "五粮液", "base_price": 150.0, "volatility": 0.02},
        "600900": {"name": "长江电力", "base_price": 25.0, "volatility": 0.01},
        "002415": {"name": "海康威视", "base_price": 35.0, "volatility": 0.022},
        "601899": {"name": "紫金矿业", "base_price": 18.0, "volatility": 0.03},
    }

    @staticmethod
    def get_stock_info(code: str) -> Dict[str, Any]:
        """获取模拟股票基本信息"""
        if code in MockDataGenerator.MOCK_STOCKS:
            info = MockDataGenerator.MOCK_STOCKS[code]
            return {
                "code": code,
                "name": info["name"],
                "base_price": info["base_price"],
                "volatility": info["volatility"],
            }
        # 默认值
        return {
            "code": code,
            "name": f"模拟股票{code}",
            "base_price": 50.0,
            "volatility": 0.02,
        }

    @staticmethod
    def generate_historical_data(
        stock_code: str,
        period: str = "daily",
        start_date: str = None,
        end_date: str = None,
        trend: float = 0.0003,  # 每日微弱上涨趋势
        seed: int = None
    ) -> pd.DataFrame:
        """
        生成模拟历史K线数据

        Args:
            stock_code: 股票代码
            period: 周期 (daily/weekly/monthly)
            start_date: 开始日期 YYYYMMDD
            end_date: 结束日期 YYYYMMDD
            trend: 每日趋势 (正=上涨, 负=下跌)
            seed: 随机种子

        Returns:
            DataFrame with OHLCV data
        """
        if seed is not None:
            np.random.seed(seed)

        if end_date is None:
            end_date = datetime.now()
        else:
            end_date = pd.to_datetime(end_date)

        if start_date is None:
            start_date = end_date - timedelta(days=365)
        else:
            start_date = pd.to_datetime(start_date)

        # 确定交易日数量
        if period == "daily":
            days = (end_date - start_date).days
            trading_days = int(days * 0.7)  # 约70%交易日
        elif period == "weekly":
            trading_days = int((end_date - start_date).days / 7)
        elif period == "monthly":
            trading_days = int((end_date - start_date).days / 30)
        else:
            trading_days = 200

        trading_days = max(trading_days, 100)

        # 获取股票基本信息
        info = MockDataGenerator.get_stock_info(stock_code)
        base_price = info["base_price"]
        volatility = info["volatility"]

        # 生成日期序列
        date_list = []
        current = start_date
        while len(date_list) < trading_days:
            if current.weekday() < 5:  # 周一到周五
                date_list.append(current)
            current += timedelta(days=1)

        if len(date_list) > trading_days:
            date_list = date_list[:trading_days]

        # 生成价格序列 (GBM: 几何布朗运动)
        n = len(date_list)
        returns = np.random.normal(trend, volatility, n)

        # 加入一些趋势周期
        cycles = np.sin(np.linspace(0, 4 * np.pi, n)) * 0.05
        returns += np.diff(cycles, prepend=0) * 0.1

        # 加入一些随机冲击
        shocks = np.random.choice([0, 0.02, -0.02, 0.03, -0.03], n, p=[0.8, 0.05, 0.05, 0.05, 0.05])
        returns += shocks

        prices = base_price * np.exp(np.cumsum(returns))

        # 生成OHLCV
        df = pd.DataFrame()
        df['date'] = date_list
        df['close'] = prices

        # 日内波动生成OHLC
        daily_vol = prices * volatility * 0.5
        df['open'] = df['close'].shift(1).fillna(base_price)
        df['high'] = df[['open', 'close']].max(axis=1) + np.abs(np.random.normal(0, 1, n)) * daily_vol * 0.5
        df['low'] = df[['open', 'close']].min(axis=1) - np.abs(np.random.normal(0, 1, n)) * daily_vol * 0.5
        df['high'] = df['high'].clip(lower=df['close'] * 0.98)
        df['low'] = df['low'].clip(upper=df['close'] * 1.02)

        # 成交量
        base_volume = base_price * 100000
        df['volume'] = np.random.lognormal(np.log(base_volume), 0.5, n).astype(int)
        df['volume'] = df['volume'].clip(lower=1000)

        # 额外计算字段
        df['amount'] = df['volume'] * df['close']
        df['change'] = df['close'].diff()
        df['change_pct'] = df['change'] / df['close'].shift(1) * 100
        df['amplitude'] = (df['high'] - df['low']) / df['low'] * 100
        df['turnover'] = np.random.uniform(0.5, 5, n)

        # 填充第一行
        df['change_pct'] = df['change_pct'].fillna(0)
        df['change'] = df['change'].fillna(0)

        df = df.reset_index(drop=True)

        return df

    @staticmethod
    def generate_realtime_quote(stock_code: str) -> Dict[str, Any]:
        """生成模拟实时行情"""
        info = MockDataGenerator.get_stock_info(stock_code)
        base_price = info["base_price"]
        volatility = info["volatility"]

        price = base_price * (1 + np.random.normal(0, volatility))
        change_pct = np.random.normal(0, 2)

        quote = {
            "code": stock_code,
            "name": info["name"],
            "price": round(price, 2),
            "change_pct": round(change_pct, 2),
            "change": round(price * change_pct / 100, 2),
            "volume": int(np.random.lognormal(15, 1)),
            "amount": round(price * np.random.lognormal(15, 1), 2),
            "high": round(price * (1 + abs(np.random.normal(0, 0.01))), 2),
            "low": round(price * (1 - abs(np.random.normal(0, 0.01))), 2),
            "open": round(price * (1 + np.random.normal(0, 0.005)), 2),
            "pre_close": round(price * (1 - change_pct / 100), 2),
            "turnover_rate": round(np.random.uniform(0.5, 5), 2),
            "pe": round(np.random.uniform(5, 50), 2),
            "pb": round(np.random.uniform(0.5, 5), 2),
            "market_cap": round(base_price * np.random.uniform(1e8, 1e10), 2),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        return quote

    @staticmethod
    def generate_fundamentals(stock_code: str) -> Dict[str, Any]:
        """生成模拟基本面数据"""
        info = MockDataGenerator.get_stock_info(stock_code)
        base_price = info["base_price"]

        return {
            "roe": round(np.random.uniform(5, 25), 2),
            "eps": round(np.random.uniform(0.5, 5), 2),
            "bps": round(np.random.uniform(5, 30), 2),
            "revenue": round(np.random.uniform(1e9, 1e11), 2),
            "net_profit": round(np.random.uniform(1e8, 1e10), 2),
            "pe": round(np.random.uniform(5, 50), 2),
            "pb": round(np.random.uniform(0.5, 5), 2),
            "market_cap": round(base_price * np.random.uniform(1e8, 1e10), 2),
            "turnover_rate": round(np.random.uniform(0.5, 5), 2),
            "price": round(base_price, 2),
            "name": info["name"],
            "change_pct": round(np.random.normal(0, 2), 2),
        }

    @staticmethod
    def generate_stock_list() -> pd.DataFrame:
        """生成模拟股票列表"""
        records = []
        for code, info in MockDataGenerator.MOCK_STOCKS.items():
            base = info["base_price"]
            records.append({
                "代码": code,
                "名称": info["name"],
                "最新价": round(base * (1 + np.random.normal(0, 0.02)), 2),
                "涨跌幅": round(np.random.normal(0, 2), 2),
                "成交量": int(np.random.lognormal(16, 1)),
                "成交额": round(base * np.random.lognormal(16, 1), 2),
                "换手率": round(np.random.uniform(0.5, 5), 2),
            })
        return pd.DataFrame(records)