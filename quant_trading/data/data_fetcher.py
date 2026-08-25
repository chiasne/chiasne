"""
股票数据获取模块
支持A股实时行情、历史K线、基本面数据获取
"""
import time
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd
import numpy as np

from config import DATA_DIR, DEFAULT_STOCK_CODE
from data.mock_data import MockDataGenerator


class StockDataFetcher:
    """股票数据获取器"""

    def __init__(self):
        self.cache_dir = DATA_DIR
        self._akshare = None
        self._network_available = None  # None=unknown, True=yes, False=no

    @property
    def akshare(self):
        if self._akshare is None:
            import akshare as ak
            self._akshare = ak
        return self._akshare

    def _check_network(self) -> bool:
        """检查网络是否可用"""
        if self._network_available is not None:
            return self._network_available
        try:
            import requests
            r = requests.get("https://httpbin.org/ip", timeout=3, verify=False)
            self._network_available = r.status_code == 200
        except Exception:
            self._network_available = False
        return self._network_available

    def get_stock_list(self) -> pd.DataFrame:
        """获取A股股票列表"""
        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_spot_em()
                return df[["代码", "名称", "最新价", "涨跌幅", "成交量", "成交额"]]
        except Exception as e:
            print(f"获取股票列表失败: {e}")
        print("使用模拟数据")
        return MockDataGenerator.generate_stock_list()

    def get_realtime_quote(self, stock_code: str) -> Dict[str, Any]:
        """获取单只股票实时行情"""
        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_spot_em()
                row = df[df["代码"] == stock_code]
                if row.empty:
                    return {}
                row = row.iloc[0]
                return {
                    "code": stock_code,
                    "name": row.get("名称", ""),
                    "price": float(row.get("最新价", 0)),
                    "change_pct": float(row.get("涨跌幅", 0)),
                    "volume": int(row.get("成交量", 0)),
                    "amount": float(row.get("成交额", 0)),
                    "high": float(row.get("最高", 0)),
                    "low": float(row.get("最低", 0)),
                    "open": float(row.get("开盘", 0)),
                    "pre_close": float(row.get("昨收", 0)),
                    "turnover_rate": float(row.get("换手率", 0)),
                    "pe": float(row.get("市盈率-动态", 0)),
                    "pb": float(row.get("市净率", 0)),
                    "market_cap": float(row.get("总市值", 0)),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
        except Exception as e:
            print(f"获取实时行情失败 [{stock_code}]: {e}")
        print(f"使用模拟行情数据 [{stock_code}]")
        return MockDataGenerator.generate_realtime_quote(stock_code)

    def get_realtime_quotes(self, stock_codes: list) -> pd.DataFrame:
        """批量获取多只股票实时行情"""
        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_spot_em()
                result = df[df["代码"].isin(stock_codes)]
                if not result.empty:
                    return result[
                        ["代码", "名称", "最新价", "涨跌幅", "涨跌额",
                         "成交量", "成交额", "换手率", "市盈率-动态",
                         "市净率", "总市值", "流通市值"]
                    ]
        except Exception as e:
            print(f"批量获取实时行情失败: {e}")
        print("使用模拟批量行情数据")
        return MockDataGenerator.generate_stock_list()[
            MockDataGenerator.generate_stock_list()["代码"].isin(stock_codes)
        ]

    def get_historical_data(
        self, stock_code: str, period: str = "daily",
        start_date: str = None, end_date: str = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """获取历史K线数据

        Args:
            stock_code: 股票代码
            period: K线周期 (daily/weekly/monthly)
            start_date: 开始日期 YYYYMMDD
            end_date: 结束日期 YYYYMMDD
            use_cache: 是否使用缓存

        Returns:
            DataFrame with columns: date, open, close, high, low, volume, amount, amplitude, change_pct, change, turnover
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

        # 缓存文件路径
        cache_file = self.cache_dir / f"{stock_code}_{period}_{start_date}_{end_date}.parquet"
        if use_cache and cache_file.exists():
            try:
                df = pd.read_parquet(cache_file)
                if not df.empty:
                    return df
            except Exception:
                pass

        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_hist(
                    symbol=stock_code,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust="qfq"  # 前复权
                )

                if not df.empty:
                    # 标准化列名
                    df = df.rename(columns={
                        "日期": "date",
                        "开盘": "open",
                        "收盘": "close",
                        "最高": "high",
                        "最低": "low",
                        "成交量": "volume",
                        "成交额": "amount",
                        "振幅": "amplitude",
                        "涨跌幅": "change_pct",
                        "涨跌额": "change",
                        "换手率": "turnover",
                    })

                    df["date"] = pd.to_datetime(df["date"])
                    df = df.sort_values("date").reset_index(drop=True)

                    # 保存缓存
                    if use_cache:
                        try:
                            df.to_parquet(cache_file)
                        except Exception:
                            pass

                    return df
        except Exception as e:
            print(f"获取历史数据失败 [{stock_code}]: {e}")

        # 回退到模拟数据
        print(f"使用模拟历史数据 [{stock_code}]")
        return MockDataGenerator.generate_historical_data(
            stock_code, period=period,
            start_date=start_date, end_date=end_date
        )

    def get_fundamentals(self, stock_code: str) -> Dict[str, Any]:
        """获取股票基本面数据"""
        result = {}
        try:
            if self._check_network():
                fin_df = self.akshare.stock_financial_abstract_ths(symbol=stock_code)
                if not fin_df.empty:
                    latest = fin_df.iloc[0]
                    result["roe"] = float(latest.get("净资产收益率", 0))
                    result["eps"] = float(latest.get("基本每股收益", 0))
                    result["bps"] = float(latest.get("每股净资产", 0))
                    result["revenue"] = float(latest.get("营业收入", 0))
                    result["net_profit"] = float(latest.get("净利润", 0))
        except Exception:
            pass

        try:
            spot = self.get_realtime_quote(stock_code)
            if spot:
                result.update({
                    "pe": spot.get("pe", 0),
                    "pb": spot.get("pb", 0),
                    "market_cap": spot.get("market_cap", 0),
                    "turnover_rate": spot.get("turnover_rate", 0),
                    "price": spot.get("price", 0),
                    "name": spot.get("name", ""),
                    "change_pct": spot.get("change_pct", 0),
                })
        except Exception:
            pass

        # 如果网络获取不到，使用模拟数据
        if not result.get("roe"):
            result = MockDataGenerator.generate_fundamentals(stock_code)

        return result

    def get_financial_data(self, stock_code: str) -> pd.DataFrame:
        """获取详细的财务数据"""
        try:
            if self._check_network():
                income = self.akshare.stock_profit_sheet_by_report_em(
                    symbol=stock_code
                )
                return income.head(8) if not income.empty else pd.DataFrame()
        except Exception as e:
            print(f"获取财务数据失败: {e}")
        return pd.DataFrame()

    def get_minute_data(self, stock_code: str, date: str = None) -> pd.DataFrame:
        """获取分钟级K线数据"""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_hist_min_em(
                    symbol=stock_code,
                    period="1",
                    start_date=date,
                    end_date=date,
                )
                if not df.empty:
                    df = df.rename(columns={
                        "时间": "time",
                        "开盘": "open",
                        "收盘": "close",
                        "最高": "high",
                        "最低": "low",
                        "成交量": "volume",
                        "成交额": "amount",
                    })
                return df
        except Exception as e:
            print(f"获取分钟数据失败: {e}")
        return pd.DataFrame()

    def search_stock(self, keyword: str) -> pd.DataFrame:
        """搜索股票"""
        try:
            if self._check_network():
                df = self.akshare.stock_zh_a_spot_em()
                result = df[
                    df["代码"].str.contains(keyword) |
                    df["名称"].str.contains(keyword)
                ]
                return result[["代码", "名称", "最新价", "涨跌幅", "换手率"]]
        except Exception as e:
            print(f"搜索股票失败: {e}")
        # 搜索模拟数据
        mock_list = MockDataGenerator.generate_stock_list()
        result = mock_list[
            mock_list["代码"].str.contains(keyword) |
            mock_list["名称"].str.contains(keyword)
        ]
        return result[["代码", "名称", "最新价", "涨跌幅", "换手率"]]


if __name__ == "__main__":
    fetcher = StockDataFetcher()

    # 测试获取实时行情
    quote = fetcher.get_realtime_quote("000001")
    print("实时行情:", json.dumps(quote, ensure_ascii=False, indent=2))

    # 测试获取历史数据
    hist = fetcher.get_historical_data("000001", period="daily", start_date="20240101")
    if not hist.empty:
        print(f"\n历史数据 (最近5条):")
        print(hist.tail(5)[["date", "open", "close", "high", "low", "volume"]])

    # 测试基本面
    fundamentals = fetcher.get_fundamentals("000001")
    print(f"\n基本面数据:", json.dumps(fundamentals, ensure_ascii=False, indent=2))