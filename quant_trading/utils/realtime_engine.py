"""
实时交易监控引擎
定时轮询行情，生成交易信号，管理持仓
"""
import time
import json
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from data.data_fetcher import StockDataFetcher
from utils.indicators import TechnicalIndicators
from strategies.combined_strategy import StrategyEngine
from utils.fundamental_analysis import FundamentalAnalyzer
from config import REALTIME_INTERVAL, TRADE_POLL_INTERVAL


@dataclass
class Position:
    """持仓信息"""
    stock_code: str
    stock_name: str = ""
    shares: float = 0.0
    avg_cost: float = 0.0
    current_price: float = 0.0
    market_value: float = 0.0
    profit_pct: float = 0.0
    profit_amount: float = 0.0
    updated_at: str = ""


@dataclass
class Alert:
    """告警信息"""
    level: str  # "info", "warning", "danger"
    message: str
    stock_code: str
    timestamp: str = ""
    signal_type: str = ""
    price: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class RealtimeMonitor:
    """实时行情监控与交易决策引擎"""

    def __init__(self):
        self.fetcher = StockDataFetcher()
        self.strategy_engine = StrategyEngine()
        self.fundamental_analyzer = FundamentalAnalyzer(self.fetcher)
        self.positions: Dict[str, Position] = {}
        self.watchlist: List[str] = []
        self.alerts: List[Alert] = []
        self.signal_history: List[Dict] = []
        self._running = False
        self._thread = None
        self.callbacks: List[Callable] = []

    def add_to_watchlist(self, stock_code: str) -> bool:
        """添加股票到监控列表"""
        if stock_code not in self.watchlist:
            self.watchlist.append(stock_code)
            return True
        return False

    def remove_from_watchlist(self, stock_code: str) -> bool:
        """从监控列表移除"""
        if stock_code in self.watchlist:
            self.watchlist.remove(stock_code)
            return True
        return False

    def update_position(self, code: str, name: str, shares: float,
                        avg_cost: float, price: float):
        """更新持仓信息"""
        self.positions[code] = Position(
            stock_code=code,
            stock_name=name,
            shares=shares,
            avg_cost=avg_cost,
            current_price=price,
            market_value=shares * price,
            profit_pct=(price - avg_cost) / avg_cost * 100,
            profit_amount=(price - avg_cost) * shares,
            updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    def analyze_stock(self, stock_code: str) -> Dict[str, Any]:
        """分析单只股票"""
        result = {
            "code": stock_code,
            "signal": "hold",
            "confidence": 0,
            "price": 0,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        try:
            # 获取基本面
            funda = self.fundamental_analyzer.comprehensive_analysis(stock_code)
            result["fundamental"] = funda

            # 获取历史数据用于技术分析
            hist = self.fetcher.get_historical_data(
                stock_code, period="daily",
                start_date=(datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
            )

            if hist.empty:
                return result

            # 计算技术指标
            ti = TechnicalIndicators(hist)
            df = ti.calculate_all()

            # 策略分析
            signal = self.strategy_engine.get_signal(df)
            result["signal"] = signal["signal"]
            result["confidence"] = max(signal["buy_confidence"], signal["sell_confidence"])
            result["price"] = signal["current_price"]
            result["technical"] = signal

            # 综合评分
            total_score = 50
            if "fundamental" in result and "total_score" in result["fundamental"]:
                total_score = result["fundamental"]["total_score"]

            # 技术面加分
            if signal["signal"] == "buy":
                total_score += 15
            elif signal["signal"] == "sell":
                total_score -= 15

            result["total_score"] = min(100, max(0, total_score))

            # 生成建议
            if total_score >= 70:
                result["recommendation"] = "强烈推荐买入"
            elif total_score >= 60:
                result["recommendation"] = "推荐买入"
            elif total_score >= 45:
                result["recommendation"] = "持有观察"
            elif total_score >= 30:
                result["recommendation"] = "谨慎减持"
            else:
                result["recommendation"] = "建议卖出"

        except Exception as e:
            result["error"] = str(e)

        return result

    def scan_watchlist(self) -> List[Dict[str, Any]]:
        """扫描所有监控股票"""
        results = []
        for code in self.watchlist:
            try:
                result = self.analyze_stock(code)
                results.append(result)

                # 记录严重信号
                if result["signal"] == "buy" and result["confidence"] > 0.7:
                    self.alerts.append(Alert(
                        level="info",
                        message=f"强烈买入信号: {code}",
                        stock_code=code,
                        signal_type="buy",
                        price=result["price"],
                    ))
                elif result["signal"] == "sell" and result["confidence"] > 0.7:
                    self.alerts.append(Alert(
                        level="warning",
                        message=f"强烈卖出信号: {code}",
                        stock_code=code,
                        signal_type="sell",
                        price=result["price"],
                    ))

                time.sleep(0.5)  # 避免请求过快
            except Exception as e:
                print(f"分析 {code} 失败: {e}")

        return results

    def start_monitoring(self, interval: int = None):
        """启动实时监控（后台线程）"""
        if self._running:
            return

        if not self.watchlist:
            print("监控列表为空，请先添加股票")
            return

        self._running = True
        self._interval = interval or TRADE_POLL_INTERVAL
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        print(f"实时监控已启动，轮询间隔: {self._interval}秒")

    def stop_monitoring(self):
        """停止监控"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        print("实时监控已停止")

    def _monitor_loop(self):
        """监控主循环"""
        while self._running:
            try:
                results = self.scan_watchlist()

                # 检查持仓止损
                self._check_stop_loss()

                # 触发回调
                for callback in self.callbacks:
                    try:
                        callback(results)
                    except Exception:
                        pass

                # 打印摘要
                if results:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 监控扫描完成, "
                          f"分析 {len(results)} 只股票")

            except Exception as e:
                print(f"监控循环异常: {e}")

            # 等待下次轮询
            for _ in range(self._interval // 5):
                if not self._running:
                    break
                time.sleep(5)

    def _check_stop_loss(self):
        """检查持仓止损"""
        for code, pos in self.positions.items():
            if pos.shares <= 0:
                continue

            # 获取实时价格
            quote = self.fetcher.get_realtime_quote(code)
            if not quote:
                continue

            price = quote.get("price", 0)
            if price <= 0:
                continue

            # 更新持仓
            pos.current_price = price
            pos.market_value = pos.shares * price
            pos.profit_pct = (price - pos.avg_cost) / pos.avg_cost * 100
            pos.profit_amount = (price - pos.avg_cost) * pos.shares
            pos.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # 止损检查
            stop_loss = self.strategy_engine.params.get("stop_loss_pct", 0.05)
            if pos.profit_pct < -stop_loss * 100:
                self.alerts.append(Alert(
                    level="danger",
                    message=f"止损触发! {code} 亏损 {pos.profit_pct:.1f}%",
                    stock_code=code,
                    signal_type="stop_loss",
                    price=price,
                ))

            # 止盈检查
            take_profit = self.strategy_engine.params.get("take_profit_pct", 0.15)
            if pos.profit_pct > take_profit * 100:
                self.alerts.append(Alert(
                    level="info",
                    message=f"止盈提醒! {code} 盈利 {pos.profit_pct:.1f}%",
                    stock_code=code,
                    signal_type="take_profit",
                    price=price,
                ))

    def register_callback(self, callback: Callable):
        """注册回调函数"""
        self.callbacks.append(callback)

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            "running": self._running,
            "watchlist_count": len(self.watchlist),
            "position_count": len(self.positions),
            "alert_count": len(self.alerts),
            "recent_alerts": self.alerts[-10:] if self.alerts else [],
            "watchlist": self.watchlist,
            "positions": {k: v.__dict__ for k, v in self.positions.items()},
        }


if __name__ == "__main__":
    monitor = RealtimeMonitor()

    # 添加监控股票
    monitor.add_to_watchlist("000001")  # 平安银行
    monitor.add_to_watchlist("600519")  # 贵州茅台
    monitor.add_to_watchlist("000333")  # 美的集团

    # 分析单只
    result = monitor.analyze_stock("000001")
    print(json.dumps({k: v for k, v in result.items() if k != "technical"}, 
                     ensure_ascii=False, indent=2))

    # 扫描所有
    results = monitor.scan_watchlist()
    for r in results:
        print(f"\n{r['code']}: {r['signal']} (信心: {r['confidence']:.2f}) " 
              f"评分: {r.get('total_score', 0)} | {r.get('recommendation', '')}")