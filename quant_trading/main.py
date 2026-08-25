#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
量化交易分析系统 - 主入口
支持命令行模式和web模式
"""
import argparse
import sys
from pathlib import Path

# 添加路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_fetcher import StockDataFetcher
from utils.indicators import TechnicalIndicators
from strategies.combined_strategy import StrategyEngine
from utils.backtester import Backtester
from utils.realtime_engine import RealtimeMonitor
from utils.fundamental_analysis import FundamentalAnalyzer


def cli_analyze(stock_code: str):
    """命令行分析单只股票"""
    print(f"===== 分析股票: {stock_code} =====")

    fetcher = StockDataFetcher()
    # 基本面分析
    analyzer = FundamentalAnalyzer(fetcher)
    print("\n【基本面分析】")
    analysis = analyzer.comprehensive_analysis(stock_code)
    print(analyzer.get_stock_rating_text(analysis))

    # 获取历史数据
    print("\n【技术分析】")
    df = fetcher.get_historical_data(stock_code, period="daily", start_date="20240101")
    if df.empty:
        print("无法获取历史数据")
        return

    ti = TechnicalIndicators(df)
    df_with_indicators = ti.calculate_all()

    engine = StrategyEngine()
    signal = engine.get_signal(df_with_indicators)
    print(engine.get_signal_summary(df_with_indicators))

    # 回测
    print("\n【回测测试 (近1年)】")
    backtester = Backtester(initial_capital=100000)
    result = backtester.run(df_with_indicators)
    print(backtester.print_report(result))


def cli_backtest(stock_code: str, days: int):
    """命令行回测"""
    print(f"===== 回测: {stock_code}, {days}天 =====\n")

    fetcher = StockDataFetcher()
    df = fetcher.get_historical_data(
        stock_code, period="daily",
        start_date=None,  # 自动推算
        use_cache=True
    )

    if df.empty:
        print("获取数据失败")
        return

    ti = TechnicalIndicators(df)
    df_with_indicators = ti.calculate_all()

    backtester = Backtester(initial_capital=100000)
    result = backtester.run(df_with_indicators)
    print(backtester.print_report(result))


def cli_realtime(stock_codes: list):
    """启动实时监控"""
    print(f"===== 启动实时监控 =====")
    print(f"监控股票: {stock_codes}")

    monitor = RealtimeMonitor()
    for code in stock_codes:
        monitor.add_to_watchlist(code.strip())

    def callback(results):
        print(f"\n【扫描结果 {monitor.get_status()['timestamp']}】")
        for r in results:
            print(f"  {r['code']}: {r['signal']} "
                  f"(信心={r['confidence']:.2f}) 评分={r.get('total_score', 0)}")

    monitor.register_callback(callback)
    monitor.start_monitoring(interval=300)

    try:
        while True:
            status = monitor.get_status()
            alerts = status.get("recent_alerts", [])
            for alert in alerts:
                print(f"\n🚨 告警: {alert['message']} @ {alert['price']}")

            import time
            time.sleep(10)
    except KeyboardInterrupt:
        print("\n停止监控")
        monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(description="量化交易分析系统")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # analyze
    cmd_analyze = subparsers.add_parser("analyze", help="分析单只股票")
    cmd_analyze.add_argument("code", help="股票代码")

    # backtest
    cmd_backtest = subparsers.add_parser("backtest", help="回测策略")
    cmd_backtest.add_argument("code", help="股票代码")
    cmd_backtest.add_argument("--days", type=int, default=365, help="回测天数")

    # monitor
    cmd_monitor = subparsers.add_parser("monitor", help="实时监控")
    cmd_monitor.add_argument("codes", nargs="+", help="股票代码列表")

    # web
    cmd_web = subparsers.add_parser("web", help="启动Web仪表盘")

    args = parser.parse_args()

    if args.command == "analyze":
        cli_analyze(args.code)
    elif args.command == "backtest":
        cli_backtest(args.code, args.days)
    elif args.command == "monitor":
        cli_realtime(args.codes)
    elif args.command == "web":
        from streamlit.web import cli as stcli
        dashboard_path = str(PROJECT_ROOT / "visualization" / "dashboard.py")
        sys.argv = [
            "streamlit", "run",
            dashboard_path,
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ]
        stcli.main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()