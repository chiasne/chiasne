"""
Streamlit 量化交易仪表盘
提供实时行情、技术分析、交易信号、回测等功能
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime, timedelta
from typing import Optional

from data.data_fetcher import StockDataFetcher
from utils.indicators import TechnicalIndicators
from utils.fundamental_analysis import FundamentalAnalyzer
from strategies.combined_strategy import StrategyEngine
from utils.backtester import Backtester
from utils.realtime_engine import RealtimeMonitor

# 页面配置
st.set_page_config(
    page_title="量化交易系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 初始化
def init_session_state():
    if "fetcher" not in st.session_state:
        st.session_state.fetcher = StockDataFetcher()
    if "strategy_engine" not in st.session_state:
        st.session_state.strategy_engine = StrategyEngine()
    if "fundamental_analyzer" not in st.session_state:
        st.session_state.fundamental_analyzer = FundamentalAnalyzer(st.session_state.fetcher)
    if "monitor" not in st.session_state:
        st.session_state.monitor = RealtimeMonitor()
    if "stock_code" not in st.session_state:
        st.session_state.stock_code = "000001"
    if "stock_name" not in st.session_state:
        st.session_state.stock_name = ""

init_session_state()


def main():
    st.title("📊 量化交易分析系统")
    st.markdown("基于AKShare数据 + 多策略融合的实时交易决策系统")

    # 侧边栏
    with st.sidebar:
        st.header("🔍 股票选择")
        stock_code = st.text_input("输入股票代码", value=st.session_state.stock_code)

        # 搜索股票
        search_results = st.session_state.fetcher.search_stock(stock_code)
        if not search_results.empty:
            stock_options = search_results.apply(
                lambda x: f"{x['代码']} - {x['名称']}", axis=1
            ).tolist()
            selected = st.selectbox("选择股票", stock_options)
            if selected:
                code = selected.split(" - ")[0]
                name = selected.split(" - ")[1]
                st.session_state.stock_code = code
                st.session_state.stock_name = name
        else:
            st.warning("未找到匹配股票")

        st.divider()

        # 分析周期
        st.header("📅 分析参数")
        period_map = {
            "近1月": 30, "近3月": 90, "近6月": 180,
            "近1年": 365, "近2年": 730, "近3年": 1095
        }
        period = st.selectbox("数据周期", list(period_map.keys()), index=3)
        days = period_map[period]

        kline_period = st.selectbox(
            "K线周期",
            ["日线", "周线", "月线"],
            index=0
        )
        period_map_k = {"日线": "daily", "周线": "weekly", "月线": "monthly"}

        st.divider()

        # 页面选择
        st.header("📋 功能页面")
        page = st.radio(
            "选择功能",
            ["📈 行情分析", "💰 基本面分析", "🛠 策略回测", "🔔 实时监控", "📊 交易信号"]
        )

    # 主页面
    stock_code = st.session_state.stock_code
    stock_name = st.session_state.stock_name

    if page == "📈 行情分析":
        show_market_analysis(stock_code, stock_name, days, period_map_k[kline_period])
    elif page == "💰 基本面分析":
        show_fundamental_analysis(stock_code, stock_name)
    elif page == "🛠 策略回测":
        show_backtest(stock_code, stock_name, days)
    elif page == "🔔 实时监控":
        show_realtime_monitor()
    elif page == "📊 交易信号":
        show_trading_signals(stock_code, stock_name, days, period_map_k[kline_period])


def show_market_analysis(code: str, name: str, days: int, kline_period: str):
    """行情分析页面"""
    st.header(f"📈 {name or code} 行情分析")

    # 获取数据
    with st.spinner("获取数据中..."):
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
        df = st.session_state.fetcher.get_historical_data(
            code, period=kline_period, start_date=start_date
        )

    if df.empty:
        st.error("获取数据失败，请检查股票代码")
        return

    # 计算指标
    ti = TechnicalIndicators(df)
    df_with_indicators = ti.calculate_all()

    # 实时行情
    col1, col2, col3, col4, col5 = st.columns(5)
    quote = st.session_state.fetcher.get_realtime_quote(code)
    if quote:
        change_color = "green" if quote.get("change_pct", 0) >= 0 else "red"
        col1.metric("当前价格", f"{quote.get('price', 0):.2f}",
                     f"{quote.get('change_pct', 0):+.2f}%")
        col2.metric("最高", f"{quote.get('high', 0):.2f}")
        col3.metric("最低", f"{quote.get('low', 0):.2f}")
        col4.metric("成交量", f"{quote.get('volume', 0):,}")
        col5.metric("换手率", f"{quote.get('turnover_rate', 0):.2f}%")

    # K线图
    st.subheader("K线图")
    fig = create_kline_chart(df_with_indicators, code)
    st.plotly_chart(fig, use_container_width=True)

    # 技术指标图表
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("MACD")
        fig_macd = create_macd_chart(df_with_indicators)
        st.plotly_chart(fig_macd, use_container_width=True)
    with col2:
        st.subheader("RSI")
        fig_rsi = create_rsi_chart(df_with_indicators)
        st.plotly_chart(fig_rsi, use_container_width=True)

    # 数据显示
    with st.expander("查看原始数据"):
        display_cols = [c for c in df_with_indicators.columns
                       if c not in ['sma_short', 'sma_long', 'ma_signal']]
        st.dataframe(
            df_with_indicators[display_cols].tail(20).round(2),
            use_container_width=True
        )


def show_fundamental_analysis(code: str, name: str):
    """基本面分析页面"""
    st.header(f"💰 {name or code} 基本面分析")

    with st.spinner("分析中..."):
        analysis = st.session_state.fundamental_analyzer.comprehensive_analysis(code)

    if "error" in analysis:
        st.error(analysis["error"])
        return

    # 综合评分卡
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("综合评分", f"{analysis['total_score']:.1f}/100")
    col2.metric("评级", analysis["overall_rating"])
    col3.metric("当前价格", f"{analysis['current_price']:.2f}")
    col4.metric("市值(亿)", f"{analysis['market_cap_billion']:.2f}")

    # 各维度分析
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📐 估值分析")
        v = analysis["valuation"]
        st.info(f"PE: {v['pe']:.2f} → {v['pe_level']} (评分: {v['pe_score']}/100)")
        st.info(f"PB: {v['pb']:.2f} → {v['pb_level']} (评分: {v['pb_score']}/100)")
        st.metric("估值评分", f"{v['valuation_score']:.1f}/100")

        st.subheader("📊 盈利能力")
        p = analysis["profitability"]
        st.info(f"ROE: {p['roe']:.2f}% → {p['profitability_level']} (评分: {p['profitability_score']}/100)")

    with col2:
        st.subheader("💧 流动性")
        l = analysis["liquidity"]
        st.info(f"换手率: {l['turnover']:.2f}% → {l['liquidity_level']} (评分: {l['liquidity_score']}/100)")

        st.subheader("📏 市值规模")
        s = analysis["size"]
        st.info(f"分类: {s['size_label']} (评分: {s['size_score']}/100)")

    # 建议
    st.subheader("💡 投资建议")
    if analysis['total_score'] >= 70:
        st.success(f"✅ {analysis['recommendation']}")
    elif analysis['total_score'] >= 45:
        st.warning(f"⚠️ {analysis['recommendation']}")
    else:
        st.error(f"❌ {analysis['recommendation']}")


def show_backtest(code: str, name: str, days: int):
    """策略回测页面"""
    st.header(f"🛠 {name or code} 策略回测")

    col1, col2 = st.columns([2, 1])
    with col1:
        initial_capital = st.number_input("初始资金(元)", value=100000, step=10000)
    with col2:
        backtest_days = st.selectbox(
            "回测周期",
            ["近1年", "近2年", "近3年"],
            index=0
        )
        days_map = {"近1年": 365, "近2年": 730, "近3年": 1095}

    if st.button("🚀 开始回测", type="primary"):
        with st.spinner("回测中..."):
            start_date = (datetime.now() - timedelta(days=days_map[backtest_days])).strftime("%Y%m%d")
            df = st.session_state.fetcher.get_historical_data(
                code, period="daily", start_date=start_date
            )

            if not df.empty:
                ti = TechnicalIndicators(df)
                df_with_indicators = ti.calculate_all()

                backtester = Backtester(initial_capital=initial_capital)
                result = backtester.run(df_with_indicators)

                # 显示回测结果
                display_backtest_results(result, df_with_indicators)


def display_backtest_results(result, df):
    """显示回测结果"""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总收益率", f"{result.total_return_pct:.2f}%",
                 f"基准: {result.buy_hold_return:.2f}%")
    col2.metric("年化收益率", f"{result.annual_return:.2f}%")
    col3.metric("最大回撤", f"{result.max_drawdown:.2f}%", delta_color="inverse")
    col4.metric("夏普比率", f"{result.sharpe_ratio:.2f}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总交易次数", result.total_trades)
    col2.metric("胜率", f"{result.win_rate:.1%}")
    col3.metric("盈亏比", f"{result.profit_factor:.2f}")
    col4.metric("最终资金", f"¥{result.final_capital:,.2f}")

    # 资金曲线
    if result.equity_curve:
        st.subheader("资金曲线")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=result.equity_curve,
            mode='lines',
            name='策略收益',
            line=dict(color='blue', width=2)
        ))
        # 买入持有曲线
        buy_hold = df['close'].values[50:] / df['close'].values[50] * 100000
        fig.add_trace(go.Scatter(
            y=buy_hold[:len(result.equity_curve)],
            mode='lines',
            name='买入持有',
            line=dict(color='gray', width=1, dash='dash')
        ))
        fig.update_layout(
            title="策略 vs 基准",
            xaxis_title="交易日",
            yaxis_title="资金(元)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    # 交易记录
    if result.trade_records:
        st.subheader("交易记录")
        records_df = pd.DataFrame([
            {
                "日期": t.date,
                "操作": t.action,
                "价格": t.price,
                "盈亏%": f"{t.profit_pct:+.2f}%" if t.profit_pct else "-",
                "总资产": f"{t.balance:,.0f}",
            }
            for t in result.trade_records
        ])
        # 颜色标记
        def color_action(val):
            if val == "buy":
                return "color: red"
            elif val == "sell":
                return "color: green"
            return ""
        styled = records_df.style.applymap(color_action, subset=["操作"])
        st.dataframe(styled, use_container_width=True, hide_index=True)


def show_realtime_monitor():
    """实时监控页面"""
    st.header("🔔 实时监控")

    # 添加监控股票
    col1, col2 = st.columns([3, 1])
    with col1:
        new_code = st.text_input("添加股票代码到监控列表", placeholder="例如: 000001")
    with col2:
        if st.button("添加", use_container_width=True):
            if new_code:
                # 验证股票是否存在
                search = st.session_state.fetcher.search_stock(new_code)
                if not search.empty:
                    st.session_state.monitor.add_to_watchlist(new_code)
                    st.success(f"已添加 {new_code} 到监控列表")
                    st.rerun()
                else:
                    st.error("股票代码不存在")

    # 监控列表
    st.subheader("监控列表")
    watchlist = st.session_state.monitor.watchlist
    if watchlist:
        cols = st.columns(len(watchlist))
        for i, code in enumerate(watchlist):
            with cols[i]:
                if st.button(f"❌ {code}", key=f"del_{code}"):
                    st.session_state.monitor.remove_from_watchlist(code)
                    st.rerun()

        # 扫描按钮
        if st.button("🔄 立即扫描", type="primary"):
            with st.spinner("扫描中..."):
                results = st.session_state.monitor.scan_watchlist()
                if results:
                    st.success("扫描完成!")
                    for r in results:
                        signal = r.get("signal", "hold")
                        emoji = "🟢" if signal == "buy" else ("🔴" if signal == "sell" else "⚪")
                        confidence = r.get("confidence", 0)
                        rec = r.get("recommendation", "持有观察")
                        st.info(f"{emoji} {r['code']}: {signal.upper()} "
                                f"(信心: {confidence:.0%}) | {rec}")
    else:
        st.info("监控列表为空，请添加股票")

    # 监控启动/停止
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ 启动后台监控", type="primary", use_container_width=True):
            if watchlist:
                st.session_state.monitor.start_monitoring(interval=60)
                st.success("后台监控已启动")
            else:
                st.warning("请先添加监控股票")
    with col2:
        if st.button("⏹ 停止监控", use_container_width=True):
            st.session_state.monitor.stop_monitoring()
            st.warning("监控已停止")

    # 告警信息
    if st.session_state.monitor.alerts:
        st.subheader("最近告警")
        for alert in st.session_state.monitor.alerts[-10:]:
            emoji = {"info": "ℹ️", "warning": "⚠️", "danger": "🚨"}.get(alert.level, "📌")
            st.warning(f"{emoji} [{alert.timestamp}] {alert.message}")


def show_trading_signals(code: str, name: str, days: int, kline_period: str):
    """交易信号页面"""
    st.header(f"📊 {name or code} 交易信号分析")

    with st.spinner("分析中..."):
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
        df = st.session_state.fetcher.get_historical_data(
            code, period=kline_period, start_date=start_date
        )

    if df.empty:
        st.error("获取数据失败")
        return

    ti = TechnicalIndicators(df)
    df_with_indicators = ti.calculate_all()

    # 获取信号
    signal = st.session_state.strategy_engine.get_signal(df_with_indicators)
    detailed = st.session_state.strategy_engine.get_detailed_report(df_with_indicators)

    # 主信号
    signal_color = {
        "buy": "🟢 买入", "sell": "🔴 卖出", "hold": "⚪ 持有"
    }.get(signal["signal"], "⚪ 持有")

    st.subheader(f"当前信号: {signal_color}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("当前价格", f"{signal['current_price']:.2f}")
    col2.metric("买入信心", f"{signal['buy_confidence']:.0%}")
    col3.metric("卖出信心", f"{signal['sell_confidence']:.0%}")
    col4.metric("更新时间", signal.get("timestamp", ""))

    if signal.get("reason"):
        st.info(f"💡 信号原因: {signal['reason']}")

    # 策略投票详情
    st.subheader("📋 各策略信号")
    votes = signal.get("details", {}).get("strategy_votes", {})
    if votes:
        cols = st.columns(len(votes))
        for i, (strategy_name, vote) in enumerate(votes.items()):
            with cols[i]:
                vote_emoji = {"buy": "🟢", "sell": "🔴", "hold": "⚪"}.get(vote, "⚪")
                st.metric(strategy_name, f"{vote_emoji} {vote}")

    # 买卖点标记K线图
    st.subheader("买卖点标记")
    fig = create_signal_chart(df_with_indicators, code)
    st.plotly_chart(fig, use_container_width=True)

    # 详细策略报告
    with st.expander("详细策略报告"):
        for name, sr in detailed.get("strategy_breakdown", {}).items():
            st.write(f"**{name}**: 信号={sr['signal']}, 信心={sr['confidence']:.2f}")
            if sr.get("indicators"):
                st.json(sr["indicators"])


# ========== 图表辅助函数 ==========

def create_kline_chart(df: pd.DataFrame, code: str) -> go.Figure:
    """创建K线图"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f"{code} K线图", "成交量", "MACD"),
    )

    # K线
    fig.add_trace(go.Candlestick(
        x=df['date'],
        open=df['open'], high=df['high'],
        low=df['low'], close=df['close'],
        name="K线",
        increasing_line_color='red', decreasing_line_color='green',
    ), row=1, col=1)

    # 均线
    for ma_col, color, name in [
        ('sma_short', 'blue', 'MA5'),
        ('sma_long', 'orange', 'MA20'),
    ]:
        if ma_col in df.columns:
            fig.add_trace(go.Scatter(
                x=df['date'], y=df[ma_col],
                mode='lines', name=name,
                line=dict(color=color, width=1),
            ), row=1, col=1)

    # 布林带
    if 'bb_hband' in df.columns:
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['bb_hband'],
            mode='lines', name='上轨',
            line=dict(color='gray', width=0.5, dash='dash'),
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['bb_lband'],
            mode='lines', name='下轨',
            line=dict(color='gray', width=0.5, dash='dash'),
            fill='tonexty', fillcolor='rgba(128,128,128,0.1)',
            showlegend=False,
        ), row=1, col=1)

    # 成交量
    colors = ['red' if row['close'] >= row['open'] else 'green'
              for _, row in df.iterrows()]
    fig.add_trace(go.Bar(
        x=df['date'], y=df['volume'],
        name='成交量', marker_color=colors,
    ), row=2, col=1)

    # MACD
    if 'macd' in df.columns:
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['macd'],
            mode='lines', name='MACD', line=dict(color='blue', width=1),
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['macd_signal'],
            mode='lines', name='信号', line=dict(color='orange', width=1),
        ), row=3, col=1)
        # 柱状图
        colors = ['red' if v >= 0 else 'green' for v in df['macd_hist']]
        fig.add_trace(go.Bar(
            x=df['date'], y=df['macd_hist'],
            name='MACD柱', marker_color=colors,
        ), row=3, col=1)

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=700,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode='x unified',
    )
    return fig


def create_macd_chart(df: pd.DataFrame) -> go.Figure:
    """创建MACD图表"""
    fig = go.Figure()
    if 'macd' in df.columns:
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['macd'],
            mode='lines', name='MACD', line=dict(color='blue')
        ))
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['macd_signal'],
            mode='lines', name='信号线', line=dict(color='orange')
        ))
        colors = ['red' if v >= 0 else 'green' for v in df['macd_hist']]
        fig.add_trace(go.Bar(
            x=df['date'], y=df['macd_hist'],
            name='柱状图', marker_color=colors
        ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
    return fig


def create_rsi_chart(df: pd.DataFrame) -> go.Figure:
    """创建RSI图表"""
    fig = go.Figure()
    if 'rsi' in df.columns:
        fig.add_trace(go.Scatter(
            x=df['date'], y=df['rsi'],
            mode='lines', name='RSI', line=dict(color='purple')
        ))
        # 超买超卖线
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5)
        fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.3)
    fig.update_layout(
        height=300, margin=dict(l=20, r=20, t=20, b=20),
        yaxis_range=[0, 100]
    )
    return fig


def create_signal_chart(df: pd.DataFrame, code: str) -> go.Figure:
    """创建买卖点标记图"""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
    )

    # K线
    fig.add_trace(go.Candlestick(
        x=df['date'],
        open=df['open'], high=df['high'],
        low=df['low'], close=df['close'],
        name="K线",
        increasing_line_color='red', decreasing_line_color='green',
    ), row=1, col=1)

    # 均线
    for ma_col, color, name in [
        ('sma_short', 'blue', 'MA5'),
        ('sma_long', 'orange', 'MA20'),
    ]:
        if ma_col in df.columns:
            fig.add_trace(go.Scatter(
                x=df['date'], y=df[ma_col],
                mode='lines', name=name,
                line=dict(color=color, width=1),
            ), row=1, col=1)

    # 买卖点标记
    buy_signals = df[df['ma_signal'] == 1]
    sell_signals = df[df['ma_signal'] == -1]

    if not buy_signals.empty:
        fig.add_trace(go.Scatter(
            x=buy_signals['date'], y=buy_signals['close'],
            mode='markers', name='买入信号',
            marker=dict(symbol='triangle-up', size=12, color='red'),
        ), row=1, col=1)

    if not sell_signals.empty:
        fig.add_trace(go.Scatter(
            x=sell_signals['date'], y=sell_signals['close'],
            mode='markers', name='卖出信号',
            marker=dict(symbol='triangle-down', size=12, color='green'),
        ), row=1, col=1)

    # 成交量
    colors = ['red' if row['close'] >= row['open'] else 'green'
              for _, row in df.iterrows()]
    fig.add_trace(go.Bar(
        x=df['date'], y=df['volume'],
        name='成交量', marker_color=colors,
    ), row=2, col=1)

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=600,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    return fig


if __name__ == "__main__":
    main()