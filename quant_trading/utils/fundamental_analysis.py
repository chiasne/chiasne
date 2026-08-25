"""
基本面分析模块
用于评估股票基本盘，估值、财务健康状况
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from data.data_fetcher import StockDataFetcher


class FundamentalAnalyzer:
    """基本面分析器"""

    def __init__(self, fetcher: StockDataFetcher = None):
        self.fetcher = fetcher or StockDataFetcher()

    def analyze_pe_pb(self, pe: float, pb: float) -> Dict[str, Any]:
        """
        分析PE/PB估值水平
        返回估值等级: 低估/合理/高估
        """
        result = {
            "pe": pe,
            "pb": pb,
            "pe_level": "",
            "pb_level": "",
            "valuation_score": 0,
            "valuation_rating": "",
        }

        # PE估值
        if pe <= 0:
            result["pe_level"] = "亏损/特殊"
            result["pe_score"] = 50
        elif pe < 10:
            result["pe_level"] = "低估"
            result["pe_score"] = 90
        elif pe < 20:
            result["pe_level"] = "合理偏低"
            result["pe_score"] = 70
        elif pe < 30:
            result["pe_level"] = "合理偏高"
            result["pe_score"] = 40
        elif pe < 50:
            result["pe_level"] = "高估"
            result["pe_score"] = 20
        else:
            result["pe_level"] = "严重高估"
            result["pe_score"] = 10

        # PB估值
        if pb <= 0:
            result["pb_level"] = "负资产/特殊"
            result["pb_score"] = 30
        elif pb < 1:
            result["pb_level"] = "破净低估"
            result["pb_score"] = 85
        elif pb < 2:
            result["pb_level"] = "合理"
            result["pb_score"] = 70
        elif pb < 4:
            result["pb_level"] = "合理偏高"
            result["pb_score"] = 50
        elif pb < 8:
            result["pb_level"] = "高估"
            result["pb_score"] = 30
        else:
            result["pb_level"] = "严重高估"
            result["pb_score"] = 10

        result["valuation_score"] = (result["pe_score"] + result["pb_score"]) / 2

        if result["valuation_score"] >= 75:
            result["valuation_rating"] = "低估"
        elif result["valuation_score"] >= 50:
            result["valuation_rating"] = "合理"
        elif result["valuation_score"] >= 30:
            result["valuation_rating"] = "高估"
        else:
            result["valuation_rating"] = "严重高估"

        return result

    def analyze_roe(self, roe: float) -> Dict[str, Any]:
        """分析ROE盈利能力"""
        result = {
            "roe": roe,
            "profitability_level": "",
            "profitability_score": 0,
        }

        if roe <= 0:
            result["profitability_level"] = "亏损"
            result["profitability_score"] = 0
        elif roe < 5:
            result["profitability_level"] = "较差"
            result["profitability_score"] = 30
        elif roe < 10:
            result["profitability_level"] = "一般"
            result["profitability_score"] = 50
        elif roe < 15:
            result["profitability_level"] = "良好"
            result["profitability_score"] = 75
        elif roe < 20:
            result["profitability_level"] = "优秀"
            result["profitability_score"] = 90
        else:
            result["profitability_level"] = "卓越"
            result["profitability_score"] = 100

        return result

    def analyze_turnover(self, turnover: float) -> Dict[str, Any]:
        """分析换手率流动性"""
        result = {
            "turnover": turnover,
            "liquidity_level": "",
            "liquidity_score": 0,
        }

        if turnover < 0.5:
            result["liquidity_level"] = "极低流动性"
            result["liquidity_score"] = 30
        elif turnover < 2:
            result["liquidity_level"] = "低流动性"
            result["liquidity_score"] = 50
        elif turnover < 5:
            result["liquidity_level"] = "适中流动性"
            result["liquidity_score"] = 80
        elif turnover < 10:
            result["liquidity_level"] = "高流动性"
            result["liquidity_score"] = 90
        else:
            result["liquidity_level"] = "超高流动性/热门"
            result["liquidity_score"] = 70

        return result

    def analyze_market_cap(self, market_cap: float) -> Dict[str, Any]:
        """市值规模分析"""
        result = {
            "market_cap": market_cap,
            "size_label": "",
            "size_score": 0,
        }

        # 市值单位: 亿元
        mc_billion = market_cap / 1e8

        if mc_billion < 50:
            result["size_label"] = "微盘股"
            result["size_score"] = 40
        elif mc_billion < 200:
            result["size_label"] = "小盘股"
            result["size_score"] = 50
        elif mc_billion < 500:
            result["size_label"] = "中盘股"
            result["size_score"] = 70
        elif mc_billion < 1000:
            result["size_label"] = "大盘股"
            result["size_score"] = 85
        else:
            result["size_label"] = "超大盘股"
            result["size_score"] = 95

        return result

    def comprehensive_analysis(self, stock_code: str) -> Dict[str, Any]:
        """综合基本面分析"""
        # 获取基本面数据
        funda_data = self.fetcher.get_fundamentals(stock_code)

        if not funda_data:
            return {"error": "获取基本面数据失败"}

        # 各维度分析
        pe = funda_data.get("pe", 0)
        pb = funda_data.get("pb", 0)
        roe = funda_data.get("roe", 0)
        turnover = funda_data.get("turnover_rate", 0)
        market_cap = funda_data.get("market_cap", 0)
        name = funda_data.get("name", stock_code)
        current_price = funda_data.get("price", 0)
        change_pct = funda_data.get("change_pct", 0)

        valuation = self.analyze_pe_pb(pe, pb)
        profitability = self.analyze_roe(roe)
        liquidity = self.analyze_turnover(turnover)
        size = self.analyze_market_cap(market_cap)

        # 综合评分
        total_score = (
            valuation["valuation_score"] * 0.35 +
            profitability["profitability_score"] * 0.35 +
            liquidity["liquidity_score"] * 0.15 +
            size["size_score"] * 0.15
        )

        # 综合评级
        if total_score >= 75:
            overall_rating = "优秀"
            recommendation = "基本面优质，适合中长期配置"
        elif total_score >= 60:
            overall_rating = "良好"
            recommendation = "基本面稳健，可关注"
        elif total_score >= 45:
            overall_rating = "一般"
            recommendation = "基本面一般，谨慎参与"
        else:
            overall_rating = "较差"
            recommendation = "基本面较差，建议回避"

        result = {
            "stock_code": stock_code,
            "stock_name": name,
            "current_price": current_price,
            "change_pct": change_pct,
            "market_cap_billion": market_cap / 1e8,
            "valuation": valuation,
            "profitability": profitability,
            "liquidity": liquidity,
            "size": size,
            "total_score": round(total_score, 2),
            "overall_rating": overall_rating,
            "recommendation": recommendation,
            "raw_data": funda_data,
        }

        return result

    def get_stock_rating_text(self, analysis: Dict[str, Any]) -> str:
        """生成基本面评级文本报告"""
        if "error" in analysis:
            return f"分析失败: {analysis['error']}"

        text = f"""
===== {analysis['stock_name']} ({analysis['stock_code']}) 基本面分析 =====
当前价格: {analysis['current_price']:.2f}  涨跌幅: {analysis['change_pct']:.2f}%
总市值: {analysis['market_cap_billion']:.2f} 亿元

【估值分析】
PE: {analysis['valuation']['pe']:.2f} -> {analysis['valuation']['pe_level']}
PB: {analysis['valuation']['pb']:.2f} -> {analysis['valuation']['pb_level']}
估值评分: {analysis['valuation']['valuation_score']:.1f}/100 ({analysis['valuation']['valuation_rating']})

【盈利能力】
ROE: {analysis['profitability']['roe']:.2f}% -> {analysis['profitability']['profitability_level']}
盈利能力评分: {analysis['profitability']['profitability_score']:.1f}/100

【流动性】
换手率: {analysis['liquidity']['turnover']:.2f}% -> {analysis['liquidity']['liquidity_level']}
流动性评分: {analysis['liquidity']['liquidity_score']:.1f}/100

【市值规模】
分类: {analysis['size']['size_label']}
规模评分: {analysis['size']['size_score']:.1f}/100

==========
综合评分: {analysis['total_score']:.1f}/100
评级: {analysis['overall_rating']}
建议: {analysis['recommendation']}
"""
        return text.strip()


if __name__ == "__main__":
    analyzer = FundamentalAnalyzer()
    result = analyzer.comprehensive_analysis("000001")
    print(analyzer.get_stock_rating_text(result))