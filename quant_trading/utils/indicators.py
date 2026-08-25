"""
技术指标计算模块
使用ta库实现常用技术指标
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import ta
from ta.trend import (
    SMAIndicator, EMAIndicator, MACD, PSARIndicator,
    CCIIndicator, ADXIndicator
)
from ta.momentum import RSIIndicator, StochRSIIndicator, ROCIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice


class TechnicalIndicators:
    """技术指标计算器"""

    def __init__(self, df: pd.DataFrame = None):
        """
        参数:
            df: 包含open, high, low, close, volume列的DataFrame
        """
        self.df = df.copy() if df is not None else None

    def set_data(self, df: pd.DataFrame) -> 'TechnicalIndicators':
        """设置数据"""
        # 确保列名正确
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                if col.capitalize() in df.columns:
                    df[col] = df[col.capitalize()]
                elif col.upper() in df.columns:
                    df[col] = df[col.upper()]
        self.df = df.copy()
        return self

    # ========== 移动平均线 ==========

    def sma(self, window: int = 20, col: str = 'close') -> pd.Series:
        """简单移动平均线"""
        return SMAIndicator(close=self.df[col], window=window).sma_indicator()

    def ema(self, window: int = 20, col: str = 'close') -> pd.Series:
        """指数移动平均线"""
        return EMAIndicator(close=self.df[col], window=window).ema_indicator()

    def ma_crossover(self, short_window: int = 5, long_window: int = 20) -> pd.DataFrame:
        """均线金叉死叉信号"""
        df = pd.DataFrame()
        df['sma_short'] = self.sma(short_window)
        df['sma_long'] = self.sma(long_window)

        # 金叉: 短期上穿长期 -> 买入信号(1)
        # 死叉: 短期下穿长期 -> 卖出信号(-1)
        df['ma_signal'] = 0
        df.loc[(df['sma_short'] > df['sma_long']) &
                (df['sma_short'].shift(1) <= df['sma_long'].shift(1)), 'ma_signal'] = 1
        df.loc[(df['sma_short'] < df['sma_long']) &
                (df['sma_short'].shift(1) >= df['sma_long'].shift(1)), 'ma_signal'] = -1

        return df

    # ========== MACD ==========

    def macd(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> pd.DataFrame:
        """MACD指标"""
        macd_indicator = MACD(
            close=self.df['close'],
            window_fast=fast_period,
            window_slow=slow_period,
            window_sign=signal_period
        )
        df = pd.DataFrame()
        df['macd'] = macd_indicator.macd()
        df['macd_signal'] = macd_indicator.macd_signal()
        df['macd_hist'] = macd_indicator.macd_diff()

        # MACD金叉死叉信号
        df['macd_signal_cross'] = 0
        df.loc[(df['macd'] > df['macd_signal']) &
                (df['macd'].shift(1) <= df['macd_signal'].shift(1)), 'macd_signal_cross'] = 1
        df.loc[(df['macd'] < df['macd_signal']) &
                (df['macd'].shift(1) >= df['macd_signal'].shift(1)), 'macd_signal_cross'] = -1

        # MACD顶底背离信号简化处理
        df['macd_zero_cross'] = 0
        df.loc[(df['macd'] > 0) & (df['macd'].shift(1) <= 0), 'macd_zero_cross'] = 1
        df.loc[(df['macd'] < 0) & (df['macd'].shift(1) >= 0), 'macd_zero_cross'] = -1

        return df

    # ========== RSI ==========

    def rsi(self, window: int = 14) -> pd.DataFrame:
        """RSI相对强弱指标"""
        rsi_indicator = RSIIndicator(close=self.df['close'], window=window)
        df = pd.DataFrame()
        df['rsi'] = rsi_indicator.rsi()

        # RSI信号
        df['rsi_signal'] = 0
        # RSI超卖区间回升 -> 买入信号
        df.loc[df['rsi'] < 30, 'rsi_signal'] += 1
        # RSI超买区间回落 -> 卖出信号
        df.loc[df['rsi'] > 70, 'rsi_signal'] -= 1

        return df

    def stoch_rsi(self, window: int = 14) -> pd.DataFrame:
        """随机RSI指标"""
        stoch_rsi = StochRSIIndicator(close=self.df['close'], window=window)
        df = pd.DataFrame()
        df['stoch_rsi'] = stoch_rsi.stochrsi()
        df['stoch_rsi_k'] = stoch_rsi.stochrsi_k()
        df['stoch_rsi_d'] = stoch_rsi.stochrsi_d()

        df['stoch_rsi_signal'] = 0
        df.loc[(df['stoch_rsi_k'] > df['stoch_rsi_d']) &
               (df['stoch_rsi_k'].shift(1) <= df['stoch_rsi_d'].shift(1)) &
               (df['stoch_rsi_k'] < 0.2), 'stoch_rsi_signal'] = 1
        df.loc[(df['stoch_rsi_k'] < df['stoch_rsi_d']) &
               (df['stoch_rsi_k'].shift(1) >= df['stoch_rsi_d'].shift(1)) &
               (df['stoch_rsi_k'] > 0.8), 'stoch_rsi_signal'] = -1

        return df

    # ========== 布林带 ==========

    def bollinger(self, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
        """布林带指标"""
        bb_indicator = BollingerBands(
            close=self.df['close'],
            window=window,
            window_dev=n_std
        )
        df = pd.DataFrame()
        df['bb_hband'] = bb_indicator.bollinger_hband()
        df['bb_mband'] = bb_indicator.bollinger_mavg()
        df['bb_lband'] = bb_indicator.bollinger_lband()
        df['bb_width'] = (df['bb_hband'] - df['bb_lband']) / df['bb_mband']

        # 布林带信号
        df['bb_signal'] = 0
        # 价格突破下轨 -> 买入信号
        df.loc[self.df['close'] < df['bb_lband'], 'bb_signal'] += 1
        # 价格突破上轨 -> 卖出信号
        df.loc[self.df['close'] > df['bb_hband'], 'bb_signal'] -= 1

        return df

    # ========== 成交量指标 ==========

    def volume_ma(self, window: int = 20) -> pd.DataFrame:
        """成交量均线"""
        df = pd.DataFrame()
        df['volume_ma'] = SMAIndicator(
            close=self.df['volume'], window=window
        ).sma_indicator()
        df['volume_ratio'] = self.df['volume'] / df['volume_ma']
        return df

    def obv(self) -> pd.DataFrame:
        """能量潮OBV"""
        df = pd.DataFrame()
        obv = OnBalanceVolumeIndicator(
            close=self.df['close'],
            volume=self.df['volume']
        )
        df['obv'] = obv.on_balance_volume()
        df['obv_ema'] = self._ema(df['obv'], 20)
        return df

    def vwap(self) -> pd.Series:
        """成交量加权平均价"""
        vwap = VolumeWeightedAveragePrice(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            volume=self.df['volume']
        )
        return vwap.volume_weighted_average_price()

    # ========== CCI 顺势指标 ==========

    def cci(self, window: int = 20) -> pd.DataFrame:
        """CCI指标"""
        cci = CCIIndicator(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=window
        )
        df = pd.DataFrame()
        df['cci'] = cci.cci()

        df['cci_signal'] = 0
        df.loc[df['cci'] < -100, 'cci_signal'] += 1  # 超卖
        df.loc[df['cci'] > 100, 'cci_signal'] -= 1  # 超买
        return df

    # ========== ADX 平均方向指数 ==========

    def adx(self, window: int = 14) -> pd.DataFrame:
        """ADX指标 判断趋势强度"""
        adx = ADXIndicator(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=window
        )
        df = pd.DataFrame()
        df['adx'] = adx.adx()
        df['adx_pos'] = adx.adx_pos()
        df['adx_neg'] = adx.adx_neg()

        df['trend_strength'] = '弱趋势'
        df.loc[df['adx'] > 25, 'trend_strength'] = '强趋势'
        df.loc[df['adx'] > 50, 'trend_strength'] = '极强趋势'
        return df

    # ========== SAR指标 ==========

    def sar(self) -> pd.DataFrame:
        """抛物线SAR"""
        sar = PSARIndicator(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close']
        )
        df = pd.DataFrame()
        df['sar'] = sar.psar()
        df['psar_up'] = sar.psar_up()
        df['psar_down'] = sar.psar_down()

        df['sar_signal'] = 0
        # SAR从下转上 -> 买入信号
        df.loc[(df['psar_up'] == 0) & (df['psar_up'].shift(1) != 0), 'sar_signal'] = 1
        # SAR从上转下 -> 卖出信号
        df.loc[(df['psar_down'] == 0) & (df['psar_down'].shift(1) != 0), 'sar_signal'] = -1
        return df

    # ========== ATR波动率 ==========

    def atr(self, window: int = 14) -> pd.Series:
        """平均真实波幅"""
        return ta.volatility.average_true_range(
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            window=window
        )

    # ========== KDJ指标 ==========

    def kdj(self, fastk_period: int = 9, slowk_period: int = 3, slowd_period: int = 3) -> pd.DataFrame:
        """KDJ指标"""
        df = pd.DataFrame()

        # 计算RSV
        low_list = self.df['low'].rolling(fastk_period).min()
        high_list = self.df['high'].rolling(fastk_period).max()
        rsv = (self.df['close'] - low_list) / (high_list - low_list) * 100

        # 计算K, D, J
        df['k'] = rsv.ewm(alpha=1/slowk_period, adjust=False).mean()
        df['d'] = df['k'].ewm(alpha=1/slowd_period, adjust=False).mean()
        df['j'] = 3 * df['k'] - 2 * df['d']

        # KDJ信号
        df['kdj_signal'] = 0
        # KDJ金叉且在低位 -> 买入
        df.loc[(df['k'] > df['d']) & (df['k'].shift(1) <= df['d'].shift(1)) & (df['k'] < 50), 'kdj_signal'] = 1
        # KDJ死叉且在高位 -> 卖出
        df.loc[(df['k'] < df['d']) & (df['k'].shift(1) >= df['d'].shift(1)) & (df['k'] > 50), 'kdj_signal'] = -1
        return df

    # ========== 计算所有常用指标 ==========

    def calculate_all(
        self,
        params: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """计算所有常用技术指标并合并到原DataFrame"""
        if params is None:
            from config import DEFAULT_STRATEGY_PARAMS
            params = DEFAULT_STRATEGY_PARAMS

        if self.df is None:
            raise ValueError("请先设置数据")

        result = self.df.copy()

        # 均线
        ma_df = self.ma_crossover(
            short_window=params.get('ma_short', 5),
            long_window=params.get('ma_long', 20)
        )
        # 增加长期均线判断趋势
        result[f"sma{params.get('ma_trend', 60)}"] = self.sma(params.get('ma_trend', 60))
        result = pd.concat([result, ma_df], axis=1)

        # MACD
        macd_df = self.macd(
            fast_period=params.get('macd_fast', 12),
            slow_period=params.get('macd_slow', 26),
            signal_period=params.get('macd_signal', 9)
        )
        result = pd.concat([result, macd_df], axis=1)

        # RSI
        rsi_df = self.rsi(params.get('rsi_period', 14))
        result = pd.concat([result, rsi_df], axis=1)

        # 布林带
        boll_df = self.bollinger(
            window=params.get('bollinger_period', 20),
            n_std=params.get('bollinger_std', 2.0)
        )
        result = pd.concat([result, boll_df], axis=1)

        # KDJ
        kdj_df = self.kdj()
        result = pd.concat([result, kdj_df], axis=1)

        # CCI
        cci_df = self.cci()
        result = pd.concat([result, cci_df], axis=1)

        # SAR
        sar_df = self.sar()
        result = pd.concat([result, sar_df], axis=1)

        # ADX
        adx_df = self.adx()
        result = pd.concat([result, adx_df], axis=1)

        # 成交量指标
        vol_df = self.volume_ma(params.get('volume_ma_period', 20))
        result = pd.concat([result, vol_df], axis=1)

        # OBV
        obv_df = self.obv()
        result = pd.concat([result, obv_df], axis=1)

        # ATR
        result['atr'] = self.atr()

        # 价格涨跌幅
        result['daily_return'] = result['close'].pct_change()

        # 只删除关键指标列全为NaN的行，不删除部分指标因窗口期造成的NaN
        return result.iloc[max(60, params.get('ma_long', 20) + 5):].reset_index(drop=True)

    # 私有方法
    def _ema(self, series: pd.Series, window: int) -> pd.Series:
        return series.ewm(span=window, adjust=False).mean()