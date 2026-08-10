"""
Custom Handler that only calculates 12 selected factors.
These factors are: IC>0, gain_rank<=50, split_rank<=50
"""

import numpy as np
import pandas as pd
from typing import List, Tuple

from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import Processor
from qlib.utils import get_callable_kwargs

# 筛选出的12个因子配置
# 基于之前的分析结果
SELECTED_FACTORS = [
    "RESI5",    # 5日趋势残差
    "STD20",    # 20日波动率
    "STD30",    # 30日波动率
    "STD10",    # 10日波动率
    "STD60",    # 60日波动率
    "STD5",     # 5日波动率
    "BETA60",   # 60日Beta
    "KLEN",     # K线长度
    "HIGH0",    # 最高价位置
    "RSV30",    # 30日RSV
    "RSQR60",   # 60日RSQ
    "ROC5",     # 5日收益率
]

class Custom12FactorHandler(DataHandlerLP):
    """
    自定义Handler，只计算12个筛选后的因子
    
    使用方法：
    在配置中指定：
    {
        "class": "Custom12FactorHandler",
        "module_path": "custom_12factor_handler",
        "kwargs": {...}
    }
    """
    
    def __init__(self, **kwargs):
        # 先设置选中的因子
        self.selected_factors = SELECTED_FACTORS
        super().__init__(**kwargs)
    
    def get_feature_config(self) -> Tuple[list, list]:
        """
        返回特征和标签的配置
        
        Returns:
            (feature_cols, label_cols)
        """
        feature_cols = self._build_feature_expressions()
        label_cols = ["Ref($close, -2) / Ref($close, -1) - 1"]
        return feature_cols, label_cols
    
    def _build_feature_expressions(self) -> List[str]:
        """构建12个因子的表达式"""
        expressions = []
        
        for factor in self.selected_factors:
            expr = self._get_factor_expression(factor)
            expressions.append(expr)
        
        return expressions
    
    def _get_factor_expression(self, factor: str) -> str:
        """
        获取每个因子的Qlib表达式
        
        Qlib表达式规范:
        - 字段: $close, $open, $high, $low, $volume
        - 函数: 大写开头
        - 引用历史数据: Ref($close, 5) 或 $close.shift(5)
        """
        
        if factor == "RESI5":
            # 5日趋势残差: Close - 5日移动平均（简化版）
            return "$close - MEAN($close, 5)"
        
        elif factor == "STD5":
            return "STD($close, 5)"
        
        elif factor == "STD10":
            return "STD($close, 10)"
        
        elif factor == "STD20":
            return "STD($close, 20)"
        
        elif factor == "STD30":
            return "STD($close, 30)"
        
        elif factor == "STD60":
            return "STD($close, 60)"
        
        elif factor == "BETA60":
            # 60日波动率标准化
            return "STD($close, 60) / MEAN($close, 60)"
        
        elif factor == "KLEN":
            # K线实体 / 昨日收盘价
            return "($high - $low) / REF($open, 1)"
        
        elif factor == "HIGH0":
            # 振幅 / 收盘价
            return "($high - $low) / $close"
        
        elif factor == "RSV30":
            # 30日RSV
            return "($close - MIN($low, 30)) / (MAX($high, 30) - MIN($low, 30))"
        
        elif factor == "RSQR60":
            # 60日收益率平方（简化版趋势强度）
            return "POWER(($close - REF($close, 60)) / REF($close, 60), 2)"
        
        elif factor == "ROC5":
            # 5日收益率
            return "($close - REF($close, 5)) / REF($close, 5)"
        
        else:
            raise ValueError(f"Unknown factor: {factor}")

# 兼容Qlib的处理器
class DropColProcessor(Processor):
    """删除指定列的处理器"""
    
    def __init__(self, cols=None, fields_group=None):
        self.cols = cols or []
        self.fields_group = fields_group
    
    def __call__(self, df):
        if self.cols:
            return df.drop(columns=[c for c in self.cols if c in df.columns], errors="ignore")
        return df

def create_12factor_task():
    """创建12因子任务配置"""
    
    task = {
        "model": {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "colsample_bytree": 0.8879,
                "learning_rate": 0.0421,
                "subsample": 0.8789,
                "lambda_l1": 205.6999,
                "lambda_l2": 580.9768,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 20,
                "verbosity": -1,
                "num_boost_round": 1000,
                "early_stopping_rounds": 50,
            },
        },
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Custom12FactorHandler",
                    "module_path": "custom_12factor_handler",
                    "kwargs": {
                        "instruments": "csi300",
                        "start_time": "2008-01-01",
                        "end_time": "2020-08-01",
                    },
                },
                "segments": {
                    "train": ("2008-01-01", "2014-12-31"),
                    "valid": ("2015-01-01", "2016-12-31"),
                    "test": ("2017-01-01", "2020-08-01"),
                },
            },
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,
            "benchmark": "SH000300",
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
            "strategy": {
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": None,
                    "dataset": None,
                    "topk": 50,
                    "n_drop": 5,
                },
            },
        },
    }
    
    return task

if __name__ == "__main__":
    print("Custom12FactorHandler 定义完成")
    print(f"选中的12个因子: {SELECTED_FACTORS}")
