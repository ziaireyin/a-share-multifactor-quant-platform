"""
qlib 官方示例: workflow_by_code.py 的本地化副本
=================================================
原始路径: D:\\量化\\qlib\\examples\\workflow_by_code.py

修改:
  1. provider_uri 指向我们已下载的数据 (D:/量化/qlib_data/cn_data)
  2. 跳过自动下载 (我们已经下好)

这个脚本演示 qlib 的"代码方式"研究流程:
  - 数据集: Alpha158 (158 个因子, 基于 OHLCV 价量)
  - 模型:   LightGBM (机构最常用 baseline)
  - 股池:   沪深 300
  - 策略:   TopkDropout (每天买预测分前 50 名, 替换 5 只)
  - 回测:   2017-01-01 ~ 2020-08-01
  - 成本:   开仓 5 bp, 平仓 15 bp (千分之 1.5)
"""

import time

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config, flatten_dict
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, PortAnaRecord, SigAnaRecord
from qlib.tests.config import CSI300_BENCH, CSI300_GBDT_TASK


def stage(step, total, title):
    print(f"\n[{step}/{total}] {title}")
    return time.time()


def done(start_time):
    print(f"完成，用时 {time.time() - start_time:.1f} 秒")


if __name__ == "__main__":
    # 指向我们已下好的 A 股数据
    provider_uri = "D:/量化/qlib_data/cn_data"

    # Windows 兼容性修复: 禁用 joblib 并行 (Windows 上 joblib 并行有内存分配 bug)
    import os
    os.environ['NUMEXPR_MAX_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'

    total_stages = 7

    t = stage(1, total_stages, "初始化 Qlib")
    qlib.init(provider_uri=provider_uri, region=REG_CN)
    done(t)

    # 1. 加载预设的"沪深 300 + LightGBM"任务配置
    #    包含: dataset = Alpha158, model = LightGBM, train/valid/test 切分
    t = stage(2, total_stages, "创建模型和数据集对象")
    task = CSI300_GBDT_TASK.copy()
 
    task["model"]["kwargs"]["max_depth"] = 6
    task["model"]["kwargs"]["num_leaves"] = 100
    task["model"]["kwargs"]["num_boost_round"] = 2000
    task["model"]["kwargs"]["early_stopping_rounds"] = 50
 
    model = init_instance_by_config(task["model"])
    dataset = init_instance_by_config(task["dataset"])
    done(t)

    # 2. 回测配置
    port_analysis_config = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",          # 日频调仓
                "generate_portfolio_metrics": True,
            },
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": (model, dataset),
                "topk": 50,                       # 持仓 50 只
                "n_drop": 5,                      # 每天替换 5 只
            },
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,                 # 1 亿初始资金
            "benchmark": CSI300_BENCH,            # 沪深 300 指数
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,         # 涨跌停阈值 9.5%
                "deal_price": "close",            # 收盘价成交
                "open_cost": 0.0005,              # 开仓成本 5 bp
                "close_cost": 0.0015,             # 平仓成本 15 bp (含印花税)
                "min_cost": 5,                    # 单笔最低 5 元手续费
            },
        },
    }

    # 3. 看一眼训练数据长什么样 (可选)
    t = stage(3, total_stages, "准备训练集样例")
    example_df = dataset.prepare("train")
    print(example_df.head())
    print(f"训练集 shape: {example_df.shape}")
    done(t)

    # 4. 启动 mlflow experiment, 训练 + 回测
    with R.start(experiment_name="workflow_demo"):
        R.log_params(**flatten_dict(task))

        t = stage(4, total_stages, "训练 LightGBM 模型，最多 1000 轮，50 轮无提升会提前停止")
        evals_result = {}
        model.fit(dataset, verbose_eval=20, evals_result=evals_result)
        if getattr(model, "model", None) is not None:
            print(f"实际训练树数量: {model.model.num_trees()}")
            print(f"best_iteration: {model.model.best_iteration}")
        R.save_objects(**{"params.pkl": model})
        done(t)

        # 5. 生成预测信号
        recorder = R.get_recorder()
        t = stage(5, total_stages, "生成预测信号 pred.pkl / label.pkl")
        sr = SignalRecord(model, dataset, recorder)
        sr.generate()
        done(t)

        # 6. 信号分析 (IC, Rank IC 等)
        t = stage(6, total_stages, "信号分析 IC / Rank IC")
        sar = SigAnaRecord(recorder)
        sar.generate()
        done(t)

        # 7. 组合回测
        t = stage(7, total_stages, "组合回测")
        par = PortAnaRecord(recorder, port_analysis_config, "day")
        par.generate()
        done(t)

    print("\n=== 全部完成! 报告保存在 mlruns/ 目录 ===")