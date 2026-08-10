"""实验A - 简化版"""
import os
os.environ['NUMEXPR_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK, CSI300_BENCH
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord
import mlflow

print("实验A: max_depth=6, num_leaves=100, num_boost_round=500")
qlib.init(provider_uri="D:/量化/qlib_data/cn_data", region=REG_CN, mongo_db=False)

task = CSI300_GBDT_TASK.copy()
task["model"]["kwargs"]["num_leaves"] = 100
task["model"]["kwargs"]["max_depth"] = 6
task["model"]["kwargs"]["num_boost_round"] = 500
task["model"]["kwargs"]["early_stopping_rounds"] = 50
task["model"]["kwargs"]["seed"] = 42

print("加载数据...")
dataset = init_instance_by_config(task["dataset"])

print("训练模型...")
model = init_instance_by_config(task["model"])
model.fit(dataset)

booster = model.model
print(f"实际训练树: {booster.num_trees()}")

port_analysis_config = {
    "executor": {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor", "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}},
    "strategy": {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy.signal_strategy", "kwargs": {"signal": None, "topk": 50, "n_drop": 5}},
    "backtest": {"start_time": "2017-01-01", "end_time": "2020-08-01", "account": 100000000, "benchmark": CSI300_BENCH, "exchange_kwargs": {"freq": "day", "limit_threshold": 0.095, "deal_price": "close", "open_cost": 0.0005, "close_cost": 0.0015, "min_cost": 5}},
}
port_analysis_config["strategy"]["kwargs"]["signal"] = (model, dataset)

try:
    mlflow.end_run()
except:
    pass

with R.start(experiment_name="exp_A_simple"):
    recorder = R.get_recorder()
    R.save_objects(**{"params.pkl": model})
    SignalRecord(model, dataset, recorder).generate()
    SigAnaRecord(recorder).generate()
    PortAnaRecord(recorder, port_analysis_config, "day").generate()
    print(f"完成! run_id: {recorder.id}")

print("\n查看结果请用: inspect_workflow_result.py")
