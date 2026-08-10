# A股多因子量化选股研究平台

本项目是一套面向 A 股市场的多因子量化研究原型，覆盖 **数据采集、因子构建、单因子有效性检验、多因子模型合成、信号分析与组合回测** 的完整研究流程。

项目以东方财富 Choice 量化 API（EmQuantAPI）作为数据源，结合 Microsoft Qlib 的 Alpha158 技术因子库与自建基本面因子，使用 LightGBM 完成多因子非线性合成，并通过 Qlib workflow 输出 IC、Rank IC、特征重要性和组合回测指标。

> 注：本仓库仅包含研究代码与脱敏后的实验结果说明，不包含 Choice 账号、原始行情数据、Qlib 本地数据集或 MLflow 大文件产物。

## 项目亮点

- **端到端研究闭环**：覆盖数据获取、因子处理、单因子检验、模型训练、信号生成、组合回测。
- **A 股真实场景**：支持全 A 股/指数成分股池，基于日频量价与基本面数据构建研究面板。
- **多源因子体系**：接入 Qlib Alpha158 技术因子，并扩展 EP、BP、ROEAVG、LN_MV、REV1M 等基本面/反转类因子。
- **因子有效性分析**：计算单因子 Rank IC、ICIR、正向胜率，并结合 LightGBM gain/split importance 评估因子贡献。
- **机器学习合成**：使用 LightGBM 对 158+ 因子进行非线性建模，支持树深度、叶子数、迭代轮数等参数实验。
- **可解释回测输出**：通过 Qlib `SignalRecord`、`SigAnaRecord`、`PortAnaRecord` 生成预测信号、IC 分析和组合回测报告。

## 项目结构

```text
quant_platform/
├── fetch_factors_v2.py              # Choice API 截面因子采集：EP/BP/ROE/SIZE/REV1M
├── fetch_panel.py                   # 月频/日频面板数据采集，支持动态股池
├── backtest.py                      # 自建简化回测逻辑
├── ic_check.py                      # 自建因子 IC 检验脚本
├── qlib_demo/
│   ├── workflow_demo.py             # Qlib Alpha158 + LightGBM + 回测主流程
│   ├── inspect_workflow_result.py   # 读取 MLflow 结果，输出模型和回测分析
│   ├── inspect_factor_ic.py         # Alpha158 单因子 IC 检验
│   ├── inspect_factor_model_summary.py # IC + gain + split 综合因子分析
│   ├── factor_ic_positive.csv       # 单因子 IC 正向结果样例
│   ├── factor_model_summary.csv     # 因子综合排名结果样例
│   └── workflow_12factors*.py       # 筛选因子实验原型
└── README.md
```

## 研究流程

```text
Choice / Qlib 数据源
        ↓
股票池与量价/基本面数据获取
        ↓
Alpha158 技术因子 + 自建基本面因子
        ↓
去极值、标准化、缺失值处理
        ↓
单因子 IC / Rank IC / ICIR 检验
        ↓
LightGBM 多因子合成
        ↓
预测信号 pred.pkl 与真实标签 label.pkl
        ↓
TopK-Dropout 组合回测
        ↓
年化收益、信息比率、最大回撤等绩效评估
```

## 核心实验结果

基于 Qlib 官方 `CSI300_GBDT_TASK` 配置，本项目完成了 Alpha158 + LightGBM 的基准实验。

### 信号质量

| 指标 | 数值 | 含义 |
|---|---:|---|
| IC | 0.04993 | 预测分数与未来收益的横截面相关性 |
| Rank IC | 0.05151 | 预测排序与未来收益排序的相关性 |
| ICIR | 0.40117 | IC 均值 / IC 标准差 |
| Rank ICIR | 0.41965 | Rank IC 均值 / Rank IC 标准差 |

### 回测表现（扣交易成本后超额收益）

| 指标 | 数值 |
|---|---:|
| 年化超额收益 | 12.72% |
| 信息比率 | 1.446 |
| 最大回撤 | -6.62% |

### 参数实验示例

在保守型小树实验中，将 LightGBM 参数调整为：

```python
max_depth = 6
num_leaves = 100
num_boost_round = 500
early_stopping_rounds = 50
```

实验结果：

| 指标 | 基准模型 | 小树模型 |
|---|---:|---:|
| IC | 0.04993 | 0.05085 |
| Rank IC | 0.05151 | 0.05272 |
| 年化超额收益（扣成本） | 12.72% | 11.68% |
| 信息比率 | 1.446 | 1.368 |
| 最大回撤 | -6.62% | -9.75% |

结论：小树模型的 IC 略高，但组合回测收益与回撤表现弱于基准模型，说明信号相关性并不完全等价于组合层面的交易表现。

## 重点因子发现

结合单因子 IC、LightGBM gain importance 和 split importance，筛选出一组较稳定的候选核心因子：

```text
RESI5, STD20, STD30, STD10, STD60, STD5,
BETA60, KLEN, HIGH0, RSV30, RSQR60, ROC5
```

这些因子主要集中在短中期波动率、趋势残差、K 线形态和反转类信号上。

## 环境要求

建议使用 Python 3.10。

核心依赖：

```text
pyqlib
lightgbm
pandas
numpy
scipy
mlflow
matplotlib
```

如需使用 Choice 数据采集脚本，还需要本地安装东方财富 Choice 客户端及 `EmQuantAPI`，并设置环境变量：

```powershell
$env:CHOICE_USERNAME="your_username"
$env:CHOICE_PASSWORD="your_password"
```

## 运行方式

### 1. 运行 Qlib 基准实验

请先准备 Qlib 本地数据，例如：

```text
D:/量化/qlib_data/cn_data
```

然后执行：

```powershell
python qlib_demo/workflow_demo.py
```

### 2. 查看模型与回测结果

```powershell
python qlib_demo/inspect_workflow_result.py
```

### 3. 计算单因子 IC

```powershell
python qlib_demo/inspect_factor_ic.py
```

### 4. 综合分析因子重要性

```powershell
python qlib_demo/inspect_factor_model_summary.py
```

## 数据与合规说明

- 本仓库不包含 Choice 原始数据、Qlib 本地行情库或 MLflow 模型产物。
- Choice 账号密码通过环境变量读取，不应写入源码。
- 回测结果仅用于研究展示，不构成任何投资建议。

## 后续计划

- 将 Choice 数据层、Qlib 数据层和模型训练层进一步模块化。
- 完善行业与市值中性化处理。
- 增加等权、ICIR 加权、LightGBM 三种合成方式的统一对比接口。
- 增加参数搜索与实验报告自动生成。
- 增加 Streamlit/React 可视化看板。
