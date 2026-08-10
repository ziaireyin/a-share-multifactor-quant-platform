"""
快速测试：验证12因子Handler能正常工作
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from custom_12factor_handler import create_12factor_task, SELECTED_FACTORS

print("="*60)
print("12因子Handler测试")
print("="*60)
print(f"\n选中的12个因子:")
for i, f in enumerate(SELECTED_FACTORS, 1):
    print(f"  {i:2d}. {f}")

print("\n【1】初始化QLib...")
qlib.init(provider_uri="D:/量化/qlib_data/cn_data", region=REG_CN)
print("✓ 初始化完成")

print("\n【2】创建数据集...")
task = create_12factor_task()
dataset = init_instance_by_config(task["dataset"])
print("✓ 数据集创建完成")

print("\n【3】加载训练数据...")
train_df = dataset.prepare("train", col_set="feature")
print(f"✓ 训练数据加载完成")
print(f"  样本数: {len(train_df)}")
print(f"  特征数: {len(train_df.columns)}")
print(f"  特征名: {list(train_df.columns)}")

print("\n【4】加载标签...")
label_df = dataset.prepare("train", col_set="label")
print(f"✓ 标签加载完成")
print(f"  样本数: {len(label_df)}")
print(f"  标签列: {list(label_df.columns)}")

print("\n【5】检查数据完整性...")
print(f"  特征缺失值: {train_df.isnull().sum().sum()}")
print(f"  标签缺失值: {label_df.isnull().sum().sum()}")
print(f"  特征均值范围: [{train_df.mean().min():.4f}, {train_df.mean().max():.4f}]")
print(f"  特征标准差范围: [{train_df.std().min():.4f}, {train_df.std().max():.4f}]")

print("\n【6】测试集数据...")
test_df = dataset.prepare("test", col_set="feature")
print(f"✓ 测试数据加载完成")
print(f"  样本数: {len(test_df)}")
print(f"  特征数: {len(test_df.columns)}")

print("\n" + "="*60)
print("测试通过！12因子Handler工作正常")
print("="*60)
print("\n下一步：可以运行 workflow_12factors.py 进行完整训练")
