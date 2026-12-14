# 导入体验样例

两份文件均为明确构造的合成电池数据，仅用于软件验证与学习，不代表实验室实测结果。由 `scripts/create_m2b_samples.py` 固定 seed=0 生成。

- `synthetic_features.csv`：20 个实体，选择 ID=`cell_id`、目标=`cycle_life`，其余三列作特征。
- `synthetic_cycles.xlsx`：选择 `cycles` 工作表，ID=`cell_id`、循环=`cycle`、容量=`capacity_mah`，单位 **mAh**，目标=`cycle_life`；观测窗 N=100，额定容量填写 **1.1 Ah**。另有说明工作表。

每个实体只进入一个固定划分，16 个训练／4 个测试；训练部分再做五折交叉验证。`sample_05` 的第 40 圈人为加入容量尖峰，便于体验诊断和去尖峰分支。
