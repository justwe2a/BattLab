# MATR 首轮实验协议核对

版本 v2。公开版附实验协议和划分清单，运行方法见[数据准备](../environment/PUBLIC_SETUP.md)。

## 1. 首轮目标与对照对象

沿用用户决定：先从早期循环预测总循环寿命，再扩展持续更新的 RUL。首轮已复现 **BatteryML MATR-1 variance 基线的计算行为**，使用 CPU 线性回归；不把它直接称为 Severson 2019 原论文完整复现，也不将其命名为动态 RUL 模型。

上游来源：[microsoft/BatteryML](https://github.com/microsoft/BatteryML)，锁定提交 `2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd`。电芯划分见[上游记录](../../configs/upstream/batteryml.lock.json)。

原论文：[Severson 等，Nature Energy 2019](https://doi.org/10.1038/s41560-019-0356-8)。论文全文需自行获取。论文描述前 100 圈、额定容量 80% EOL，以及 41 训练/43 主测试/40 次测试；论文模型开发包含 elastic net 和交叉验证。当前 BatteryML 配置使用普通线性回归并在主测试中排除一个电芯，因此不能混报来源或数字。

## 2. 从源码确认的计算规则

| 项目 | 锁定上游实际行为 | 本项目处理 |
|---|---|---|
| 数据划分 | 固定 41 训练；主测试列表原 43，移除 b2c1 后 42；次测试 40 | 首轮仅主测试；完整 ID 锁定，不重新随机切分 |
| 跨批续接 | b2c7/8/9/15/16 分别续接 b1c0/1/2/3/4，之后跳过这些 b2 电芯 | 保留续接规则，不能视为独立实体 |
| 预处理循环 | 跳过 raw cycles 键 0；raw 键 k 写入 cycle_number=k，处理后列表下标为 k−1 | 原始键、处理后下标、cycle_number、summary.cycle 分别保存 |
| 特征窗口 | critical_cycles=[2,9,99]；variance 只使用列表下标 9 和 99，即 raw 键 10 和 100 | 已实测对应 summary 圈号 11/101；保留兼容窗口并明确披露 |
| 曲线 | 优先用原始 Qdlin；配置 interp_dims=1000 | 核对实际长度，参数存在不代表该路径重新插值 |
| 特征计算 | 两条 Qdlin 相减；默认 smooth=True；smooth 实际返回滑动中位数 meds；去 NaN；log10(torch.var + 1e−8) | 保留官方行为并记录，不擅自“修复”滤波结果；非有限特征被官方替换为 0，要记录发生的电芯 |
| 标签阈值 | max(该圈 Qd) ≤ 1.1 Ah × 0.8 = 0.88 Ah | 基于额定容量；不是首圈容量的 80% |
| 标签计数 | label 从 1 起，每遍历一个处理后循环加 1，首次到阈值即停 | 没有减去 N；标签类名 RUL 不能作为剩余寿命语义依据 |
| 无 EOL | 默认 pad_eol=True，遍历结束再加 1；标签 ≤100 置 NaN | 单列是否真实观察到 EOL；填补标签只能作兼容值，不冒充真实失效时间 |
| 样本过滤 | Task 构建时按 NaN 标签过滤特征/标签，原始 cell 列表不同时过滤 | 必须导出掩码并映射实体 ID；41/42 是过滤前数量，不能静默少样本 |
| 模型 | sklearn LinearRegression，带截距 | 单一固定基线，不调参、不搜索模型 |
| 特征变换 | 训练集拟合 ZScore，再变换训练/测试 | 测试数据不参与拟合 |
| 标签变换 | 自然对数，再训练集拟合 ZScore | 与特征 log10 区分；评估时逆变换到循环数 |
| 指标 | RMSE、MAE、MAPE | 前两项单位为圈；MAPE 源码返回比例，展示百分比时乘 100 |

源码定位（链接固定提交）：[MATR 预处理](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/preprocess/preprocess_MATR.py)、[划分](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/train_test_split/MATR_split.py)、[标签](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/label/rul.py)、[特征](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/feature/severson.py)、[数据变换与评估](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/data/databundle.py)、[模型](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/models/rul_predictors/linear_regression.py)。

## 3. 真实循环与 EOL 核验

83 个电芯全部完成逐圈 Qd 核验，summary 长度与曲线数一致；逐圈 max(Qd) 与 summary.QDischarge 完全相等。

| raw key | 官方处理后下标 | summary 圈号 |
|---:|---:|---:|
| 0 | 删除 | 1 |
| 9 | 8 | 10 |
| 10 | 9 | 11 |
| 99 | 98 | 100 |
| 100 | 99 | 101 |

官方 variance 实际取记录圈号 11/101，不是严格按 summary 定义的 10/100。本轮为保持官方基线一致沿用该窗口，全部模型的容量特征也不超出记录圈号 101。Batch 1 的首条记录为容量 0 的占位；Batch 2 首条为有效放电。续接段 key 0 必须保留，不能再次删除。

42 个 Batch 2 电芯在文件内观察到 0.88 Ah EOL；41 个 Batch 1 电芯使用官方末记录 +1 标签，所有标签与原始 cycle_life 加实际续接长度一致。补齐标签是公开基准目标，不能当作实际观测到的失效时刻。首轮不输出动态 RUL。

真实异常：b1c18 第 40 圈容量 2.8840845 Ah；b1c0 第 12 圈 1.5390544 Ah。保留在特征和报告中，没有事后删除样本或修正预测。

## 4. 数据范围与存储实测

2026-11-28 对官方链接执行 HEAD，均返回 HTTP 200 和 application/octet-stream。此处仅核对远端声明大小，未下载正文，尚无数据内容哈希。

| 批次 | 文件名 | Content-Length（字节） | 本轮 |
|---|---|---:|---|
| 1 | MATR_batch_20170512.mat | 3,025,320,241 | 下载 |
| 2 | MATR_batch_20170630.mat | 2,007,331,155 | 下载 |
| 3 | MATR_batch_20180412.mat | 3,236,690,412 | 次测试留待扩展 |
| 4 | MATR_batch_20190124.mat | 2,601,295,745 | CLO 不纳入首轮 |

前两批合计 5,032,651,396 字节，约 4.69 GiB；四批合计约 10.12 GiB。官方 `download MATR` 和 `preprocess MATR` 默认面向四批；预处理把所有批次加载入内存，后续 Task/Pipeline 又保留整套原始电芯并写缓存。本机不能仅靠“线性模型很小”假设整条链路低内存。

推荐只下载主测试所需前两批，逐电芯读取并保留必要结果，复用官方特征/标签/变换/模型。适配器属于**工程改动**，需要提交明确差异与小样本等价性证据；通过前不得声称已复现官方基线。上游 checkout 不修改，适配代码与测试放项目自身目录，源数据/上游对象不直接暴露为平台接口。若等价性或内存约束无法满足，暂停并报告，不能偷偷缩短寿命数据或删除难处理电芯。

## 5. 已执行四模型比较

固定 seed=0、41 训练/42 测试，所有拟合只使用训练集。Dummy 为原尺度训练均值；Variance Linear 使用单一官方 log 方差特征，目标为自然对数 + 训练集样本 ZScore，预测用 exp 逆变换；Ridge 使用 StandardScaler/alpha=1；XGBoost 使用固定常规参数，两者共用 12 维放电曲线/早期容量特征，原尺度训练。

指标由独立脚本读取各模型 predictions.csv 重算 RMSE、MAE、MAPE(%)，保留负预测和异常。模型参数、全部 Top-5 误差、资源、索引对照和五个续接电芯的真实长度见报告及 artifacts/m1_baseline。本轮没有测试集调参。

源码调用链仍是公式依据；本轮使用 NumPy/scikit-learn 实现计算协议，不依赖 PyTorch 导入或逐阶段审批。
