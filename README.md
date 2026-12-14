# BattLab

BattLab 是面向锂电池寿命预测与故障诊断的交互式 AI 实验与学习工作台。用自然语言提出实验，确认方案后运行，再用分支、图表和报告比较预处理、模型、阈值及自定义代码的影响。

- **实验设计**覆盖 MATR 总寿命、动态 RUL、未来 SOH、EV 车辆级故障和导入表格。按电芯或车辆分组，正式指标从落盘预测独立重算。
- **分析与学习**包含 SHAP 归因、扰动与预测区间、本地文献和机理、开发期专家评审。报告保留实验数据、出处和待验证推断。
- **原生运行**使用 Windows Python .venv、FastAPI、SQLite 和 React。AppContainer 与 Job Object 隔离自定义算法。原生 Qdrant 与 RTX 5070 加速检索，双头 RoBERTa 路由在 CPU 上运行。

## 快速开始

在 Windows x64 上安装 Python 3.13 和 Node.js 24（含 npm）。克隆仓库或解压源码包，在项目根目录执行以下命令。首次安装需要联网获取依赖。随后可用 CPU 离线运行样例实验。

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
powershell -ExecutionPolicy Bypass -File scripts/start_battlab.ps1 -CpuOnly -OpenBrowser
~~~

打开 [本地工作台](http://127.0.0.1:8000)，保持本地模式。新安装可点「用样例跑一次」，预览[合成特征表](data/samples/synthetic_features.csv)并确认导入。点击「建立一组可信的寿命基线」，确认方案后运行五折验证。点指标行查看诊断，或在画布顶部导出报告。完整步骤见[演示指南](docs/DEMO_GUIDE.md)。

也可以选择「导入我的表格」上传 CSV 或 [Excel 循环摘要样例](data/samples/synthetic_cycles.xlsx)。若编号有前导零，请把 Excel 编号列存为文本。报告包含全部分支，分享前请检查源码、调试日志与本机路径。

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/stop_battlab.ps1 -CpuOnly
~~~

回访实验时，勾选「跨分支」，切换评估集后点击指标行即可查看原运行的诊断。窄屏下从「实验与分支」打开历史。更新已有工作台请先[重新构建前端](docs/environment/PUBLIC_SETUP.md#更新已有工作台)。

[安装与数据准备](docs/environment/PUBLIC_SETUP.md) 说明了 MATR、Zhang 2023 EV、Qdrant/GPU 与 DeepSeek 的按需配置。发布包提供源码和合成样例，首次启动自动创建本机数据库。下面的实证来自项目历史验证，复算需要对应证据文件。

## 实证速览

| 场景 | 独立复算结果 |
| --- | --- |
| MATR 留出电芯 | Ridge 原始容量 RMSE 2389.80 圈，去尖峰后 96.64 圈 |
| 本地检索 | 混合＋重排 Recall@5 1.0000、MRR@10 0.9314，冻结评测工程资料隔离率 100% |
| 本地路由 | CPU 平均 72.73 ms，新增显存 0 字节，冻结测试集联合准确率 84.26% |
| BattBench | 原始 pass@1 为 15/26 对 2/26，勘误后为 18/26 对 2/26，核心 pass-all-3 为 6/8 对 0/8 |

平台面向离线科研和学习。EV 真值为车辆级正常或异常，分品牌结果适用于已见品牌。归因和专家建议仍需实验验证，受控演进在线版本为 rel_v1。

## 公开版内容

- [架构与实测摘要](docs/FINAL_DELIVERY.md) · [五分钟上手](docs/DEMO_GUIDE.md) · [安装和数据隔离](docs/environment/PUBLIC_SETUP.md)
- 附工作台源码、合成 CSV / Excel、公开数据接入脚本、领域术语及机理种子、BattBench 与检索评测定义。初次启动为独立空库。
- 安装后在项目根目录运行 `.\.venv\Scripts\python.exe scripts/run_tests.py --full`，验证公开版随附的离线测试。完整研究评测另需真实数据、检索服务、模型和授权，部分会产生 API 费用。
- 工作台面向单机使用。请将密钥放在未跟踪的 `.env`，不要把上传数据、实验数据库、个人会话或导出报告提交到公开仓库。
