# BattLab 安装与发布

## Windows x64 上运行

安装 Python 3.13（可用 `py -3.13` 调用）与 Node.js 24（含 npm）。在项目根目录运行下列命令。项目可以放在任意可写目录，移动到另一台设备后在新目录重新安装依赖。

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
powershell -ExecutionPolicy Bypass -File scripts/start_battlab.ps1 -CpuOnly -OpenBrowser
~~~

首次安装从 Python 与 npm 软件仓库下载依赖。启动后打开[工作台](http://127.0.0.1:8000)，保持本地模式，点击「用样例跑一次」预览合成 CSV，或按[演示指南](../DEMO_GUIDE.md)导入自己的 CSV 或 Excel。确认映射后，用推荐起点创建方案并确认运行。在右栏查看指标、打开图表或生成 HTML/Markdown 报告。此流程无需 NVIDIA GPU、Qdrant、模型权重或 DeepSeek API Key。端口被占用时，在启动命令后添加 `-Port 18000`，并打开对应地址。

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/stop_battlab.ps1 -CpuOnly
~~~

### 更新已有工作台

更新代码前，先等当前任务结束并停止相应服务。启动脚本会复用已有的 `apps/web/dist`，所以更新前端后请在项目根目录执行 `npm.cmd --prefix apps/web run build`。本项目目录自带 npm 时可用 `.\.tools\npm.cmd` 代替 `npm.cmd`。如果依赖清单也有变化，直接重新运行 `scripts/setup_windows.ps1`，它会安装依赖并构建前端。之后按原来的启动方式重启并刷新页面。保留原有的 `data` 和 `artifacts` 目录。

工作台监听回环地址，按单机单用户方式使用。Windows x64 是验证环境。AppContainer 自定义代码和原生服务启停依赖 Windows。

源码从含空格的独立目录解压验证。两份样例各运行 Dummy、Ridge 和 XGBoost，六份预测的指标均通过独立重算，HTML 和 Markdown 均可下载。离线验证记录的 DeepSeek 调用为 0。

## 按需准备完整能力

| 能力 | 准备方式 |
| --- | --- |
| MATR 总寿命、RUL 与 SOH | 按 [MATR 协议](../protocols/MATR_BASELINE.md) 获取两批 `.mat`，也可运行 `scripts/fetch_matr.ps1` 下载至 `data/raw/matr/`。首次执行 `.venv/Scripts/python.exe scripts/run_m1_baselines.py --prepare-only` 生成工作台特征与循环审计。 |
| Zhang 2023 EV | 从 [EV 数据源记录](../protocols/M4B_FAULT_DATA_SCOUT.md) 获取两个官方归档，放入 `data/raw/ev_zhang2023/`。安装 [PyTorch 环境](M8_RUNTIME.md) 以读取官方归档中的序列化数据。只读取可信官方发布文件。首次在项目根目录执行下方缓存生成命令。 |
| LightGBM 与 SHAP | 运行 `.venv/Scripts/python.exe -m pip install lightgbm==4.7.0 shap==0.54.1`。 |
| GPU 检索及文献知识库 | 参照 [环境复现清单](M8_RUNTIME.md)  配置 CUDA PyTorch、原生 Qdrant、模型权重和本地资料。配置完成后使用普通启动命令启用 Qdrant 和预热。 |
| CPU 学习型路由 | 权重留在本地，公开版缺少权重时使用规则，训练代码见 `scripts/train_router.py`，需自备已获授权的语料和基座模型。常规样例模型命令可走内置规则。 |
| DeepSeek 对话、定制代码生成及专家评审 | 将 `.env.example` 复制为 `.env`，填入自己的密钥，再切换到 DeepSeek。请求按账户计费。 |

~~~powershell
.venv/Scripts/python.exe -c "import sys; sys.path.insert(0, 'src'); from battlab.datasets.ev_fault import audit_all; print([(a['brand'], a['vehicles']) for a in audit_all()])"
~~~

## 本机数据和公开源码

- 运行产生的 SQLite、上传快照、图表、代码记录和报告放在 `artifacts/`。原始数据和向量库放在 `data/`，模型位于 `cache/` 和 `artifacts/models/`。这些目录仅在本机使用。公开数据目录只保留随附的合成样例及说明。
- 不要用自己的数据覆盖受 Git 跟踪的样例。上传文件请通过工作台导入。已有实验中的报告可能含设备路径、代码或样本标识，分享前请单独检查。
- 可选知识库只随附来源清单、术语和机理种子。自行确认文献许可后，使用 `scripts/archive_resources.py` 准备目录和文本。另备本地模型及原生 Qdrant，再运行 `scripts/build_kb.py`。完整论文、下载元数据、索引和私人审核记录不随包分发。
- 路由训练集含历史提问，未随包分发。公开版的实验和样例不依赖该语料。使用自备数据训练时请保留语义组隔离。不要直接公开本机路由样本。
- 不要提交 `.env`。DeepSeek 模式可能发送用户问题和必要的上下文；未获授权的数据请保持本地模式。第三方模型、论文、数据及软件分别遵守来源方许可。
