# Windows 环境复现清单

本机验证环境为 Windows 64 位、Python 3.13.4、Node 24.22.3、npm 12.2.3。Python 直接依赖按里程碑固定版本，前端使用 apps/web/package-lock.json。

| 环境 | 安装入口 |
| --- | --- |
| CPU 数据与 Web 核心 | requirements-cpu.txt，包含科学计算、FastAPI 和表格导入 |
| CPU 增量建模与解释 | 在核心环境补装 LightGBM 4.7.0 与 SHAP 0.54.1 |
| 完整 CUDA 环境 | 先安装 PyTorch 2.11.0+cu128，再装 requirements-m4a.txt，包含文本模型、Qdrant 客户端和 SHAP |
| 前端 | npm ci --prefix apps/web，随后 npm --prefix apps/web run build |
| 原生检索服务 | 将 Windows qdrant.exe 放入 .tools/qdrant/，服务监听 127.0.0.1 |

~~~powershell
py -3.13 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-cpu.txt
.venv/Scripts/python.exe -m pip install lightgbm==4.7.0 shap==0.54.1
.venv/Scripts/python.exe -m pip check
~~~

RTX 5070 完整路径如下。CPU 最小安装适用于常规建模与 Web。GPU 检索、GPU 建模和本地 RoBERTa 路由均依赖对应的 PyTorch 与模型资产。

~~~powershell
.venv/Scripts/python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements-m4a.txt
.venv/Scripts/python.exe -m pip check
~~~

首次启动前请按[安装说明](PUBLIC_SETUP.md)构建前端。

| 路径 | 用途 |
| --- | --- |
| data/raw/matr/ | MATR_batch_20170512.mat 与 MATR_batch_20170630.mat |
| data/raw/ev_zhang2023/ | battery_brand2.tar.gz 与 battery_brand3.tar.gz，来源见 [EV 协议](../protocols/M4B_FAULT_DATA_SCOUT.md) |
| data/processed/、artifacts/feature_cache/ | 特征及预处理缓存 |
| data/knowledge/、data/qdrant_storage/、kb/ | 检索索引、文献与机理出处 |
| cache/models/、artifacts/models/router/ | 模型缓存与冻结路由 |
| artifacts/m2a/ | 工作台数据库、预测、图表、报告和导入快照 |
| artifacts/m1_baseline/ 至 artifacts/m7b/ | 各里程碑的历史证据和复算输入 |

启停脚本从自身位置定位项目，Qdrant 和模型缓存随项目根解析。将项目放在 D 盘会让缓存留在 D 盘。Windows venv 含解释器路径，移动后按清单重建。
