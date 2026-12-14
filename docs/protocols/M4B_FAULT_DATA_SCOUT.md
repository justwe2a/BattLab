# M4-B 故障数据源侦察

核对日期：2026-12-01。仅查询官方论文、仓库、发布 API 与 HTTP HEAD；没有下载故障数据包。

## 接入建议

优先准备 Zhang 2023 的 **brand3 单品牌车辆级异常检测**，再用 CH-BatteryGen 做**明确标注为合成数据的多分类实验**。两者不合并成绩：前者检验真实车辆泛化，后者研究指定故障类别。下载权限、实际字段和实体标识在 M4-B 首个文件读取时再核对，不能把充电片段随机拆分当车辆划分。

## Zhang 等，Nature Communications 2023

[官方论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10517941/)；[作者代码与格式说明](https://github.com/962086838/Battery_fault_detection_NC_github)；[Figshare 发布元数据](https://api.figshare.com/v2/articles/23659323)。发布的是处理后数据，原始车辆数据受隐私限制；覆盖 347 辆车、超过 69 万充电片段。许可由发布 API 明确给出 **CC BY 4.0**。

| 文件 | 压缩字节数 | 官方入口 | 本机 HEAD |
|---|---:|---|---|
| battery_brand3.tar.gz | 55,469,605 | [下载](https://ndownloader.figshare.com/files/41519169) | 403 |
| battery_brand2.tar.gz | 236,920,600 | [下载](https://ndownloader.figshare.com/files/41519265) | 403 |
| battery_brand1.tar.gz | 1,191,991,306 | [下载](https://ndownloader.figshare.com/files/41520222) | 403 |

总压缩体积 **1,484,381,511 字节（约 1.38 GiB）**。元数据可以读取，但本机 HEAD 被拒，不能据此断言浏览器 GET 下载也一定不可用，也未尝试大文件 GET。

作者说明包内 `.pkl` 保存“充电时序、元数据”二元组，`column.pkl` 提供列名；元数据含故障标签、车辆号、充电片段号和里程；`label` 目录存车辆号与异常标签。**标签主要是车辆级正常/异常**，来自驾驶员报告及工程师确认。论文提及析锂、温度及电压异常等确认依据，不等于每段数据都有故障类型、严重度或准确发生时间。M4-B 不应把同一故障车辆的所有历史片段解释为故障已经发生。

单机建议：brand3 压缩包约 52.90 MiB，逐车辆读取并缓存片段特征；先查车辆类别计数，再固定车辆级训练、校准、测试。压缩体积不是解压内存，禁止一次性加载三品牌所有片段。首次适配读取可信官方 pickle 后立即转规范 Parquet；不复刻作者过时 CUDA 环境。

## CH-BatteryGen

[官方仓库与使用条款](https://github.com/CH-BatteryGen/dataset-warehouse)；[v1.0 发布](https://github.com/CH-BatteryGen/dataset-warehouse/releases/tag/v1.0.0)；[发布 API](https://api.github.com/repos/CH-BatteryGen/dataset-warehouse/releases)。这是**基于真实车辆数据生成的合成数据**，不是 1,000 辆真实车的故障真值。涵盖 LFP/NCM，类别为正常、高内阻、低容量、自放电。

| 文件 | 字节数 | 本机 HEAD |
|---|---:|---|
| V1.0.7z | 386,457,534 | 200，Content-Length 一致 |
| faults.details.-.LFP.batteries.xlsx | 13,437 | 200，Content-Length 一致 |

总计 **386,470,971 字节（约 368.57 MiB）**。容器格式确认是 7z，附加标签表为 XLSX。README 列出时间、充电状态、总电压/电流、SOC、极值电压/温度及逐电芯电压字段；**不解包无法确认时序内部实际文件扩展名、车辆 ID 列名与生成会话标识**，这些保持待核查。LFP 附表据作者说明含严重度、故障电芯 ID、故障参数；故障发生时刻与 NCM 的同粒度标签尚未得到官方字段证据。

README 标示 **CC BY-NC-SA 4.0**，同时列出学术/非商业用途、署名以及未经明确许可不得转发数据的额外条款。当前本机科研可作为候选；不要直接将原数据随作品仓库重新分发。

单机建议：首选单一化学体系与固定包规格，车辆/生成源会话完整分组，并跨类别保留代表性子集。检查不同“车辆”是否源于同一生成模板，避免把近重复合成轨迹放入不同划分。具体子集数量需看到标签分布后确定，不按预测分数选取。

## 受限时的候选替代

1. [SR Engineering College：EV Lithium Ion Battery Fault Diagnosis Dataset](https://data.mendeley.com/datasets/t42ynjk936/1)，DOI `10.17632/t42ynjk936.1`，CC BY 4.0。官方说明为 MATLAB 仿真；输入 SOC、温度、电压；分别提供正常/异常二分类和正常/过放/短路三分类。适合分类接口练习，**没有从公开说明确认实体或仿真会话 ID，不能宣称车辆级泛化**。本机页面请求 403，文件大小、扩展名和清单仍未核实；不列为立即可下载的已验证替代。
2. [Autosun / 香港理工：深圳充电数据](https://data.mendeley.com/datasets/c7gg94tmvz/3)，CC BY 4.0。官方列出两个 XLSX，充电序列与二元故障标签，字段中的 `transaction_id` 是会话 ID。公开字段说明未给稳定车辆 ID；**会话级划分不满足本项目车辆级红线**。暂不进入主故障基准。本机页面请求同样 403，文件总量未确认。

结论：当前可直接验证文件入口的分类候选是 CH-BatteryGen；Zhang brand3 仍是更合适的真实数据起点，需要先解决本机下载入口。没有把未核实替代数据写成可用事实。

机器可核对记录：`artifacts/m4a/scout/figshare.json`、`ch_releases.json`、`head_checks.json`。保留 API 原始体积与许可证信息；本轮未修改知识库索引。
