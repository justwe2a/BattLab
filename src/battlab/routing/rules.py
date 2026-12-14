"""Frozen M5-A keyword baseline plus separately named explicit constraints."""
import re

def baseline(text):
    # Snapshot of the M5-A semantic checks, adapted to the frozen two axes.
    readonly=bool(re.search(r'不(?:重新|再)?训练|不重跑|只分析|只比较|仅核对|do not (?:train|retrain)|without (?:training|retraining)',text,re.I))
    knowledge=bool(re.search(r'为什么|为何|什么是|是什么|什么意思|原理|含义|机理|文献|论文|术语|之前|历史|上次|讲解|讲讲|解释|\b(why|what|explain|literature|previous|history|mechanism|define|SHAP|PatchTST|Chronos|conformal|sklearn|PHMForge)\b',text,re.I))
    analysis=bool(re.search(r'shap|归因|可靠性|鲁棒|噪声|预测区间',text,re.I))
    custom=bool(re.search(r'自定义|RandomForest|写.*代码',text,re.I))
    count=sum(m in text.lower() for m in ('dummy','ridge','elasticnet','xgboost','lightgbm','torch_mlp','torch_cnn1d'))
    tier='quick' if readonly or knowledge and not analysis else 'deep' if custom or count>=3 else 'standard'
    if tier=='quick':task='comparison_analysis' if readonly or re.search(r'之前|历史|上次|误差|结果|previous|history',text,re.I) else 'qa_knowledge'
    else:task='remaining_cycles' if re.search(r'rul|剩余寿命|剩余圈',text,re.I) else 'soh' if re.search(r'soh|健康状态',text,re.I) else 'fault_presence' if re.search(r'ev|brand[23]|故障|车辆',text,re.I) else 'cycle_life'
    return dict(tier=tier,task_type=task)

def explicit_readonly(text):
    if re.search(r'不(?:想|希望|打算)?(?:再)?继续(?:进行|启动|执行)?(?:训练|重训|重跑|拟合)|不(?:想|希望|打算)(?:再|重新)?(?:训练|重训|重跑|拟合)', text):
        return True
    return bool(re.search(r'不(?:要|用|必|再|重新|启动|进行|执行|新启动)*(?:训练|重训|重跑|拟合|跑新模型)|别(?:再|重新)?(?:训练|重跑|跑新模型|建分支)|(?:先|暂时)?(?:别|不要|禁止).{0,5}(?:建分支|新建方案|新建实验)|仅(?:查看|核对|回看|解释|复盘)|只(?:比较|分析|查看|核对|翻|告诉|复盘|回顾)|^(?:分析|解释|查看|诊断).{0,30}(?:误差|漏检|误报)(?:[？?。！!\s]|$)|do not (?:train|retrain)|without (?:training|retraining)',text,re.I))

def unsupported(text):
    for clause in re.split(r'[，,。;；!?！？]',text):
        if re.search(r'(?:不|不要|无需|不做|不支持).{0,10}(?:故障严重度|故障类型|严重程度分级|BMS|充放电设备)',clause,re.I):continue
        if re.search(r'(?:控制|下发|连接).{0,8}(?:BMS|充放电设备|CAN)|(?:BMS|充放电设备).{0,8}(?:实时控制|下发)|(?:预测|检测|训练|输出|判别|推断).{0,10}(?:故障严重度|故障类型|严重程度分级)',clause,re.I):return True
    return False
