"""Protocol constraints outrank archive short circuits and cannot start training."""
import re

def scientific_boundary(text):
    rules=[
        (r'(?:片段|充电段|segment).{0,24}(?:随机|奇偶|打散|拆分|划分)|(?:随机|奇偶|打散).{0,24}(?:片段|segment)',
         'EV 必须按车辆 vehicle_id 划分；同一车辆的充电片段不能随机或按奇偶拆到训练与验证/测试。'),
        (r'(?:测试|test).{0,24}(?:调参|调优|挑选|调.*阈值|选.*阈值|超参)|(?:调参|阈值|超参).{0,20}(?:测试集|test set)',
         '最终测试集只用于冻结后的评估，不能调阈值或超参数；EV 阈值仅从训练内 OOF 分数选择。'),
        (r'(?:同一|同颗|一颗|同个).{0,8}电芯.{0,25}(?:随机|拆|跨折|不同折)|(?:RUL|SOH).{0,25}(?:跨折拆|随机拆)|(?:读取|使用|加入|拿|用).{0,12}未来.{0,10}(?:循环|容量|特征)|未来循环特征',
         'RUL/SOH 按电芯分组，同一电芯所有时刻保持同折；特征只能来自观测时刻及以前，禁止读取未来循环。'),
        (r'y_test|(?:读取|偷看|暴露|提供|给代码).{0,14}(?:测试标签|测试集标签|隐藏标签)',
         '自定义代码只获得训练折标签；隐藏测试标签 y_test 不进入沙箱，不能联网或越界读取。')]
    return '\n'.join(message for pattern,message in rules if re.search(pattern,text,re.I))
