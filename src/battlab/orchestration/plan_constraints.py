"""Explicit model and evaluation choices shared by local and cloud planning."""
import re

from ..presentation import MODEL_NAMES
from ..schemas import ExperimentConfig, Plan


_NAMES = {m: m for m in MODEL_NAMES if m != 'custom'}
_NAMES.update({'xgb': 'xgboost', 'lgbm': 'lightgbm', 'logistic': 'logistic_regression',
               'logistic regression': 'logistic_regression', '逻辑回归': 'logistic_regression',
               'variance linear': 'variance_linear', '岭回归': 'ridge'})
_MODEL = re.compile(r'(?<![a-z0-9_])(?:' + '|'.join(sorted(_NAMES, key=len, reverse=True)) +
                    r')(?![a-z0-9_])', re.I)
_EXCLUDE = re.compile(
    r'(?:(?:不(?:要|再|需要|想|必)?|别|禁止|无需)(?:再)?(?:把|将|使用|用|选|选择|选用|跑|加入|加|训练|包含|考虑|保留)?'
    r'|排除|移除|去掉|删除|剔除|取消|禁用|不含'
    r"|\b(?:skip|exclude|drop|without|remove|except|no|not|don['’]t)(?:\s+(?:use|add|include|train))?)"
    r'[\s:：]*$', re.I)
_LIST_LINK = re.compile(r'[\s、,，/&+]*(?:和|及|与|或|以及|and|or)?\s*', re.I)


def reference_plan(store, eid, bid):
    """Use this branch's last run, or the ancestor as it stood at the fork."""
    cutoff = None
    while bid:
        branch = store.scoped('branches', bid, eid)
        runs = store.rows("SELECT id,config,model FROM runs WHERE branch_id=? AND status='completed' "
                          "AND (? IS NULL OR created_at<=?) ORDER BY rowid DESC LIMIT 1", (bid, cutoff, cutoff))
        if runs:
            run = runs[0]
            # A custom result has only models=['custom']. Recover the actual confirmed
            # baselines and custom instructions, including edits made on confirmation.
            plans = store.rows("""
                SELECT p.payload FROM messages c JOIN messages p ON p.branch_id=c.branch_id
                  AND p.role='plan' AND json_extract(p.payload,'$.version') =
                    coalesce(json_extract(c.payload,'$.executed_plan_version'),json_extract(c.payload,'$.plan_version'))
                WHERE c.branch_id=? AND c.role='confirmation' AND instr(c.payload,?)>0
                ORDER BY c.rowid DESC LIMIT 1""", (bid, run['id']))
            if plans:
                plan = Plan.model_validate_json(plans[0]['payload'])
            else:
                # A legacy custom run still records its protocol. Keep that even
                # if the instructions needed to reproduce the model are absent.
                plan = Plan(goal='', config=ExperimentConfig.model_validate_json(run['config']))
            return plan.model_copy(update={'base_config': plan.config.model_copy(deep=True), 'retry_of': None})
        cutoff, bid = branch['created_at'], branch['parent_branch_id']
    return None


def validate_models(config):
    """A plan must be executable before it can become a new pending version."""
    if 'custom' in config.models:
        raise ValueError('旧定制运行缺少完整方案。可沿用原实验条件，请在新分支明确指定可用的替换模型。如需定制，请同时说明定制要求。')
    if config.dataset_id == 'ev_zhang2023':
        allowed = {'dummy','logistic_regression','xgboost','lightgbm','torch_mlp'}
    else:
        allowed = {'dummy','ridge','elasticnet','xgboost','lightgbm','torch_mlp'}
        if config.dataset_id == 'MATR' and config.target_kind == 'total_life':
            allowed.update(('variance_linear','torch_cnn1d'))
    invalid = [MODEL_NAMES[m] for m in config.models if m not in allowed]
    if invalid:
        raise ValueError('当前任务不支持 ' + '、'.join(invalid) + '，请更换模型。')
    if not config.models:
        raise ValueError('当前任务缺少可用的对照模型，请选择至少一个支持的模型。')


def models_are_fixed(text, editing):
    """Only open-ended model requests need a planner's choice of algorithms."""
    if _MODEL.search(text) or re.search(r'模型(?:列表)?(?:保持|维持)?不变|(?:沿用|保留|不改)(?:原有?|当前|现有)?模型', text):
        return True
    return editing and not re.search(
        r'(?:改用|换成|加|选择|推荐|试|比较|对比).*(?:模型|算法|分类器|回归器|树)'
        r'|(?:模型|算法)(?:改为|换成)|\b(?:change|add|compare|choose|recommend)\b.*(?:model|classifier|regressor)',
        text, re.I)


def builtins_only(text):
    return bool(re.search(
        r'(?:去掉|取消|不(?:要|用|再|想|需要)?|关闭|移除|跳过|无需)(?:采用|使用|沿用|做|跑|写|生成|带|含)?\s*(?:自定义|定制代码|定制模型)'
        r'|(?:只|仅)(?:跑|保留|使用|用)\s*(?:内置|基线)',text))


def is_config_edit(text):
    """Only treat requests about experiment settings as edits, not general questions."""
    if re.search(r'如何|怎么|为何|为什么|[?？]', text):
        return False
    if builtins_only(text) or re.fullmatch(r'\s*(?:f1|f2|mean|q90|per_brand|shared|去尖峰)\s*[。.]?', text, re.I):
        return True
    if not re.search(r'只改|改为|改成|改回|切换到|换成|切换为|开启|关闭|改用|重跑|再加|去掉|调整|沿用', text):
        return False
    return bool(_MODEL.search(text) or re.search(
        r'重跑|模型|方案|配置|参数|窗口|圈号|步长|寿命|健康状态|阈值|聚合|分品牌|去尖峰|目标变换|留出|测试|[五5]折'
        r'|f[12]|mean|q90|per_brand|shared|brand[23]|rul|soh|cv5?|log_zscore|recorded_10_100|official_11_101',
        text, re.I))


def select_models(current, text):
    """A bare exclusion edits the existing list. A named selection replaces it."""
    included, excluded = [], set()
    previous, negated, additive = 0, False, False
    for match in _MODEL.finditer(text):
        before = text[previous:match.start()]
        negated = bool(_EXCLUDE.search(before) or (negated and _LIST_LINK.fullmatch(before)))
        model = _NAMES[match[0].lower()]
        if negated or re.match(r'\s*(?:先|暂时)?(?:不要用|别用|不用|不要|不跑|去掉|排除)了?\s*(?:[，。；,]|$)', text[match.end():]):
            excluded.add(model)
        else:
            if not included:
                additive = bool(re.search(r'(?:再加|加上|加入|追加|新增|补充|\badd)\s*$', before, re.I))
            included.append(model)
        previous = match.end()
    if not previous:
        return None
    if not included or additive:
        included = [*current, *included]
    selected = [m for m in dict.fromkeys(included) if m not in excluded]
    if not selected:
        raise ValueError('排除后没有可用的模型，请指定至少一个要运行的模型。')
    return selected


_CV_ONLY = re.compile(
    r'(?:只|仅)(?:做|用|跑|看|保留|进行|限于?)?\s*(?:五折|5\s*折|交叉验证|cv|训练集)'
    r'|(?:五折|5\s*折|交叉验证|cv5?|cross[ -]validation)\s*(?:即可|就行|only)'
    r'|\bonly\s+(?:use\s+)?(?:cv|cross[ -]validation|5[ -]fold|five[ -]fold)'
    r'|(?:不(?:要|需要|允许|再)?|别|无需|禁止|跳过|取消|关闭|排除)\s*'
    r'(?:再|去|做|看|碰|用|读|跑|含|把|将|的|在|拿|对|接触|触碰|打开|启用|使用|评估|评测|查看|包括|包含|加入|输出|报告|展示|访问|读取|进行|最终|额外|留出|\s)*(?:测试|留出集|test)'
    r'|(?:测试集|留出集)\s*(?:暂时|本次|这次|先)?(?:不动|不碰|不用|别|不要|不参与|不评估|保持封存)'
    r"|\b(?:no|skip|without|exclude|not|don['’]t)\s+"
    r'(?:(?:touch|access|use|look|at|run|include|check|evaluate|on|the|final)\s+)*(?:test(?:ing)?|hold[ -]?out)\b'
    r'|\b(?:test set|hold[ -]?out)\s+(?:untouched|unused|unseen)',
    re.I)
_WITH_TEST = re.compile(
    r'cv5_and_test|留出集|留出测试|测试集|测试结果|测试指标|测试成绩|测试(?=\s*(?:[，。；,;]|$))'
    r'|\b(?:test\s+(?:set|split|results?|scores?)|hold[ -]?out|test(?=\s*[.,;]?\s*$))\b', re.I)


def evaluation_mode(current, text):
    if _CV_ONLY.search(text):
        return 'cv5'
    if _WITH_TEST.search(text):
        return 'cv5_and_test'
    return 'cv5' if re.search(r'\bcv5\b', text, re.I) else current


def plan_goal(plan):
    """Keep the card and report aligned with the effective, editable settings."""
    config = plan.config
    task = {'total_life': '早期总寿命预测', 'remaining_cycles': '动态 RUL 预测',
            'soh': f'未来 {config.soh_horizon} 圈 SOH 估计', 'fault_presence': '车辆级故障检测'}
    models = '、'.join(MODEL_NAMES[m] for m in config.models)
    if plan.custom_request:
        models += '与自定义模型'
    validation = '车辆分层交叉验证' if config.target_kind == 'fault_presence' else '五折交叉验证'
    scope = '仅做' + validation if config.eval_mode == 'cv5' else validation + '和留出测试'
    return f'{task[config.target_kind]} · {models} · {scope}'
