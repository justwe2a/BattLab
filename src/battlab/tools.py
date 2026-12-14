"""Typed in-process experiment and knowledge tools."""
import json
import threading
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from . import schemas as s
from .engine import Engine
from .metrics import read_predictions
from .features import despike,delta_q,WINDOWS,FEATURE_COLUMNS
from .storage import uid,now

_plot_lock=threading.Lock()

@dataclass
class Context:
    experiment_id: str
    branch_id: str

class Registry:
    def __init__(self,store,include_archive=False):
        self.store=store;self.engine=Engine(store)
        self.entries={
            'profile_dataset':(s.ProfileInput,s.ProfileOutput,self.profile,'MATR 数据、划分、窗口和已知现象'),
            'run_experiment':(s.RunInput,s.RunOutput,self.run,'按配置执行折内拟合、独立重算和落盘'),
            'compare_runs':(s.CompareInput,s.CompareOutput,self.compare,'跨分支比较，明确实验条件与 CV/测试差异'),
            'inspect_errors':(s.ErrorsInput,s.ErrorsOutput,self.errors,'最差电芯、误差、特征及容量异常'),
            'plot_artifacts':(s.PlotInput,s.PlotOutput,self.plot,'生成比较、预测、容量或差曲线 PNG'),
            'create_branch':(s.BranchInput,s.BranchOutput,self.branch,'保留父分支，创建并切换独立新分支')}
        from .knowledge import schemas as ks
        self.entries.update({
            'lookup_term':(ks.TermInput,ks.TermOutput,lambda r,c:self.knowledge.lookup_term(r.query),'L4 中英文术语精确匹配与同义词归一化'),
            'lookup_mechanism':(ks.MechanismInput,ks.MechanismOutput,lambda r,c:self.knowledge.lookup_mechanism(**r.model_dump()),'L3 物理方向、适用体系、审核状态与原文出处'),
            'search_kb':(ks.SearchInput,ks.SearchOutput,lambda r,c:self.knowledge.search(r),'电池领域混合检索与真实页码引用')})
        from .sandbox.service import CustomInput,CustomOutput,execute
        self.entries['run_custom_code']=(CustomInput,CustomOutput,lambda r,c:execute(self,r,c),'确认方案后在 Windows AppContainer 内生成并执行自定义特征/模型，最多三次错误修复，外部独立评估')
        self._knowledge=None
        from .explanation import ExplainInput,ExplainOutput,explain
        from .reliability import ReliabilityInput,ReliabilityOutput,reliability
        self.entries['run_reliability']=(ReliabilityInput,ReliabilityOutput,lambda r,c:reliability(self,r,c),'冻结模型的容量噪声/缺失评估；独立训练电芯校准的 Split Conformal 区间，明确与原模型区分')
        self.entries['explain_run']=(ExplainInput,ExplainOutput,lambda r,c:explain(self,r,c),'解释冻结模型的 SHAP 贡献，训练背景、物理方向及真实机理文献分开呈现')
        if include_archive:
            from .review.schemas import ReviewInput,ReviewOutput
            from .review.service import run_review
            self.entries['run_expert_review']=(ReviewInput,ReviewOutput,lambda r,c:run_review(self,r,c),'仅以开发期 CV 证据进行三角色顺序评审，不读取测试结果或启动训练')
            from .reports import ReportInput,ReportOutput,render_report
            self.entries['render_report']=(ReportInput,ReportOutput,lambda r,c:render_report(self,r,c),'生成不可变 HTML/Markdown 实验报告；指标从落盘预测核验后填充，保留代码谱系与 A/B/C 证据')
            from .archive import ArchiveInput,ArchiveOutput,query_archive
            self.entries['query_archive']=(ArchiveInput,ArchiveOutput,lambda r,c:query_archive(store,r),'按数据集、模型、分支、时间、去尖峰状态查询已核验历史实验指标')

    @property
    def knowledge(self):
        if self._knowledge is None:
            from .knowledge.service import KnowledgeService
            self._knowledge=KnowledgeService(self.store)
        return self._knowledge

    def definitions(self,include_knowledge=False):
        return [{'type':'function','function':{'name':name,'description':v[3],'parameters':v[0].model_json_schema()}}
                for name,v in self.entries.items() if include_knowledge or name not in ('lookup_term','lookup_mechanism','search_kb')]

    def call(self,name,arguments,context):
        if name not in self.entries:raise ValueError(f'未知工具: {name}')
        input_type,output_type,handler,_=self.entries[name]
        result=handler(input_type.model_validate(arguments),context)
        return output_type.model_validate(result).model_dump(mode='json')

    def profile(self,request,context):
        if request.dataset_id=='ev_zhang2023':
            card=self.engine.datasets.card(request.dataset_id)
            return s.ProfileOutput(dataset=card['name'],train_cells=card['train_cells'],test_cells=card['test_cells'],windows={'provided_features':'充电片段统计特征；车辆级划分与评分'},phenomena=[card['label_note'],*card['phenomena']],data_card=card)
        if request.dataset_id!='MATR':
            card=self.engine.datasets.card(request.dataset_id)
            return s.ProfileOutput(dataset=card['name'],train_cells=card['train_cells'],test_cells=card['test_cells'],
                windows={'early_n':f"记录循环号 <= N（导入默认 {card['config']['observation_n']}）"},
                phenomena=[card['label_note'],*card['phenomena']],data_card=card)
        return s.ProfileOutput(dataset='MATR',train_cells=41,test_cells=42,
            windows={'official_11_101':'官方兼容：summary 11/101，容量 summary 2..101',
                     'recorded_10_100':'记录圈号：summary 10/100，容量 summary 2..100'},
            phenomena=['默认目标为总寿命；remaining_cycles 用历史预测剩余圈数，soh 用历史预测未来容量比例','41 个标签采用末记录+1补齐，42 个观察到 EOL',
                       '存在单圈容量尖峰；通用去尖峰规则不按电芯 ID 特判',
                       '主测试集已在 M1 查看；CV 用于开发判断，测试仅作明确标注的对照'],data_card=self.engine.datasets.card('MATR'))

    def run(self,request,context):
        return s.RunOutput(runs=self.engine.run(context.experiment_id,context.branch_id,request.config))

    def get_run(self,rid,context):
        row=self.store.scoped('runs',rid,context.experiment_id)
        if row['status']!='completed':raise ValueError('运行尚未成功完成')
        return row,s.RunView.model_validate_json(row['result'])

    def compare(self,request,context):
        rows=[];configs=[]
        for rid in request.run_ids:
            _,run=self.get_run(rid,context);configs.append(run.config)
            for evaluation,metrics in run.metrics.items():
                rows.append(s.ComparisonRow(run_id=rid,branch_id=run.branch_id,model=run.model,
                    dataset_id=run.config.dataset_id,observation_n=run.config.observation_n,
                    threshold_scope=run.config.threshold_scope,threshold_objective=run.config.threshold_objective,vehicle_aggregation=run.config.vehicle_aggregation,ev_scope=run.config.ev_scope,test_fraction=run.config.test_fraction,
                    target_kind=run.config.target_kind,sampling_step=run.config.sampling_step,soh_horizon=run.config.soh_horizon,
                    window=run.config.window,despike_capacity=run.config.despike_capacity,
                    target_transform=run.target_transform_resolved,eval_mode=run.config.eval_mode,
                    evaluation=evaluation,metrics=metrics))
        differences=[name for name in ('dataset_id','target_kind','vehicle_aggregation','threshold_scope','threshold_objective','ev_scope','test_fraction','sampling_step','soh_horizon','observation_n','window','despike_capacity','eval_mode')
                     if len({getattr(c,name) for c in configs})>1]
        if len({r.target_transform for r in rows})>1:differences.append('target_transform_resolved')
        return s.CompareOutput(rows=rows,differences=differences)

    def errors(self,request,context):
        row,run=self.get_run(request.run_id,context)
        if run.config.target_kind=='fault_presence':
            from .fault_analysis import errors
            return errors(self,request,context)
        if request.evaluation not in run.metrics:raise ValueError('该运行没有所选评估集')
        directory=Path(row['path']);pred=read_predictions(directory/'predictions.csv')
        pred=pred[pred.split==request.evaluation].copy();pred['error']=pred.y_pred-pred.y_true
        pred['absolute_error']=pred.error.abs();pred=pred.nlargest(request.top_k,'absolute_error')
        features=pd.read_parquet(directory/'features.parquet')
        key='sample_id' if 'sample_id' in features else 'cell_id'
        from .modeling import feature_columns
        columns=feature_columns(features,run.model)
        features=features.set_index(key)
        anomalies=json.loads((directory/'diagnostics.json').read_text(encoding='utf-8'))
        if run.model=='custom' and run.config.dataset_id=='MATR' and run.config.target_kind=='total_life':
            # Earlier custom prototypes did not copy raw-curve diagnostics. Query
            # the accepted cache rather than treating an empty export as no spike.
            anomalies=self.engine.cache.load(run.config.window,run.config.despike_capacity)[1]
        cells=[s.ErrorCell(**{k:r[k] for k in ('cell_id','y_true','y_pred','error','absolute_error')},
            sample_id=r.get('sample_id'),features={k:float(features.loc[r[key],k]) for k in columns},
            capacity_anomalies=anomalies[r['cell_id']]) for r in pred.to_dict('records')]
        return s.ErrorsOutput(run_id=run.run_id,model=run.model,
            used_feature_columns=['log_var_delta'] if run.model=='variance_linear' else columns,
            evaluation=request.evaluation,cells=cells)

    def branch(self,request,context):
        parent=request.parent_branch_id or context.branch_id
        self.store.scoped('branches',parent,context.experiment_id)
        bid=uid('branch')
        self.store.execute('INSERT INTO branches VALUES(?,?,?,?,?)',(bid,context.experiment_id,parent,request.description,now()))
        self.store.execute('UPDATE experiments SET active_branch_id=?,pending_plan=NULL WHERE id=?',(bid,context.experiment_id))
        context.branch_id=bid
        return s.BranchOutput(branch_id=bid,parent_branch_id=parent,description=request.description)

    def plot(self,request,context):
        folder=self.store.directory/context.experiment_id/context.branch_id/'plots'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(request.kind+'_'+uid('fig')+'.png')
        diagnostics=self.draw_plot(request,context,path)
        artifact=self.store.add_artifact(context.experiment_id,context.branch_id,request.kind,path)
        return s.PlotOutput(artifacts=[artifact],diagnostics=diagnostics)

    def draw_plot(self,request,context,path):
        """Only the interactive plot tool registers a chart on the branch canvas."""
        with _plot_lock:return self._plot(request,context,path)

    def _plot(self,request,context,path):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        diagnostics={}
        if request.kind in ('roc_pr_curve','confusion_matrix','vehicle_risk_ranking'):
            from .fault_analysis import plot
            return plot(self,request,context,path)
        if request.kind=='model_comparison':
            if not request.run_ids:raise ValueError('需要 run_ids')
            comparison=self.compare(s.CompareInput(run_ids=request.run_ids),context)
            if 'target_kind' in comparison.differences:raise ValueError('不同目标或单位不能画在同一误差图，请按任务分别比较')
            rows=[r for r in comparison.rows if r.evaluation==request.evaluation]
            if not rows:raise ValueError('所选运行没有该评估集')
            from .plotting import comparison as plot_comparison
            runs=[self.get_run(r.run_id,context)[1].model_dump() for r in rows]
            fig,diagnostics=plot_comparison(plt,runs,request.evaluation)
        elif request.kind=='pred_vs_true':
            if not request.run_ids:raise ValueError('需要 run_ids')
            frames=[];runs=[]
            for rid in request.run_ids:
                row,run=self.get_run(rid,context);p=read_predictions(Path(row['path'])/'predictions.csv')
                p=p[p.split==request.evaluation]
                if p.empty:raise ValueError('该运行没有所选评估集')
                frames.append(p);runs.append(run.model_dump())
            if len({r['config']['target_kind'] for r in runs})>1:raise ValueError('不同任务或单位不能混画预测散点图')
            from .plotting import scatter as plot_scatter
            fig,diagnostics=plot_scatter(plt,runs,frames,request.evaluation)
        elif request.kind=='cell_capacity_curve':
            if not request.cell_id:raise ValueError('需要 cell_id')
            c=self.engine.datasets.curves(request.dataset_id,request.cell_id)
            card=self.engine.datasets.card(request.dataset_id)
            nominal=1.1 if request.dataset_id=='MATR' else card['config']['nominal_capacity_ah']
            raw=c.max_Qd_Ah.to_numpy();all_events=despike(raw,nominal)[1] if nominal else []
            # The early panel detects only inside its own window, never from future samples.
            early=c[c.merged_summary_cycle<=request.first_n];early_events=despike(early.max_Qd_Ah.to_numpy(),nominal)[1] if nominal else []
            for event in early_events:
                event['recorded_cycle']=float(early.iloc[event['index']].merged_summary_cycle)
            diagnostics={'cell_id':request.cell_id,'first_n_recorded_cycles':request.first_n,
                'early_detected_spikes':early_events,'full_life_detected_spike_count':len(all_events),
                'plot_markers':'Detected isolated spikes are marked in red.',
                'scope':'Raw capacity curve; diagnostic detection does not change a run. Variance Linear uses delta-Q variance only, not these capacity summary features.'}
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            for ax,frame,events,title in zip(axes,(early,c),(early_events,all_events),('Observation window','Full recorded life (diagnostic only)')):
                ax.plot(frame.merged_summary_cycle,frame.max_Qd_Ah,lw=1)
                if events:
                    indices=[e['index'] for e in events]
                    ax.scatter(frame.iloc[indices].merged_summary_cycle,frame.iloc[indices].max_Qd_Ah,c='red',label='Isolated spike')
                    ax.legend()
                ax.set(xlabel='Recorded summary cycle',ylabel='Discharge capacity (Ah)',title=f'{request.cell_id} | {title}')
        else:
            if request.dataset_id!='MATR':raise ValueError('该表格没有 Q(V)，不能绘制 delta-Q 曲线')
            if not request.cell_id:raise ValueError('需要 cell_id')
            if request.window not in WINDOWS:raise ValueError('动态历史窗口没有固定 ΔQ 配对，请明确选择官方 11/101 或记录圈号 10/100')
            # Validate identity against actual fixed-split curves first.
            self.engine.cache.curves(request.cell_id)
            voltage,delta=delta_q(request.cell_id,request.window)
            fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
            ax.plot(voltage,delta);ax.set(xlabel='Voltage (V)',ylabel='Delta Q (Ah)',title=f'{request.cell_id} | {request.window}')
        fig.savefig(path,dpi=150);plt.close(fig)
        return diagnostics
