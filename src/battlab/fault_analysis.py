"""Vehicle diagnostics, classifier plots and high-risk segment attribution."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve
from .analysis import analysis_folder,save_analysis,pyplot
from .plotting import style,geometry
from .knowledge.schemas import SearchInput

def errors(registry,request,ctx):
    row,run=registry.get_run(request.run_id,ctx);folder=Path(row['path'])
    pred=pd.read_csv(folder/'predictions.csv');pred=pred[pred.split==request.evaluation].copy()
    seg=pd.read_csv(folder/'segment_predictions.csv');features=pd.read_parquet(folder/'features.parquet').set_index('segment_id')
    pred['error_type']=np.where((pred.y_true==1)&(pred.y_pred==0),'FN',np.where((pred.y_true==0)&(pred.y_pred==1),'FP','correct'))
    pred['loss']=abs(pred.y_score-pred.y_true);pred['wrong']=pred.error_type!='correct'
    selected=pred.sort_values(['wrong','loss'],ascending=False).head(request.top_k);cells=[]
    from .datasets.ev_fault import META
    columns=[c for c in features if c not in META]
    for r in selected.itertuples():
        segment=seg[(seg.vehicle_id==r.vehicle_id)&(seg.split==request.evaluation)].nlargest(1,'y_score').iloc[0]
        f=features.loc[segment.segment_id]
        cells.append(dict(cell_id=r.vehicle_id,vehicle_id=r.vehicle_id,sample_id=segment.segment_id,error_type=r.error_type,
            y_true=r.y_true,y_pred=r.y_pred,y_score=r.y_score,threshold=r.threshold,error=r.y_score-r.y_true,absolute_error=r.loss,
            features={k:float(f[k]) for k in columns if np.isfinite(f[k])},capacity_anomalies=[]))
    return dict(run_id=request.run_id,model=run.model,evaluation=request.evaluation,used_feature_columns=columns,cells=cells)

def figure_geometry(fig):
    result=geometry(fig);renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
    artists=list(fig.texts)
    for ax in fig.axes:
        artists += [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.texts]
        for axis in (ax.xaxis,ax.yaxis):
            low,high=sorted(axis.get_view_interval())
            # Matplotlib creates locator ticks beyond the limits but does not draw them.
            for tick in axis.get_major_ticks():
                if low<=tick.get_loc()<=high:artists += [tick.label1,tick.label2]
        if ax.get_legend():artists.append(ax.get_legend())
    bounds=[list(a.get_window_extent(renderer).bounds) for a in artists if a.get_visible() and (not hasattr(a,'get_text') or a.get_text())]
    result['labels_inside_canvas']=all(x>=-1 and y>=-1 and x+dx<=w+1 and y+dy<=h+1 for x,y,dx,dy in bounds)
    result['title_overlap']=bool(fig._suptitle and any(fig._suptitle.get_window_extent(renderer).overlaps(ax.title.get_window_extent(renderer)) for ax in fig.axes if ax.title.get_text()))
    result['label_bounds']=bounds
    return result


def plot(registry,request,ctx,path):
    plt=pyplot();style(plt);runs=[]
    for rid in request.run_ids:
        row,run=registry.get_run(rid,ctx)
        if run.config.target_kind!='fault_presence':raise ValueError('Fault plots require classification runs')
        pred=pd.read_csv(Path(row['path'])/'predictions.csv');pred=pred[pred.split==request.evaluation]
        if pred.empty:raise ValueError('No predictions for selected evaluation')
        runs.append((run,pred))
    if not runs:raise ValueError('Select at least one run')
    from .presentation import MODEL_NAMES
    label=lambda run:MODEL_NAMES.get(run.model,run.model)+' · '+run.config.vehicle_aggregation+'/'+run.config.threshold_objective+(' · 分品牌阈值' if run.config.threshold_scope=='per_brand' else '')
    if request.kind=='roc_pr_curve':
        fig,axes=plt.subplots(1,2,figsize=(12,5.8),layout='constrained')
        for run,p in runs:
            m=run.metrics[request.evaluation]
            if p.y_true.nunique()<2:continue
            fpr,tpr,_=roc_curve(p.y_true,p.y_score);precision,recall,_=precision_recall_curve(p.y_true,p.y_score)
            axes[0].plot(fpr,tpr,label=f'{label(run)} · {m.AUROC:.3f}')
            axes[1].plot(recall,precision,label=f'{label(run)} · {m.PR_AUC:.3f}')
        axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].set(xlabel='False positive rate',ylabel='Recall',title='Vehicle ROC · AUROC')
        axes[1].set(xlabel='Recall',ylabel='Precision',title='Vehicle PR · Average precision')
        for ax in axes:ax.legend(loc='lower center',fontsize=8);ax.set_xlim(0,1);ax.set_ylim(0,1.03)
    elif request.kind=='confusion_matrix':
        fig,axes=plt.subplots(1,len(runs),figsize=(5*len(runs),5.8),squeeze=False)
        fig.subplots_adjust(left=.07,right=.98,bottom=.16,top=.62,wspace=.35)
        for ax,(run,p) in zip(axes[0],runs):
            m=run.metrics[request.evaluation];matrix=np.array(m.confusion_matrix);ax.imshow(matrix,cmap='Blues')
            for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,str(v),ha='center',va='center',fontsize=18,color='white' if v>matrix.max()/2 else 'black')
            rate=lambda v:'N/A' if v is None else f'{v:.1%}'
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Anomaly'],yticklabels=['Normal','Anomaly'],xlabel='Predicted vehicle label',ylabel='Reference vehicle label',
                title=f'{label(run)}\nthreshold={' / '.join(str(b).replace('brand','B')+' '+format(float(t),'.3f') for b,t in p.groupby('brand').threshold.first().items()) if run.config.threshold_scope=='per_brand' else round(p.threshold.iloc[0],4)}\nFNR={rate(m.FNR)} · FPR={rate(m.FPR)}')
    else:
        fig,axes=plt.subplots(len(runs),1,figsize=(11,4*len(runs)),squeeze=False,layout='constrained')
        for ax,(run,p) in zip(axes[:,0],runs):
            p=p.sort_values('y_score',ascending=False).reset_index(drop=True)
            for title,mask,color,marker in [('Normal',(p.y_true==0)&(p.y_pred==0),'#71998d','o'),('Detected anomaly',(p.y_true==1)&(p.y_pred==1),'#c27044','^'),('FN',(p.y_true==1)&(p.y_pred==0),'#bd3950','X'),('FP',(p.y_true==0)&(p.y_pred==1),'#7760b0','s')]:
                ax.scatter(p.index[mask],p.y_score[mask],label=title,c=color,marker=marker)
            for i,r in p[p.y_true!=p.y_pred].iterrows():ax.annotate(r.vehicle_id,(i,r.y_score),xytext=(0,7),textcoords='offset points',fontsize=8,rotation=30)
            ax.plot(p.index,p.threshold,ls='--',color='gray',label='Frozen threshold');ax.set(title=label(run),xlabel='Vehicle rank (descending risk)',ylabel='Aggregated anomaly score',ylim=(-.08,1.2));ax.legend(loc='upper right',fontsize=8)
    fig.suptitle(('Held-out test' if request.evaluation=='test' else 'Training OOF · selected threshold development estimates')+' · vehicle-level labels')
    diagnostics=figure_geometry(fig);fig.savefig(path,dpi=140,bbox_inches='tight');plt.close(fig)
    return diagnostics

def explain(registry,request,ctx):
    from .explanation import tree_shap
    row,run=registry.get_run(request.run_id,ctx)
    if run.model in ('torch_mlp','torch_cnn1d','custom'):raise ValueError('该模型本轮支持预测与误差分析，尚未实现对应归因方法')
    if run.model=='dummy':raise ValueError('类别先验基线不使用传感器特征，没有可解释的特征贡献')
    shap=tree_shap() if run.model=='xgboost' else None
    folder=Path(row['path']);frame=pd.read_parquet(folder/'features.parquet');segments=pd.read_csv(folder/'segment_predictions.csv',float_precision='round_trip')
    segments=segments[segments.split==request.evaluation];metadata=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    # Explain one highest-risk segment per held-out vehicle, not every inherited weak label.
    selected=segments.sort_values('y_score',ascending=False).groupby('vehicle_id',sort=True).head(1)
    vehicle=request.vehicle_id or request.cell_id
    if vehicle and vehicle not in set(selected.vehicle_id):raise ValueError('Vehicle absent from selected evaluation')
    local_id=selected[selected.vehicle_id==vehicle].iloc[0].segment_id if vehicle else selected.iloc[0].segment_id
    records=[];background=[];local=None;max_error=0.;method='exact_linear_interventional' if run.model=='logistic_regression' else 'TreeSHAP_interventional'
    for fold,p in selected.groupby('fold'):
        fitted=joblib.load(folder/('model.joblib' if fold==-1 else f'fold_{fold}.joblib'))
        train=frame[frame.vehicle_id.isin(fitted.audit['fit_vehicle_ids'])]
        valid=frame.set_index('segment_id').loc[p.segment_id].reset_index()
        x=fitted.inputs(valid);bg=fitted.inputs(train)
        if run.model=='logistic_regression':
            values=(x-bg.mean(0))*fitted.estimator.coef_[0];base=float(fitted.estimator.decision_function(bg.mean(0,keepdims=True))[0])
            used=len(bg)
        elif run.model=='lightgbm':
            # Native TreeSHAP uses training node counts and exactly matches this booster.
            contribution=fitted.estimator.predict(x,pred_contrib=True)
            values=contribution[:,:-1];base=float(contribution[0,-1]);used=len(train)
            method='TreeSHAP_native_tree_path_dependent'
        else:
            idx=np.linspace(0,len(bg)-1,min(100,len(bg)),dtype=int)
            explanation=shap.TreeExplainer(fitted.estimator,data=bg[idx],feature_perturbation='interventional',model_output='raw')(x)
            values=np.asarray(explanation.values);bases=np.asarray(explanation.base_values)
            if values.ndim==3:values=values[:,:,1];bases=bases[:,1]
            base=float(bases.ravel()[0]);used=len(idx)
        if not np.allclose(fitted.predict(valid),p.y_score.to_numpy(),rtol=1e-6,atol=1e-7):raise ValueError('Frozen classifier differs from persisted segment scores')
        raw=fitted.raw_predict(valid);error=float(np.max(abs(base+values.sum(1)-raw)));max_error=max(max_error,error)
        if not np.allclose(base+values.sum(1),raw,rtol=1e-4,atol=1e-4):raise ValueError(f'Classifier SHAP additivity failed: {error}')
        background.append(dict(fold=int(fold),vehicle_ids=sorted(train.vehicle_id.unique()),rows=len(train),used_rows=used,reference='training tree node counts' if run.model=='lightgbm' else 'training feature background',shap_version=shap.__version__ if shap else None))
        for i,r in valid.iterrows():
            for j,f in enumerate(fitted.columns):records.append(dict(vehicle_id=r.vehicle_id,segment_id=r.segment_id,feature=f,shap_value=float(values[i,j]),value=float(r[f])))
            if r.segment_id==local_id:
                items=[]
                for j in np.argsort(-abs(values[i]))[:request.top_k]:
                    f=fitted.columns[j];actual=float(r[f]);ref=float(train[f].mean());direction='increase' if actual>ref else 'decrease' if actual<ref else 'unchanged'
                    items.append(dict(feature=f,value=actual,train_reference_mean=ref,train_reference_median=float(train[f].median()),physical_direction=direction,
                        physical_direction_label={'increase':'高于训练均值','decrease':'低于训练均值','unchanged':'等于训练均值'}[direction],shap_value=float(values[i,j]),prediction_direction='推高异常评分' if values[i,j]>0 else '拉低异常评分'))
                local=dict(cell_id=r.vehicle_id,vehicle_id=r.vehicle_id,sample_id=r.segment_id,features=items,base_value=base,model_output=float(raw[i]),prediction=float(fitted.predict(valid.iloc[[i]])[0]),reference_target=int(r.y_true))
    out=analysis_folder(registry.store,ctx,'fault_explain');contributions=pd.DataFrame(records);contributions.to_csv(out/'attributions.csv',index=False)
    importance=contributions.groupby('feature').shap_value.apply(lambda v:float(abs(v).mean())).sort_values(ascending=False)
    mechanisms=[]
    for item in local['features']:
        feature='cell_temperature' if item['feature'] in ('max_temp_mean','max_temp_max','max_temp_end','min_temp_mean') else item['feature']
        matches=registry.knowledge.lookup_mechanism(feature,item['physical_direction'],request.chemistry or 'general')['matches']
        mechanisms.append(dict(feature=item['feature'],physical_direction=item['physical_direction'],matches=matches,
            message='机理仅作为待核对线索，不等于故障真值。' if matches else '现有知识库暂无支持该统计特征的已审核具体电化学机理；高风险评分不证明析锂或热失控。'))
    literature=registry.knowledge.search(SearchInput(query='Zhang realistic fault detection electric vehicle charging anomaly vehicle labels',scope='battery',doc_id='zhang2023evfault',top_k=3)) if request.literature else {}
    plt=pyplot();style(plt);plot_diagnostics={}
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained');top=importance.head(request.top_k).sort_values();ax.barh(top.index,top.values,color='#397f78');ax.set(title='Vehicle-representative high-risk segments · global attribution',xlabel='Mean absolute SHAP (log-odds)');plot_diagnostics['global']=figure_geometry(fig);fig.savefig(out/'shap_global.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained');items=list(reversed(local['features']));ax.barh([f"{i['feature']} = {i['value']:.4g}" for i in items],[i['shap_value'] for i in items],color=['#b75f51' if i['shap_value']>0 else '#397f78' for i in items]);ax.axvline(0,color='gray');ax.set(title=local['vehicle_id']+' · highest-risk segment',xlabel='SHAP log-odds contribution; positive raises anomaly score');plot_diagnostics['local']=figure_geometry(fig);fig.savefig(out/'shap_local.png',dpi=150,bbox_inches='tight');plt.close(fig)
    vehicle_predictions=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
    decision=vehicle_predictions[(vehicle_predictions.vehicle_id==local['vehicle_id'])&(vehicle_predictions.split==request.evaluation)].iloc[0]
    local['vehicle_decision']=dict(y_score=float(decision.y_score),threshold=float(decision.threshold),y_true=int(decision.y_true),y_pred=int(decision.y_pred),aggregation=run.config.vehicle_aggregation,threshold_scope=run.config.threshold_scope,threshold_objective=run.config.threshold_objective,threshold_source='training OOF vehicles only',score_scale='aggregated segment anomaly probability (0 to 1)')
    result=dict(kind='explanation',run_id=request.run_id,evaluation=request.evaluation,method=method,output_scale='anomaly log-odds (not vehicle probability)',n_evaluation=len(selected),n_features=len(fitted.columns),
        plot_diagnostics=plot_diagnostics,background=background,global_importance=[dict(feature=k,mean_abs_shap=v) for k,v in importance.items()],local=local,additivity_max_error=max_error,mechanisms=mechanisms,literature=literature,
        note='每辆评估车选最高风险片段作代表；全局重要性对这些代表片段等权。局部归因解释片段 log-odds，不能与非线性 q90 车辆聚合混为同一贡献。标签仅车辆级，物理偏离方向不等于 SHAP 符号，不推断故障类型/严重度/时刻。')
    return save_analysis(registry.store,ctx,out,result,request.run_id)
