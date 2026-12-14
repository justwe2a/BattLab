"""Readable comparison figures with conditions separated from model labels."""
from collections import Counter
import textwrap
import numpy as np
from .presentation import MODEL_NAMES,EVALUATIONS,WINDOWS

def style(plt):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.facecolor':'#fafbf9','figure.facecolor':'white','axes.labelcolor':'#38443e',
        'axes.titleweight':'normal','font.size':10})

def labels_and_conditions(runs,evaluation):
    counts=Counter(r['model'] for r in runs);labels=[];conditions=[]
    for i,r in enumerate(runs,1):
        config=r['config'];name=MODEL_NAMES.get(r['model'],r['model'])
        labels.append(name+(f' ({i})' if counts[r['model']]>1 else ''))
        window=WINDOWS.get(config['window'],config['window'])
        if config.get('target_kind','total_life')!='total_life':
            window=f"截至观测圈历史 · 每 {config['sampling_step']} 圈采样"
            if config['target_kind']=='soh':window+=f" · 提前 {config['soh_horizon']} 圈"
        if config['window']=='early_n':window=f"早期前 {config.get('observation_n')} 圈"
        condition=window if config['window']=='provided_features' else f"{window} · {'去尖峰容量' if config['despike_capacity'] else '原始容量'}"
        conditions.append(condition)
    unique=list(dict.fromkeys(conditions))
    subtitle=EVALUATIONS.get(evaluation,evaluation)+' · '+ (unique[0] if len(unique)==1 else '；'.join(f'{i}: {c}' for i,c in enumerate(conditions,1)))
    return labels,'\n'.join(textwrap.wrap(subtitle,width=90))

def geometry(fig):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
    legends=[list(legend.get_window_extent(renderer).bounds) for legend in fig.legends]
    return {'canvas_pixels':[w,h],'legend_bounds':legends,'legend_inside_canvas':all(x>=-1 and y>=-1 and x+dx<=w+1 and y+dy<=h+1 for x,y,dx,dy in legends)}

def comparison(plt,runs,evaluation):
    unit='SOH比例' if runs[0]['config'].get('target_kind')=='soh' else '圈'
    style(plt);labels,subtitle=labels_and_conditions(runs,evaluation)
    fig,axes=plt.subplots(1,2,figsize=(max(10,min(16,len(runs)*1.5)),5.2))
    fig.subplots_adjust(top=.73,bottom=.17,wspace=.27)
    fig.suptitle('模型误差对比',y=.98,fontsize=16)
    fig.text(.5,.895,subtitle,ha='center',va='top',fontsize=9,color='#52625a')
    scales=[]
    for ax,key in zip(axes,('RMSE','MAE')):
        values=[r['metrics'][evaluation][key] for r in runs];ordered=sorted(values,reverse=True)
        log=len(ordered)>1 and ordered[0]>8*max(ordered[1],1e-12)
        display=np.maximum(values,max(min(v for v in values if v>0)*.1,1e-9)) if any(v>0 for v in values) else values
        bars=ax.bar(range(len(values)),display,color=['#397d68','#82a496','#d39961','#647d9e']*(len(values)//4+1))
        if log:ax.set_yscale('log');ax.set_ylim(max(min(display)*.4,1e-10),max(display)*3)
        else:ax.set_ylim(0,max(max(values)*1.22,1e-6))
        for bar,value in zip(bars,values):ax.annotate(f'{value:.3f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(len(labels)),labels,fontsize=10,rotation=15 if len(labels)>6 else 0)
        ax.set_ylabel(key+'（'+unit+'）'+(' · 对数轴' if log else ''));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        scales.append('log' if log else 'linear')
    return fig,{'yscales':scales,'bar_values':{k:[r['metrics'][evaluation][k] for r in runs] for k in ('RMSE','MAE')},**geometry(fig)}

def scatter(plt,runs,frames,evaluation):
    target={'soh':'SOH（比例）','remaining_cycles':'剩余寿命（圈）','total_life':'总寿命（圈）'}.get(runs[0]['config'].get('target_kind','total_life'))
    style(plt);labels,subtitle=labels_and_conditions(runs,evaluation)
    truth=np.concatenate([f.y_true for f in frames]);pred=np.concatenate([f.y_pred for f in frames])
    span=max(float(np.ptp(truth)),1e-3);low=max(0,float(min(truth))-.15*span);high=float(max(truth))+.15*span
    extreme=bool(max(pred)>high+2*span or min(pred)<low-2*span)
    fig,axes=plt.subplots(1,2 if extreme else 1,figsize=(12 if extreme else 8,5.8),squeeze=False)
    fig.subplots_adjust(top=.70,bottom=.13,wspace=.27)
    fig.suptitle('预测与参考'+target,y=.98,fontsize=16)
    fig.text(.5,.91,subtitle,ha='center',va='top',fontsize=9,color='#52625a')
    for index,ax in enumerate(axes[0]):
        for label,frame in zip(labels,frames):
            ax.scatter(frame.y_true,frame.y_pred,s=22,alpha=.75,label=label)
            if extreme and index==0:
                bad=frame.iloc[np.argmax(abs(frame.y_pred.to_numpy()-frame.y_true.to_numpy()))]
                if bad.y_pred>high or bad.y_pred<low:ax.annotate(str(bad.cell_id),(bad.y_true,bad.y_pred),xytext=(4,0),textcoords='offset points',fontsize=8)
        if extreme and index==0:
            ylow=min(low,float(min(pred))-.08*max(span,float(np.ptp(pred))));yhigh=max(high,float(max(pred))+.08*max(span,float(np.ptp(pred))))
        else:ylow,yhigh=low,high
        ax.plot([low,high],[low,high],color='#9ba5a0',ls='--',lw=1,label='理想预测')
        ax.set(xlim=(low,high),ylim=(ylow,yhigh),xlabel='参考'+target,ylabel='预测'+target,title='全范围 · 保留离群点' if extreme and index==0 else '主分布聚焦' if extreme else '')
        ax.grid(alpha=.15)
    handles,names=axes[0][0].get_legend_handles_labels()
    fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.82),ncol=min(4,len(names)),frameon=False,fontsize=9)
    return fig,{'dual_panel':extreme,'focus_bounds':[low,high],'outlier_count':int(((pred<low)|(pred>high)).sum()),**geometry(fig)}
