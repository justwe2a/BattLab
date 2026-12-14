"""Run with .venv/Scripts/python.exe scripts/chat_cli.py --mode local."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.storage import Store
from battlab.orchestration.agent import Agent
from battlab.schemas import CreateExperiment,ChatInput,BranchInput

def main():
    parser=argparse.ArgumentParser(description='BattLab 交互式实验终端')
    parser.add_argument('--mode',choices=['auto','local','deepseek'],default='auto')
    parser.add_argument('--experiment');parser.add_argument('--directory')
    args=parser.parse_args();store=Store(args.directory);agent=Agent(store)
    exp=store.snapshot(args.experiment) if args.experiment else agent.create(CreateExperiment(mode=args.mode))
    eid=exp['id'];bid=exp['active_branch_id']
    print(f"BattLab | {exp['mode']} 模式 | {eid}\n输入自然语言；y 确认；/branches 查看分支；/branch ID 切换；/quit 退出。",flush=True)
    def event(value):
        print(f"  [{value['status']}] {value['tool']}",flush=True)
        if value['status']=='completed' and value['tool']=='run_experiment':
            for run in value['result']['runs']:
                for split,metrics in run['metrics'].items():
                    print(f"  {run['model']} / {split}: RMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, MAPE={metrics['MAPE_percent']:.3f}%",flush=True)
        if value['status']=='completed' and value['tool']=='plot_artifacts':
            for item in value['result']['artifacts']:print('  图表文件：'+item['path'],flush=True)
    while True:
        try:text=input(f'你 [{bid[-5:]}]> ').strip()
        except (EOFError,KeyboardInterrupt):break
        if not text:continue
        if text in ('/quit','exit','quit'):break
        try:
            if text=='/branches':
                for branch in store.snapshot(eid)['branches']:print(branch['id'],branch['description'])
                continue
            if text.startswith('/branch '):
                bid=agent._context(eid,text.split(maxsplit=1)[1]).branch_id;print('已切换到',bid);continue
            if text.startswith('/newbranch '):
                result=agent.branch(eid,BranchInput(description=text.split(maxsplit=1)[1]));bid=result['branch_id'];print(result);continue
            if text.lower() in ('y','yes') or text=='确认':output=agent.confirm(eid,callback=event)
            else:output=agent.chat(eid,ChatInput(message=text,branch_id=bid),callback=event)
            bid=output.branch_id;print('\nBattLab> '+output.message+'\n',flush=True)
        except Exception as error:print(f'执行失败：{type(error).__name__}: {error}',flush=True)

if __name__=='__main__':main()
