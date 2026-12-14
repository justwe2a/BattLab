"""Fit GPU dual heads; select weights and calibration from val only."""
import json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.routing.model import BASE,MODEL,TIERS,TASKS,DualRouter,read_data,VERSION
from battlab.routing.metrics import temperature,ece,select_threshold
from battlab.storage import ROOT

def main():
    if (MODEL/'weights.pt').exists():raise SystemExit('Saved v1 exists; do not silently overwrite a tested model')
    torch.set_num_threads(2);torch.manual_seed(0);np.random.seed(0);random.seed(0)
    assert torch.cuda.is_available()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    train,val=read_data('train'),read_data('val')  # Test labels are never loaded here.
    def pack(rows):
        tokens=tokenizer([r['text'] for r in rows],padding=True,truncation=True,max_length=128,return_tensors='pt')
        labels=torch.tensor([[TIERS.index(r['tier']),TASKS.index(r['task_type'])] for r in rows])
        return tokens,labels
    tx,ty=pack(train);vx,vy=pack(val)
    model=DualRouter(pretrained=True).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');loss_fn=torch.nn.CrossEntropyLoss()
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();best=float('inf');history=[]
    MODEL.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,9):
        model.train();losses=[]
        for ids in torch.randperm(len(train)).split(8):
            batch={k:v[ids].cuda() for k,v in tx.items()};labels=ty[ids].cuda();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                a,b=model(**batch);loss=(loss_fn(a,labels[:,0])+loss_fn(b,labels[:,1]))/2
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
        model.eval();outputs=[[],[]]
        with torch.inference_mode():
            for ids in torch.arange(len(val)).split(16):
                logits=model(**{k:v[ids].cuda() for k,v in vx.items()})
                for head in range(2):outputs[head].append(logits[head].float().cpu())
        logits=[torch.cat(z) for z in outputs]
        score=float((loss_fn(logits[0],vy[:,0])+loss_fn(logits[1],vy[:,1]))/2)
        item=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_nll=score,val_joint_accuracy=float(((logits[0].argmax(1)==vy[:,0])&(logits[1].argmax(1)==vy[:,1])).float().mean()),elapsed_seconds=time.perf_counter()-start)
        history.append(item);print(json.dumps(item),flush=True)
        if score<best:
            best=score;selected=epoch;best_logits=[z.numpy() for z in logits]
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},MODEL/'weights.pt')
    temperatures=[temperature(best_logits[i],vy[:,i].numpy()) for i in range(2)]
    probabilities=[softmax(best_logits[i]/temperatures[i],axis=1) for i in range(2)]
    correct=(probabilities[0].argmax(1)==vy[:,0].numpy())&(probabilities[1].argmax(1)==vy[:,1].numpy())
    confidence=np.minimum(probabilities[0].max(1),probabilities[1].max(1));threshold=select_threshold(confidence,correct)
    calibration=dict(temperatures=dict(zip(('tier','task'),temperatures)),threshold=threshold,threshold_policy='validation balanced accuracy of joint correctness; ties prefer greater coverage',calibration_split='val',validation_ids=[r['id'] for r in val],validation_groups=sorted({r['semantic_group'] for r in val}),heads={name:dict(ece_before=ece(softmax(best_logits[i],axis=1),vy[:,i]),ece_after=ece(probabilities[i],vy[:,i])) for i,name in enumerate(('tier','task'))},validation_coverage=float((confidence>=threshold).mean()))
    config=dict(version=VERSION,base_model='hfl/chinese-roberta-wwm-ext',revision='5c58d0b8ec1d9014354d691c538661bf00bfdb44',seed=0,max_length=128,batch_size=8,max_epochs=8,selected_epoch=selected,learning_rate=2e-5,weight_decay=.01,online_device='cpu',cpu_threads=2,train_ids=[r['id'] for r in train],train_groups=sorted({r['semantic_group'] for r in train}),calibration=calibration,train_seconds=time.perf_counter()-start,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,device=torch.cuda.get_device_name(),torch_version=torch.__version__)
    (MODEL/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'artifacts/m5b/training.json').write_text(json.dumps(dict(config=config,epochs=history),ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[dict(id=r['id'],gold_tier=r['tier'],gold_task=r['task_type'],tier_logits=best_logits[0][i].tolist(),task_logits=best_logits[1][i].tolist()) for i,r in enumerate(val)]
    (ROOT/'artifacts/m5b/validation_logits.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(calibration,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
