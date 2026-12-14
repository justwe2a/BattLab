import time
"""Exercise real HTTP upload, plan versioning, training and artifact downloads."""
import argparse
import json
import urllib.request
import urllib.error
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def verify(base='http://127.0.0.1:8000'):
    def call(path,body=None,method=None):
        data=json.dumps(body).encode() if body is not None else None
        req=urllib.request.Request(base+'/api'+path,data=data,method=method,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)
    results=[]
    for filename in ('synthetic_features.csv','synthetic_cycles.xlsx'):
        boundary='BattLabSampleUpload'
        data=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()+(ROOT/'data/samples'/filename).read_bytes()+f'\r\n--{boundary}--\r\n'.encode()
        req=urllib.request.Request(base+'/api/imports',data=data,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
        with urllib.request.urlopen(req) as response:iid=json.load(response)['import_id']
        preview=call(f'/imports/{iid}/preview');config=preview['inferred']
        if filename.endswith('xlsx'):
            assert len(preview['sheets'])==2
            call(f'/imports/{iid}/preview?sheet=cycles')
            config['nominal_capacity_ah']=1.1
        card=call(f'/imports/{iid}/confirm',config)
        exp=call('/experiments',{'title':'M2-B HTTP · '+filename,'dataset_id':card['dataset_id'],'mode':'local'})
        eid=exp['id'];root=f'/experiments/{eid}'
        plan=call(root+'/chat',{'message':'dummy ridge xgboost CV 和测试'})['plan']
        updated=call(root+'/plan',{'branch_id':plan['branch_id'],'plan_version':plan['version'],'config':plan['config']},'PATCH')
        try:call(root+'/confirm',{'branch_id':plan['branch_id'],'plan_version':plan['version']})
        except urllib.error.HTTPError as error:assert error.code==409
        else:raise AssertionError('Stale plan was accepted')
        confirm={'branch_id':updated['branch_id'],'plan_version':updated['version']}
        result=call(root+'/confirm',confirm);again=call(root+'/confirm',confirm)
        assert result['task_id']==again['task_id']
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            task=call('/tasks/'+result['task_id'])
            if task['status'] in ('completed','failed','cancelled'):break
            time.sleep(.05)
        assert task['status']=='completed',task
        assert call(root+'/confirm',confirm)['result']==task['result']
        snapshot=call(root);assert len(snapshot['runs'])==3
        run=snapshot['runs'][1]
        errors=call(root+'/tools/inspect_errors',{'run_id':run['id'],'evaluation':'test'})
        if filename.endswith('xlsx'):
            call(root+'/tools/plot_artifacts',{'kind':'cell_capacity_curve','cell_id':errors['cells'][0]['cell_id'],'first_n':100})
        png=next(a for a in snapshot['artifacts'] if a['kind']=='model_comparison')
        with urllib.request.urlopen(base+'/api/artifacts/'+png['id']) as r:assert r.read().startswith(b'\x89PNG')
        results.append({'filename':filename,'import_id':iid,'data_card':card,'experiment_id':eid,
            'runs':[{'id':r['id'],'model':r['model'],'metrics':r['result']['metrics']} for r in snapshot['runs']],
            'stale_status':409,'repeat_confirm_same_result':True,'png_download':True})
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8000');args=parser.parse_args()
    result=verify(args.base);folder=ROOT/'artifacts/m2b_verification';folder.mkdir(exist_ok=True)
    (folder/'http_scenario.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
