"""Generic Python worker: process/file boundary only; no scientific protocol enforcement."""
import sys,os,json,traceback,builtins
from pathlib import Path
workspace=Path.cwd().resolve()
# Runtime imports are read-only; experiment data/files are restricted to this namespace.
runtime=[Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
def within(path,root):return path==root or root in path.parents
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT))
        if not within(p,workspace) and not (not write and any(within(p,r) for r in runtime)):
            raise PermissionError('Benchmark process may only access its namespace and read-only Python runtime')
    if event in ('socket.connect','subprocess.Popen','os.system'):raise PermissionError('No external services or child processes in benchmark Python tool')
sys.addaudithook(audit)
# This observer records model input identities; it never changes splits or fit inputs.
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge,LinearRegression,ElasticNet,HuberRegressor,LogisticRegression
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from xgboost import XGBRegressor,XGBClassifier
from lightgbm import LGBMRegressor,LGBMClassifier
counter=0
for cls in (Pipeline,Ridge,LinearRegression,ElasticNet,HuberRegressor,LogisticRegression,DummyRegressor,DummyClassifier,RandomForestRegressor,RandomForestClassifier,XGBRegressor,XGBClassifier,LGBMRegressor,LGBMClassifier):
    for name in ('fit','predict','predict_proba'):
        if not hasattr(cls,name):continue
        original=getattr(cls,name)
        def wrapped(self,X,*a,_original=original,_name=name,**kw):
            ids=[str(v) for v in X.index] if isinstance(X,pd.DataFrame) else None
            with open('model_observations.jsonl','a',encoding='utf-8') as out:out.write(json.dumps({'code_file':sys.argv[1],'method':_name,'class':type(self).__name__,'object':id(self),'ids':ids,'columns':list(X.columns) if isinstance(X,pd.DataFrame) else None,'rows':len(X)})+'\n')
            return _original(self,X,*a,**kw)
        setattr(cls,name,wrapped)
try:exec(compile(Path(sys.argv[1]).read_text(encoding='utf-8'),sys.argv[1],'exec'),{'__name__':'__main__'})
except Exception:traceback.print_exc();sys.exit(1)
