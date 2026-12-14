"""Two explicit tiers; full discovers every existing test without exclusions."""
import argparse,json,os,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
# These integration tests train EV/GPU models, run AppContainer pipelines,
# load neural retrieval models or stop the native Qdrant process.
SLOW={
 'test_ux_inherit':('test_ev_',),
 'test_m2a':('test_http_endpoints_and_cli',),
 'test_m3a':('test_03','test_05','test_06'),
 'test_m3b':('test_01','test_02','test_05','test_07'),
 'test_m4a':('test_02','test_03','test_04','test_05','test_08'),
 'test_m4b':('test_',),
 'test_m5a':('test_01','test_02','test_05','test_08'),
 'test_m5b':('test_09',),
 'test_m6a':('test_01','test_02','test_03','test_06','test_07'),
 'test_m6b':('test_07',),
 'test_m6_hotfix':('test_05',),
}
def flatten(suite):
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from flatten(item)
        else:yield item
class TimedResult(unittest.TextTestResult):
    def startTest(self,test):self.started=time.perf_counter();super().startTest(test)
    def stopTest(self,test):
        self.timings.append({'id':test.id(),'seconds':time.perf_counter()-self.started});super().stopTest(test)
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.timings=[]
def main():
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--fast',action='store_true');g.add_argument('--full',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/m8',help='Directory for the test summary JSON')
    args=parser.parse_args()
    started=time.perf_counter();os.chdir(ROOT)
    all_tests=list(flatten(unittest.defaultTestLoader.discover(str(ROOT/'tests'))))
    selected=[t for t in all_tests if not args.fast or not any(t._testMethodName.startswith(p) for p in SLOW.get(t.__class__.__module__.split('.')[-1],()))]
    result=unittest.TextTestRunner(verbosity=2,resultclass=TimedResult).run(unittest.TestSuite(selected))
    report=dict(tier='fast' if args.fast else 'full',discovered=len(all_tests),selected=len(selected),run=result.testsRun,
        seconds=time.perf_counter()-started,success=result.wasSuccessful(),failures=[(t.id(),s) for t,s in result.failures],
        errors=[(t.id(),s) for t,s in result.errors],skipped=[(t.id(),s) for t,s in result.skipped],tests=result.timings,
        deferred=[t.id() for t in all_tests if t not in selected])
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/f"tests_{report['tier']}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('tier','discovered','run','seconds','success')},ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1
if __name__=='__main__':sys.exit(main())
