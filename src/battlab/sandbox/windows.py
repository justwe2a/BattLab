from ..execution import emit, checkpoint, cancelled
"""AppContainer (no capabilities) + kill-on-close Job Object, not a cwd sandbox.

Runtime directories get read/execute access for the sandbox package SID only.
A named mutex serializes workers; each node ACL is revoked before the next one.
Only the current worker directory gets write access. No project/data/key grant.
See learn.microsoft.com/windows/win32/secauthz/implementing-an-appcontainer.
"""
import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import csv

_lock=threading.RLock()
_runtime_granted=False

P=C.c_void_p;SIZE=C.c_size_t
class SI(C.Structure):
    _fields_=[('cb',W.DWORD),('reserved',W.LPWSTR),('desktop',W.LPWSTR),('title',W.LPWSTR),
        ('x',W.DWORD),('y',W.DWORD),('xs',W.DWORD),('ys',W.DWORD),('xc',W.DWORD),('yc',W.DWORD),
        ('fill',W.DWORD),('flags',W.DWORD),('show',W.WORD),('reserved2size',W.WORD),('reserved2',P),('stdin',P),('stdout',P),('stderr',P)]
class SIX(C.Structure):_fields_=[('si',SI),('attrs',P)]
class PI(C.Structure):_fields_=[('process',P),('thread',P),('pid',W.DWORD),('tid',W.DWORD)]
class CAPS(C.Structure):_fields_=[('sid',P),('capabilities',P),('count',W.DWORD),('reserved',W.DWORD)]
class BASIC(C.Structure):
    _fields_=[('perProcess',C.c_int64),('perJob',C.c_int64),('flags',W.DWORD),('minWS',SIZE),('maxWS',SIZE),('active',W.DWORD),('affinity',SIZE),('priority',W.DWORD),('scheduling',W.DWORD)]
class IO(C.Structure):_fields_=[(n,C.c_uint64) for n in ['read','write','other','readBytes','writeBytes','otherBytes']]
class LIMIT(C.Structure):_fields_=[('basic',BASIC),('io',IO),('processMemory',SIZE),('jobMemory',SIZE),('peakProcess',SIZE),('peakJob',SIZE)]
class MEM(C.Structure):_fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(n,SIZE) for n in ['peakWS','ws','peakPaged','paged','peakNonPaged','nonPaged','pagefile','peakPagefile','private']]

def bind(dll,name,args,ret):
    fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret;return fn

def _launch(workspace,script='runner.py',timeout=60):
    global _runtime_granted
    if os.name!='nt':raise RuntimeError('This sandbox requires Windows AppContainer')
    work=Path(workspace).resolve();kernel=C.WinDLL('kernel32',use_last_error=True);user=C.WinDLL('userenv',use_last_error=True);adv=C.WinDLL('advapi32',use_last_error=True)
    name='BattLab.IsolatedModel';sid=P();sid_string=W.LPWSTR()
    create=bind(user,'CreateAppContainerProfile',[W.LPCWSTR,W.LPCWSTR,W.LPCWSTR,P,W.DWORD,C.POINTER(P)],C.c_long)
    hr=create(name,name,'BattLab isolated custom model',None,0,C.byref(sid))
    if hr<0:
        hr=bind(user,'DeriveAppContainerSidFromAppContainerName',[W.LPCWSTR,C.POINTER(P)],C.c_long)(name,C.byref(sid))
        if hr<0:raise OSError(f'AppContainer SID HRESULT {hr:#x}')
    bind(adv,'ConvertSidToStringSidW',[P,C.POINTER(W.LPWSTR)],W.BOOL)(sid,C.byref(sid_string));sid_text=sid_string.value
    close=bind(kernel,'CloseHandle',[P],W.BOOL);job=None;info=PI();attrs=None;granted=[]
    def check(ok):
        if not ok:raise C.WinError(C.get_last_error())
    def acl(path,permission,revoke=True):
        result=subprocess.run(['icacls',str(path),'/grant',f'*{sid_text}:(OI)(CI){permission}','/Q'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:raise OSError('Cannot grant AppContainer runtime access: '+result.stderr.decode(errors='replace'))
        if revoke:granted.append(path)
    try:
        if not _runtime_granted:
            for path in (Path(sys.prefix),Path(sys.base_prefix)):acl(path,'RX',False)
            _runtime_granted=True
        who=subprocess.run(['whoami','/user','/fo','csv','/nh'],capture_output=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        owner=list(csv.reader(who.stdout.decode(errors='replace').splitlines()))[0][1]
        subprocess.run(['icacls',str(work),'/grant',f'*{owner}:(OI)(CI)F','/Q'],capture_output=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        acl(work,'M')
        subprocess.run(['icacls',str(work),'/setintegritylevel','(OI)(CI)L','/T','/Q'],check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        size=SIZE();init=bind(kernel,'InitializeProcThreadAttributeList',[P,W.DWORD,W.DWORD,C.POINTER(SIZE)],W.BOOL)
        init(None,1,0,C.byref(size));attrs=C.create_string_buffer(size.value);check(init(attrs,1,0,C.byref(size)))
        caps=CAPS(sid,None,0,0)
        check(bind(kernel,'UpdateProcThreadAttribute',[P,W.DWORD,SIZE,P,SIZE,P,P],W.BOOL)(attrs,0,0x20009,C.byref(caps),C.sizeof(caps),None,None))
        si=SIX();si.si.cb=C.sizeof(si);si.attrs=C.cast(attrs,P)
        env={'SYSTEMROOT':os.environ['SYSTEMROOT'],'WINDIR':os.environ['SYSTEMROOT'],
             'PATH':str(Path(sys.executable).parent)+';'+os.environ['SYSTEMROOT']+'\\System32',
             'TEMP':str(work),'TMP':str(work),'LOCALAPPDATA':str(work),
             'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
             'HF_HOME':str(work/'cache'),'TORCH_HOME':str(work/'cache'),
             'TORCHINDUCTOR_CACHE_DIR':str(work/'cache/inductor'),'USERNAME':'BattLabSandbox'}
        block=C.create_unicode_buffer('\0'.join(f'{k}={v}' for k,v in sorted(env.items()))+'\0\0')
        # venv python.exe is a redirector which spawns a child. Use the base
        # interpreter directly so the one-process Job boundary stays meaningful.
        bootstrap=work/'bootstrap.py'
        bootstrap.write_text('import sys,runpy\nsys.path.insert(0,'+repr(str(Path(sys.prefix)/'Lib/site-packages'))+')\nrunpy.run_path('+repr(str(work/script))+',run_name="__main__")\n',encoding='utf-8')
        cmd=C.create_unicode_buffer(subprocess.list2cmdline([sys._base_executable,'-I','-B','-X','utf8',str(bootstrap)]))
        createprocess=bind(kernel,'CreateProcessW',[W.LPCWSTR,W.LPWSTR,P,P,W.BOOL,W.DWORD,P,W.LPCWSTR,P,C.POINTER(PI)],W.BOOL)
        check(createprocess(None,cmd,None,None,False,0x80000|0x400|0x08000000|4,block,str(work),C.byref(si),C.byref(info)))
        job=bind(kernel,'CreateJobObjectW',[P,W.LPCWSTR],P)(None,None);check(job)
        limits=LIMIT();limits.basic.flags=0x2000|0x8;limits.basic.active=1
        check(bind(kernel,'SetInformationJobObject',[P,C.c_int,P,W.DWORD],W.BOOL)(job,9,C.byref(limits),C.sizeof(limits)))
        check(bind(kernel,'AssignProcessToJobObject',[P,P],W.BOOL)(job,info.process))
        bind(kernel,'ResumeThread',[P],W.DWORD)(info.thread)
        wait=bind(kernel,'WaitForSingleObject',[P,W.DWORD],W.DWORD);start=time.perf_counter();peak=0;timed_out=False;was_cancelled=False
        psapi=C.WinDLL('psapi',use_last_error=True);getmem=bind(psapi,'GetProcessMemoryInfo',[P,P,W.DWORD],W.BOOL)
        emit('sandbox_started', pid=int(info.pid))
        while wait(info.process,100)==258:
            if cancelled():
                bind(kernel,'TerminateJobObject',[P,W.UINT],W.BOOL)(job,125);wait(info.process,5000);was_cancelled=True;break
            mem=MEM();mem.cb=C.sizeof(mem)
            if getmem(info.process,C.byref(mem),C.sizeof(mem)):peak=max(peak,mem.peakWS)
            if time.perf_counter()-start>timeout:
                bind(kernel,'TerminateJobObject',[P,W.UINT],W.BOOL)(job,124);wait(info.process,5000);timed_out=True;break
        code=W.DWORD();check(bind(kernel,'GetExitCodeProcess',[P,C.POINTER(W.DWORD)],W.BOOL)(info.process,C.byref(code)))
        return dict(exit_code=int(code.value),timed_out=timed_out,cancelled=was_cancelled,pid=int(info.pid),peak_memory_mib=peak/2**20,
                    elapsed_seconds=time.perf_counter()-start,isolation='Windows AppContainer; no capabilities; Job active process limit 1',environment_keys=sorted(env))
    finally:
        if job:close(job)
        if info.process:
            code=W.DWORD()
            if bind(kernel,'GetExitCodeProcess',[P,C.POINTER(W.DWORD)],W.BOOL)(info.process,C.byref(code)) and code.value==259:
                bind(kernel,'TerminateProcess',[P,W.UINT],W.BOOL)(info.process,124)
                bind(kernel,'WaitForSingleObject',[P,W.DWORD],W.DWORD)(info.process,5000)
            close(info.process)
        if info.thread:close(info.thread)
        if attrs:bind(kernel,'DeleteProcThreadAttributeList',[P],None)(attrs)
        for path in granted:
            subprocess.run(['icacls',str(path),'/remove:g',f'*{sid_text}','/Q'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        bind(user,'DeleteAppContainerProfile',[W.LPCWSTR],C.c_long)(name)
        if sid:bind(adv,'FreeSid',[P],P)(sid)
        if sid_string:bind(kernel,'LocalFree',[P],P)(sid_string)

def launch(workspace,script='runner.py',timeout=60):
    """Serialize ACL grants across hosts; revoke node access before the next worker."""
    while not _lock.acquire(timeout=.1): checkpoint()
    try:
        kernel=C.WinDLL('kernel32',use_last_error=True)
        mutex=bind(kernel,'CreateMutexW',[P,W.BOOL,W.LPCWSTR],P)(None,False,'Local\\BattLabIsolatedModel')
        if not mutex:raise C.WinError(C.get_last_error())
        try:
            while bind(kernel,'WaitForSingleObject',[P,W.DWORD],W.DWORD)(mutex,100)==258: checkpoint()
            checkpoint()
            return _launch(workspace,script,timeout)
        finally:
            bind(kernel,'ReleaseMutex',[P],W.BOOL)(mutex)
            bind(kernel,'CloseHandle',[P],W.BOOL)(mutex)

    finally: _lock.release()
