"""Fast feedback for obvious unsafe code. AppContainer is the security boundary."""
import ast
import re

ALLOWED={'numpy','scipy','pandas','sklearn','xgboost','lightgbm','torch','math'}
DENIED={'eval','exec','compile','__import__','open','input','getattr','setattr','delattr','globals','locals','vars','breakpoint'}

class UnsafeCode(ValueError):pass

def check_source(source):
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module or '']
            if any(n.split('.')[0] not in ALLOWED for n in names):raise UnsafeCode('禁止导入：'+', '.join(names))
        super_init=isinstance(node,ast.Attribute) and node.attr=='__init__' and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='super'
        if isinstance(node,ast.Attribute) and ((node.attr.startswith('_') and not super_init) or node.attr in {'system','popen','load','save','read_csv','read_parquet','read_pickle','to_pickle','to_csv','to_parquet','fromfile','tofile','loadtxt','savetxt'}):raise UnsafeCode('禁止文件、反射或系统访问：'+node.attr)
        if isinstance(node,ast.Name) and node.id in DENIED:raise UnsafeCode('禁止调用：'+node.id)
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and (re.match(r'^[A-Za-z]:[\\/]|^[/\\]|^[a-z]+://',node.value) or '..' in node.value.split('/')):raise UnsafeCode('禁止绝对路径或越界路径')
    if not any(isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name=='build_model' for n in tree.body):raise ValueError('需要 build_model() 返回具备 fit/predict 的模型')
    return tree
