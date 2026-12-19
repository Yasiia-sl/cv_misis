"""Static import check only. No user modules are executed."""
import ast
from pathlib import Path
import importlib.util
import sys
import warnings

def check(root):
    scripts=sorted(root.rglob('*.py'))
    modules={'.'.join(f.relative_to(root).with_suffix('').parts) for f in scripts}
    roots={m.split('.')[0] for m in modules}
    missing=set()
    external=set()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',SyntaxWarning)
        for f in scripts:
            tree=ast.parse(f.read_bytes(),filename=str(f))
            for node in ast.walk(tree):
                names=[]
                if isinstance(node,ast.ImportFrom):
                    names=[node.module or '']
                if isinstance(node,ast.Import):
                    names=[a.name for a in node.names]
                for name in names:
                    top=name.split('.')[0]
                    if top in roots:
                        if name not in modules and not any(m.startswith(name+'.') for m in modules):
                            missing.add(name)
                    elif top not in sys.stdlib_module_names:
                        external.add(top)
    print('Parsed Python modules:',len(scripts))
    print('Missing local modules:',sorted(missing))
    print('Unavailable external packages:',sorted(m for m in external if not importlib.util.find_spec(m)))
    return missing

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('reference/src')
    if not root.is_dir():
        sys.exit('Pass the path to the restored src directory.')
    sys.exit(bool(check(root)))
