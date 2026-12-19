"""Reproduce the included results in isolation, then compare them with the stored CSVs."""
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))


def equal(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10)
    except ValueError:
        return False


def compare(actual, expected):
    a, b = read(actual), read(expected)
    if len(a) != len(b):
        raise ValueError(f'{actual.name}: row count differs')
    for i, (x, y) in enumerate(zip(a, b), 1):
        if len(x) != len(y) or not all(equal(u, v) for u, v in zip(x, y)):
            raise ValueError(f'{actual.name}: difference in row {i}')
    return len(a)-1


def main():
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        results = cwd/'results'
        results.mkdir()
        shutil.copy(ROOT/'results/matrices.csv', results)
        for file in ROOT.glob('*.py'):
            shutil.copy(file, cwd)
        for args in [('metrics.py',), ('rle_study.py',), ('context_study.py',),
                     ('archive.py', ROOT/'reference/notebooks','--out',results),
                     ('experiment.py', ROOT/'samples','--out',results)]:
            subprocess.run([sys.executable, *args], cwd=cwd, check=True)
        target=ROOT/'run'/'verified'
        target.mkdir(parents=True,exist_ok=True)
        lines=[]
        for name in ['recalculated','allocation','roundtrip','aspp','stages','examples',
                     'single_channel','edges']:
            file=results/(name+'.csv')
            rows=compare(file,ROOT/'results'/file.name)
            lines.append(f'OK {file.name}: {rows}')
            shutil.copy(file,target/file.name)
        summary='\n'.join(lines)+'\n'
        (target/'verification.txt').write_text(summary,encoding='utf-8')
        print(summary)


if __name__ == '__main__':
    main()
