"""Подготовить локальную копию выборки из открытого репозитория. Сверка контрольных сумм."""

from pathlib import Path
import hashlib, csv, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://raw.githubusercontent.com/715215778/Surface-defect-segmentation-of-steel/ad6dcef0a960f7386138c5cb2de3112f15078049/NEU_DET_Seg"
ROOT = Path(__file__).resolve().parent


def fetch(task):
    path, digest = task
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Чужой файл {path}")
        return
    url = f"{BASE}/{path.parent.name}_dir/train/{path.name}"
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(url)
            path.write_bytes(data)
            return
        except OSError:
            if i == 2:
                raise
            time.sleep(i + 1)


def main(dest):
    tasks = []
    for name in ["sources"]:
        with open(ROOT / f"{name}.csv") as f:
            for r in csv.DictReader(f):
                for sub, ext, field in [
                    ("img", ".jpg", "image_sha256"),
                    ("ann", ".png", "annotation_sha256"),
                ]:
                    (dest / sub).mkdir(exist_ok=True, parents=True)
                    tasks.append((dest / sub / (r["name"] + ext), r[field]))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, tasks))
    print(len(tasks), "файлов проверено")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
