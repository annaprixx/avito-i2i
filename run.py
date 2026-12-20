"""Запуск всех шагов из папки проекта."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    for name in ['catalog', 'history', 'requests', 'requests_extra']:
        path = root / 'data' / f'{name}.parquet'
        if not path.is_file():
            raise FileNotFoundError(f'В папке data нет {path.name}')
    # Каждый шаг освобождает память перед следующим.
    for script in ['prepare', 'vectors', 'samples', 'train', 'predict', 'check']:
        print(f'Запуск {script}.py', flush=True)
        subprocess.run([sys.executable, '-u', f'{script}.py'], cwd=root, check=True)


if __name__ == '__main__':
    main()
