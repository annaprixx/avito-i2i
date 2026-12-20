"""Повторный расчёт ответа из исходных данных."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Рассчитать также answer_extra.csv')
    parser.add_argument('--retrain', action='store_true', help='Заново обучить модели ранжирования')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    for name in ('catalog', 'history', 'requests', 'requests_extra'):
        path = root / 'data' / f'{name}.parquet'
        if not path.is_file():
            raise FileNotFoundError(f'В папке data нет {path.name}')

    def run(script, *options):
        print(f'Запуск {script}', flush=True)
        subprocess.run([sys.executable, '-u', script, *options], cwd=root, check=True)

    run('prepare.py')
    if args.retrain:
        run('vectors.py')
        run('samples.py')
        run('train.py')
    else:
        run('vectors.py', '--inference')

    model_dir = 'work' if args.retrain else 'models'
    options = [] if args.full else ['--stepik']
    run('predict.py', '--models', model_dir, '--output', 'output', *options)
    actual = sha256((root / 'output' / 'answer.csv').read_bytes()).hexdigest()
    reference = sha256((root / 'answer.csv').read_bytes()).hexdigest()
    if actual != reference:
        raise ValueError(f'Файл отличается от отправленного. SHA-256 нового файла: {actual}')
    print(f'answer.csv совпадает с отправленным. SHA-256: {actual}')
    if args.full:
        run('check.py', 'output')


if __name__ == '__main__':
    main()
