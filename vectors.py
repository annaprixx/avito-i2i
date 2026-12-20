"""Векторы объявлений по действиям во всех регионах одной микрокатегории."""
from argparse import ArgumentParser
from time import perf_counter

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from prepare import work, day

dims = 40
days = [1, 2, 3, 5, 7, 0]


def fit(user, item, age, event, n_users, n_items):
    # Повторные просмотры одного объявления суммируем.
    value = np.array([1., 3., 5.], np.float32)[event]
    value /= 1 + age / (14 * day)
    mat = csr_matrix((value, (user, item)), shape=(n_users, n_items))
    mat.data = (1 + 6 * np.sqrt(np.minimum(mat.data, 8))).astype(np.float32)

    # На редких объявлениях мало совпадений, их оставляем для обычного поиска.
    common = np.bincount(mat.indices, minlength=n_items) >= 4
    mat = mat[:, common]
    active = np.diff(mat.indptr) >= 3
    mat = mat[active]
    with threadpool_limits(limits=1, user_api='blas'):
        model = AlternatingLeastSquares(factors=dims, regularization=0.25, iterations=4,
                                       random_state=42, num_threads=6)
        model.fit(mat, show_progress=False)
    return common, active, model.item_factors, model.user_factors


def prepare_vectors(vector_days=days):
    folder = work / 'vectors'
    folder.mkdir(exist_ok=True)
    start = perf_counter()
    files = sorted(work.glob('history_*.parquet'), key=lambda p: p.stat().st_size)
    for path in files:
        cat = path.stem.split('_')[1]
        h = pl.read_parquet(path, columns=['item_id', 'user_id', 'event', 'time'])
        users, u = np.unique(h['user_id'].to_numpy(), return_inverse=True)
        items, i = np.unique(h['item_id'].to_numpy(), return_inverse=True)
        u, i = u.astype(np.int32), i.astype(np.int32)
        event = h['event'].to_numpy()
        time = h['time'].to_numpy()
        for d in vector_days:
            target = folder / f'{cat}_{d}.npz'
            if target.exists():
                continue
            cut = -d * day
            use = time < cut
            common, active, x, y = fit(u[use], i[use], cut - time[use], event[use],
                                       len(users), len(items))
            assert np.isfinite(x).all() and np.isfinite(y).all()
            # Для покупателей достаточно сохранить векторы участников недавних просмотров.
            recent = np.zeros(len(users), bool)
            recent[u[use & (time >= cut - 21600)]] = True
            np.savez(target, items=items[common], users=users[active & recent],
                     products=x.astype(np.float16), buyers=y[recent[active]].astype(np.float16))
            del x, y
            print(cat, d, int(common.sum()), round(perf_counter()-start), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()
    prepare_vectors((0,) if args.inference else days)
