"""Рекомендации и экспорт в формате задания."""
import time
from pathlib import Path
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from catboost import CatBoost

from prepare import work, data
from features import make_pairs, build, names
from samples import by_region, split_history, categories


predict_lock = Lock()


def contacts():
    # Категория могла поменяться. Проверяем переписку по всей истории.
    return (pl.scan_parquet(data / 'history.parquet')
            .filter((pl.col('event_type') == 'first_text_message') &
                    (pl.col('event_time_offset_us') < 0))
            .select('user_id', 'item_id')
            .unique()
            .collect(engine='streaming'))


def blocked_items(q, items):
    messages = (q.with_row_index('row').select('row', 'sent')
                .explode('sent').drop_nulls().sort('row'))
    ids = messages['sent'].to_numpy()
    pos = np.searchsorted(items, ids)
    keep = (pos < len(items)) & (items[np.minimum(pos, len(items)-1)] == ids)
    rows = messages['row'].to_numpy()[keep]
    counts = np.bincount(rows, minlength=len(q))
    start = np.zeros(len(q) + 1, np.int32)
    start[1:] = counts.cumsum()
    return start, pos[keep].astype(np.int32)


def recommend(h, catalog, q, category, region):
    history, sizes, buyers, anchors, active_ids, cities, items = split_history(h, catalog, q)
    n_users, n_items, n_places = sizes
    start, ids, pair, stats, place = make_pairs(*history, 0, n_users, n_items)
    active = np.zeros(n_items, bool)
    active[active_ids] = True
    place[active_ids] = cities
    block_start, block_ids = blocked_items(q, items)
    found, x = build(buyers, anchors, start, ids, pair, stats, place, active,
                     n_places, category, region, block_start, block_ids)
    return found, x, items


def rank(models, found, x, mask):
    rows = x.reshape(-1, len(names))
    score = np.zeros(len(rows))
    for model in models:
        for i in range(0, len(rows), 50000):
            part = rows[i:i + 50000]
            score[i:i + len(part)] += model.predict(part, prediction_type='RawFormulaVal',
                                                     thread_count=2, verbose=False)
    score = (score / len(models)).reshape(found.shape)
    score[mask] = -np.inf
    order = np.argsort(-score, axis=1, kind='stable')[:, :10]
    best = np.take_along_axis(found, order, axis=1)
    valid = ~np.take_along_axis(mask, order, axis=1)
    return [' '.join(map(str, row[ok].tolist())) for row, ok in zip(best, valid)]


def predict_region(group, h, catalog, category, region, models):
    found, x, items = recommend(h, catalog, group, category, region)
    # Признаки считаем параллельно, общую модель вызываем по очереди.
    with predict_lock:
        rows = rank(models, items[found], x, found < 0)
    return pl.DataFrame({'request_id': group['request_id'], 'item_ids': rows})


def predict(public_only=False):
    start = time.time()
    models = []
    for file in ['point.cbm', 'list.cbm']:
        model = CatBoost()
        model.load_model(str(work / file))
        assert model.feature_names_ == names
        models.append(model)
    sent = contacts().group_by('user_id').agg(pl.col('item_id').alias('sent'))
    queries = pl.read_parquet(work / 'queries.parquet')
    if public_only:
        req = pl.read_parquet(data / 'requests.parquet', columns=['request_id'])
        queries = queries.join(req, on='request_id', how='semi')
    answers = []
    for category, cat in enumerate(categories()):
        q = queries.filter(pl.col('microcat_id') == cat).join(sent, on='user_id', how='left')
        if not len(q):
            continue
        history = pl.read_parquet(work / f'history_{cat}.parquet')
        empty = history.head(0)
        events = by_region(history)
        del history
        catalog = by_region(pl.read_parquet(work / f'catalog_{cat}.parquet'))
        groups = by_region(q)
        # В разных регионах кандидаты независимы.
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = []
            for region in sorted(groups, key=lambda r: len(groups[r]), reverse=True):
                job = pool.submit(predict_region, groups[region], events.pop(region, empty),
                                  catalog[region], category, region, models)
                jobs.append(job)
            answers.extend(job.result() for job in jobs)
        print(cat, 'запросов', len(q), 'секунд', round(time.time() - start), flush=True)

    result = pl.concat(answers)
    suffixes = [''] if public_only else ['_extra', '']
    for suffix in suffixes:
        req = pl.read_parquet(data / f'requests{suffix}.parquet', columns=['request_id'])
        out = req.join(result, on='request_id', how='left', validate='1:1', maintain_order='left')
        assert out['item_ids'].null_count() == 0
        path = Path(__file__).with_name(f'answer{suffix}.csv')
        out.write_csv(path, quote_style='never', line_terminator='\n')


if __name__ == '__main__':
    predict()
