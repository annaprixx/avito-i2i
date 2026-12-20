"""Рекомендации и экспорт в формате задания."""
import time

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from prepare import work, data
from features import make_pairs, build, names
from samples import by_region, split_history, categories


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


def rank(model, found, x, mask):
    score = model.predict(x.reshape(-1, len(names)), prediction_type='RawFormulaVal',
                          thread_count=6).reshape(found.shape)
    score[mask] = -np.inf
    order = np.argsort(-score, axis=1, kind='stable')[:, :10]
    best = np.take_along_axis(found, order, axis=1)
    valid = ~np.take_along_axis(mask, order, axis=1)
    return [' '.join(map(str, row[ok].tolist())) for row, ok in zip(best, valid)]


def predict():
    start = time.time()
    model = CatBoostClassifier()
    model.load_model(str(work / 'recent.cbm'))
    assert model.feature_names_ == names
    sent = contacts().group_by('user_id').agg(pl.col('item_id').alias('sent'))
    queries = pl.read_parquet(work / 'queries.parquet')
    answers = []
    for category, cat in enumerate(categories()):
        q = queries.filter(pl.col('microcat_id') == cat).join(sent, on='user_id', how='left')
        history = pl.read_parquet(work / f'history_{cat}.parquet')
        empty = history.head(0)
        events = by_region(history)
        del history
        catalog = by_region(pl.read_parquet(work / f'catalog_{cat}.parquet'))
        groups = by_region(q)
        batch = []
        size = 0
        # Несколько небольших регионов можно оценить одним запуском модели.
        for region in sorted(groups):
            group = groups[region]
            h = events.pop(region, empty)
            found, x, items = recommend(h, catalog[region], group, category, region)
            ids = items[found]
            mask = found < 0
            batch.append((group['request_id'], ids, mask, x))
            size += len(group)
            if size >= 2000 or region == max(groups):
                all_ids = np.concatenate([b[1] for b in batch])
                all_mask = np.concatenate([b[2] for b in batch])
                features = np.concatenate([b[3] for b in batch])
                rows = rank(model, all_ids, features, all_mask)
                answers.append(pl.DataFrame({'request_id': pl.concat([b[0] for b in batch]),
                                             'item_ids': rows}))
                del features
                batch.clear()
                size = 0
        print(cat, 'запросов', len(q), 'секунд', round(time.time() - start), flush=True)

    result = pl.concat(answers)
    for suffix in ('_extra', ''):
        req = pl.read_parquet(data / f'requests{suffix}.parquet', columns=['request_id'])
        out = req.join(result, on='request_id', how='left', validate='1:1', maintain_order='left')
        assert out['item_ids'].null_count() == 0
        out.write_csv(f'answer{suffix}.csv', quote_style='never', line_terminator='\n')


if __name__ == '__main__':
    predict()
