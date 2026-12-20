"""Временные срезы для обучения и получения ответов."""
import time
from wide import make_graph

import numpy as np
import polars as pl

from prepare import work, day
from features import make_pairs, candidates, labels, local_queries


def encode(values):
    keys, codes = np.unique(values, return_inverse=True)
    return keys, codes.astype(np.int32)


def to_array(series):
    return series.to_numpy().astype(np.int32)


def by_region(frame):
    parts = frame.partition_by('region_id', as_dict=True)
    return {key[0]: part for key, part in parts.items() if key[0] is not None}


def split_history(h, catalog=None, queries=None):
    # Заменяем длинные идентификаторы на номера строк.
    num = len(h)
    test = queries is not None
    if test:
        users = pl.concat([h['user_id'], queries['user_id']])
        products = pl.concat([h['item_id'], catalog['item_id']])
        cities = pl.concat([h['location_id'], catalog['location_id']])
    else:
        users, products, cities = h['user_id'], h['item_id'], h['location_id']
    people, user = encode(users.to_numpy())
    items, item = encode(products.to_numpy())
    places, city = encode(cities.to_numpy())
    clock = to_array(h['time'])
    event = h['event'].to_numpy()
    order = np.lexsort((item[:num], -clock, user[:num]))
    history = (user[order], item[order], clock[order], event[order].copy(), city[order])
    sizes = len(people), len(items), len(places)
    if not test:
        return history, sizes, people, items
    buyers = user[num:]
    anchors = np.searchsorted(items, queries['anchor_item_id'].to_numpy()).astype(np.int32)
    return history, sizes, buyers, anchors, item[num:], city[num:], items, people


def make_train(part, category, region, d, context):
    history, sizes, people, items = part
    n_users, n_items, n_places = sizes
    cut = -d * day
    buyers, anchors = local_queries(*history[:4], cut, n_users)
    if not len(buyers):
        return
    start, ids, pair, stats, place = make_pairs(*history, cut, n_users, n_items)
    active = stats[:, 3] > 0
    empty = np.zeros(len(buyers) + 1, np.int32)
    found, x = candidates(buyers, anchors, start, ids, pair, stats, place, active,
                          n_places, category, region, empty, empty[:0], people, items, context)
    y, total, visible = labels(*history[:4], cut, buyers, anchors, found, active)
    keep = total > 0
    if d != 1:
        keep &= y.sum(axis=1) > 0
    if keep.any():
        return x[keep], y[keep], total[keep], visible[keep], found[keep] >= 0


def categories():
    paths = work.glob('history_*.parquet')
    return sorted(int(p.stem.split('_')[1]) for p in paths)


def training_data(days=(1, 2, 3, 5, 7), cats=None):
    folder = work / 'wide'
    folder.mkdir(exist_ok=True)
    begin = time.time()
    ordered = sorted(enumerate(categories()), key=lambda c: (work / f"history_{c[1]}.parquet").stat().st_size)
    for category, cat in ordered:
        if cats and cat not in cats:
            continue
        path = folder / f'{cat}.npz'
        if path.exists():
            continue
        all_events = pl.read_parquet(work / f'history_{cat}.parquet')
        parts = by_region(all_events)
        groups = {r: split_history(parts.pop(r)) for r in sorted(parts)}
        rows = []
        for d in days:
            context = make_graph(all_events, cat, d)
            for code, part in groups.items():
                sample = make_train(part, category, code, d, context)
                if sample is not None:
                    rows.append((np.full(len(sample[0]), d, np.int8), *sample))
            del context
        del all_events, groups
        if not rows:
            continue
        values = [np.concatenate(a) for a in zip(*rows)]
        np.savez(path, days=values[0], x=values[1], y=values[2], total=values[3],
                 visible=values[4], mask=values[5])
        print(cat, 'запросов', len(values[0]), 'секунд', round(time.time() - begin), flush=True)
        del rows, values


if __name__ == '__main__':
    training_data()
