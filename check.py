"""Проверка двух готовых CSV по исходным файлам."""
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

from prepare import data, keys
from predict import contacts


def read_answer(suffix, folder):
    path = folder / f'answer{suffix}.csv'
    if not suffix:
        assert path.stat().st_size <= 5_000_000, 'Файл для Stepik больше 5 МБ'
    rows = pl.read_csv(path, infer_schema=False).fill_null('')
    req = pl.read_parquet(data / f'requests{suffix}.parquet')
    assert rows.columns == ['request_id', 'item_ids']
    assert rows['request_id'].equals(req['request_id'])
    assert rows['request_id'].n_unique() == len(rows)
    assert rows['item_ids'].str.contains(r'^(-?\d+( -?\d+){0,9})?$').all()
    print(path, len(rows), 'запросов, байт', path.stat().st_size)
    return rows, req


def check(folder):
    public, _ = read_answer('', folder)
    extra, req = read_answer('_extra', folder)
    assert public.join(extra, on=['request_id', 'item_ids'], how='anti').is_empty()
    catalog = pl.read_parquet(data / 'catalog.parquet', columns=['item_id'] + keys)
    anchors = req.join(catalog, left_on='anchor_item_id', right_on='item_id', how='left', maintain_order='left')
    assert len(anchors) == len(req) and not anchors['region_id'].null_count()
    result = anchors.with_columns(extra['item_ids'].str.split(' ').alias('items'))
    result = result.filter(col('items').list.first() != '')
    assert (result['items'].list.n_unique() == result['items'].list.len()).all()
    rows = (result.select('user_id', 'anchor_item_id', *keys, 'items')
            .explode('items').rename({'items': 'item_id'})
            .with_columns(col('item_id').cast(pl.Int32)))
    assert (rows['item_id'] != rows['anchor_item_id']).all()
    items = rows.select('item_id', *keys).unique()
    assert items.join(catalog, on=['item_id'] + keys, how='anti').is_empty()
    sent = contacts()
    assert rows.join(sent, on=['user_id', 'item_id'], how='semi').is_empty()

    # Короткий список допустим, только если больше предложить нечего.
    short = anchors.with_columns(extra['item_ids']).with_columns(
        pl.when(col('item_ids') == '').then(0)
        .otherwise(col('item_ids').str.count_matches(' ') + 1).alias('n')
    ).filter(col('n') < 10)
    if len(short):
        counts = (short.join(catalog, on=keys)
                  .filter(col('item_id') != col('anchor_item_id'))
                  .join(sent, on=['user_id', 'item_id'], how='anti')
                  .group_by('request_id').len())
        sizes = short.join(counts, on='request_id', how='left')
        assert (sizes['len'].fill_null(0) == sizes['n']).all()
    print('Проверено рекомендаций:', rows.height)
    print('Размеры списков:', result['items'].list.len().value_counts().rows())
    print('Пустых списков:', len(req) - len(result))
    print('Оба файла прошли проверку.')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("output"))
    check(parser.parse_args().folder)
