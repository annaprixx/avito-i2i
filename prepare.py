"""Собираем события одной микрокатегории в один файл."""
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

data = Path('data')
work = Path('work')
day = 86400
keys = ['microcat_id', 'region_id']


def prepare():
    work.mkdir(exist_ok=True)
    source = pq.ParquetFile(data / 'history.parquet')
    files = {}
    events = {'view': 0, 'favorite': 1, 'first_text_message': 2}

    # История большая, читаем её по частям.
    try:
        for batch in source.iter_batches(batch_size=1_000_000):
            df = pl.from_arrow(batch).select(
                'user_id', 'item_id', 'region_id', 'location_id', 'microcat_id',
                (pl.col('event_time_offset_us') // 1_000_000).cast(pl.Int32).alias('time'),
                pl.col('event_type').replace_strict(events, return_dtype=pl.Int8).alias('event')
            )
            for (cat,), part in df.partition_by('microcat_id', as_dict=True).items():
                table = part.drop('microcat_id').to_arrow()
                if cat not in files:
                    path = work / f'history_{cat}.parquet'
                    files[cat] = pq.ParquetWriter(path, table.schema, compression='zstd')
                files[cat].write_table(table)
    finally:
        for file in files.values():
            file.close()

    catalog = pl.read_parquet(data / 'catalog.parquet')
    for (cat,), part in catalog.partition_by('microcat_id', as_dict=True).items():
        part.drop('microcat_id').write_parquet(work / f'catalog_{cat}.parquet')

    queries = pl.read_parquet(data / 'requests_extra.parquet')
    items = catalog.rename({'item_id': 'anchor_item_id'})
    queries = queries.join(items, on='anchor_item_id', how='left', validate='m:1')
    assert queries['region_id'].null_count() == 0
    assert queries.n_unique(['user_id'] + keys) == queries.height
    queries.write_parquet(work / 'queries.parquet')
    print(f'Готово. Запросов {len(queries)}, микрокатегорий {len(files)}.')


if __name__ == '__main__':
    prepare()
