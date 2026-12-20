"""Обучение и проверка качества на последнем дне."""
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from prepare import work
from features import names
from samples import categories


def load_data():
    train_x, train_y, valid = [], [], []
    for cat in categories():
        path = work / 'recent' / f'{cat}.npz'
        with np.load(path) as data:
            x, y = data['x'], data['y']
            test = data['days'] == 1
            mask = data['mask']
            use = mask & ~test[:, None]
            train_x.append(x[use])
            train_y.append(y[use])
            valid.append((x[test], y[test], mask[test], data['total'][test], data['visible'][test]))
    check = tuple(np.concatenate(a) for a in zip(*valid))
    return np.concatenate(train_x), np.concatenate(train_y), check


def ndcg(score, y, total):
    order = np.argsort(-score, axis=1, kind='stable')[:, :10]
    hits = np.take_along_axis(y, order, axis=1)
    weights = 1 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(weights)[np.minimum(total, 10) - 1]
    return hits @ weights / ideal


def validate(model, check):
    x, y, mask, total, visible = check
    pop = np.where(mask, x[:, :, names.index('pop')], -np.inf)
    score = np.full(y.shape, -np.inf)
    score[mask] = model.predict(x[mask], prediction_type='RawFormulaVal', thread_count=6)
    base = ndcg(pop, y, total)
    rank = ndcg(score, y, total)
    recall = y.sum(axis=1) / total
    valid = visible > 0
    print('Запросов с целевыми действиями:', len(total))
    print('Из них с известными объявлениями:', valid.sum())
    print('Recall@100:', round(recall.mean(), 6))
    print('NDCG@10 по популярности на тех же кандидатах:', round(base.mean(), 6))
    print('NDCG@10 модели:', round(rank.mean(), 6))
    print('NDCG@10 по известным объявлениям:',
          round(ndcg(score[valid], y[valid], visible[valid]).mean(), 6))
    print('Средний прирост:', round((rank - base).mean(), 6))
    return rank.mean()


def train():
    start = perf_counter()
    x, y, check = load_data()
    print('Обучение:', x.shape, 'положительных пар:', y.sum(), flush=True)
    model = CatBoostClassifier(
        loss_function='Logloss', iterations=240, depth=7, learning_rate=0.09,
        l2_leaf_reg=2, random_seed=42, thread_count=6,
        allow_writing_files=False, verbose=80
    )
    model.fit(x, y)
    model.set_feature_names(names)
    model.save_model(str(work / 'recent.cbm'))
    validate(model, check)
    top = sorted(zip(model.feature_importances_, names), reverse=True)[:12]
    print('Важные признаки:', [(key, round(float(val), 2)) for val, key in top])
    print('Время обучения и проверки, с:', round(perf_counter() - start))


if __name__ == '__main__':
    train()
