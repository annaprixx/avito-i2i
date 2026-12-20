"""Сравнение моделей на последних сутках."""
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker

from prepare import work
from features import names
from samples import categories


def load_data():
    valid = []
    train_x, train_y, sizes, weights = [], [], [], []
    rng = np.random.default_rng(42)
    for cat in categories():
        path = work / 'graph' / f'{cat}.npz'
        with np.load(path) as data:
            x, y = data['x'], data['y']
            test = data['days'] == 1
            mask, total = data['mask'], data['total']
            valid.append((x[test], y[test], mask[test], total[test], data['visible'][test]))

            # Для обучения оставляем все контакты и часть остальных примеров.
            keep = (rng.random(y.shape) < 0.38) | (y > 0)
            use = mask & ~test[:, None] & keep
            train_x.append(x[use])
            train_y.append(y[use])
            sizes.append(use.sum(axis=1)[~test])
            weights.append(1 / ideal(total[~test]))
    check = tuple(np.concatenate(a) for a in zip(*valid))
    size = np.concatenate(sizes)
    group = np.repeat(np.arange(len(size)), size)
    weight = np.repeat(np.concatenate(weights), size)
    return np.concatenate(train_x), np.concatenate(train_y), group, weight, check


def ideal(total):
    weights = 1 / np.log2(np.arange(2, 12))
    return np.cumsum(weights)[np.minimum(total, 10) - 1]


def ndcg(score, y, total):
    order = np.argsort(-score, axis=1, kind='stable')[:, :10]
    hits = np.take_along_axis(y, order, axis=1)
    weights = 1 / np.log2(np.arange(2, 12))
    return hits @ weights / ideal(total)


def score_model(model, x, mask):
    scores = np.full(mask.shape, -np.inf)
    if isinstance(model, CatBoostRanker):
        scores[mask] = model.predict(x[mask], thread_count=6)
    else:
        scores[mask] = model.predict(x[mask], prediction_type='RawFormulaVal', thread_count=6)
    return scores


def validate(scores, check):
    x, y, mask, total, visible = check
    pop = np.where(mask, x[:, :, names.index('pop')], -np.inf)
    base = ndcg(pop, y, total)
    rank = ndcg(scores, y, total)
    valid = visible > 0
    print('Запросов с целевыми действиями:', len(total))
    print('Из них с известными объявлениями:', valid.sum())
    print('Recall@100:', round((y.sum(axis=1) / total).mean(), 6))
    print('NDCG@10 по популярности на тех же кандидатах:', round(base.mean(), 6))
    print('NDCG@10 модели:', round(rank.mean(), 6))
    print('NDCG@10 по известным объявлениям:',
          round(ndcg(scores[valid], y[valid], visible[valid]).mean(), 6))
    return rank


def train():
    start = perf_counter()
    x, y, group, weight, check = load_data()
    print('Обучение:', x.shape, 'положительных пар:', y.sum(), flush=True)
    params = dict(depth=7, l2_leaf_reg=2, thread_count=6, border_count=96,
                  allow_writing_files=False, verbose=80)
    model = CatBoostClassifier(loss_function='Logloss', iterations=320,
                               learning_rate=0.085, random_seed=42, **params)
    model.fit(x, y, sample_weight=weight)
    model.set_feature_names(names)
    model.save_model(str(work / 'point.cbm'))
    point = score_model(model, check[0], check[2])
    print('Оценка отдельных объявлений')
    validate(point, check)

    # В одной группе сравниваем объявления для одного запроса.
    ranker = CatBoostRanker(loss_function='QuerySoftMax', iterations=270,
                            learning_rate=0.11, random_seed=25, **params)
    ranker.fit(x, y, group_id=group, group_weight=weight)
    ranker.set_feature_names(names)
    ranker.save_model(str(work / 'list.cbm'))
    scores = score_model(ranker, check[0], check[2])
    print('Сравнение внутри запроса')
    validate(scores, check)
    print('Среднее двух оценок')
    validate((point + scores) / 2, check)
    print('Время обучения и проверки, с:', round(perf_counter() - start))


if __name__ == '__main__':
    train()
