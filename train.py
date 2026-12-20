"""Сравнение моделей на последних сутках."""
from time import perf_counter

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier

from prepare import work
from features import names
from samples import categories


def load_data():
    valid = []
    train_x, train_y, sizes, weights = [], [], [], []
    rng = np.random.default_rng(42)
    for cat in categories():
        path = work / 'wide' / f'{cat}.npz'
        with np.load(path) as data:
            x, y = data['x'], data['y']
            test = data['days'] == 1
            mask, total = data['mask'], data['total']
            valid.append((x[test], y[test], mask[test], total[test], data['visible'][test]))

            # Для обучения оставляем все контакты и часть остальных примеров.
            keep = (rng.random(y.shape) < 0.55) | (y > 0)
            use = mask & ~test[:, None] & keep
            train_x.append(x[use])
            train_y.append(y[use])
            sizes.append(use.sum(axis=1)[~test])
            weights.append(1 / ideal(total[~test]))
    check = tuple(np.concatenate(a) for a in zip(*valid))
    size = np.concatenate(sizes)
    group = size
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


# Для всех моделей считаем качество на одних и тех же списках.
def validate(score, check):
    x, y, mask, total, visible = check
    scores = np.full(y.shape, -np.inf)
    scores[mask] = score
    rank = ndcg(scores, y, total)
    valid = visible > 0
    known = ndcg(scores[valid], y[valid], visible[valid])
    print('NDCG@10', round(rank.mean(), 6), 'по известным', round(known.mean(), 6), flush=True)
    return rank


def fit_tree(x, y, sizes, weights, objective):
    group = sizes if objective == 'lambdarank' else None
    data = lgb.Dataset(x, y, weight=weights, group=group, feature_name=names)
    params = dict(objective=objective, learning_rate=0.055, num_leaves=28,
                  max_bin=85, min_data_in_leaf=125, lambda_l2=3, seed=42,
                  num_threads=5, feature_fraction=0.75, force_col_wise=True,
                  verbosity=-1, lambdarank_truncation_level=12)
    return lgb.train(params, data, num_boost_round=210)


def train():
    start = perf_counter()
    x, y, group, weight, check = load_data()
    print('Обучение:', x.shape, 'положительных пар:', y.sum(), flush=True)
    valid, target, mask, total, visible = check
    print('Запросов', len(total), 'известных', int((visible > 0).sum()))
    print('Recall@100', round((target.sum(axis=1)/total).mean(), 6))
    print('Популярность')
    validate(valid[:, :, names.index('pop')][mask], check)
    test = valid[mask]
    print('LightGBM, отдельные объявления')
    tree = fit_tree(x, y, group, weight, 'binary')
    tree.save_model(str(work / 'binary.txt'))
    first = tree.predict(test, raw_score=True, num_threads=5)
    validate(first, check)
    print('LightGBM, порядок внутри запроса')
    ranker = fit_tree(x, y, group, weight, 'lambdarank')
    ranker.save_model(str(work / 'rank.txt'))
    second = ranker.predict(test, raw_score=True, num_threads=5)
    validate(second, check)
    print('CatBoost')
    model = CatBoostClassifier(loss_function='Logloss', iterations=370, depth=7,
        learning_rate=0.08, random_seed=42, l2_leaf_reg=2, thread_count=6,
        border_count=96, allow_writing_files=False, verbose=90)
    model.fit(x, y, sample_weight=weight)
    model.set_feature_names(names)
    model.save_model(str(work / 'wide.cbm'))
    third = model.predict(test, prediction_type='RawFormulaVal', thread_count=5)
    validate(third, check)
    print('Среднее двух классификаторов')
    validate((first+third)/2, check)
    print('Ансамбль с двойным весом LambdaRank')
    validate((first+2*second+third)/4, check)
    np.savez(work/'results.npz', first=first, second=second, third=third)
    print('Время обучения и проверки, с:', round(perf_counter()-start))


if __name__ == '__main__':
    train()
