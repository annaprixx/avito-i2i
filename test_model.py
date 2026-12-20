"""Короткие проверки без исходных данных."""
import unittest

import numpy as np
import polars as pl

from features import day, labels, local_queries, make_pairs, names
from predict import recommend
from train import ndcg


class TestModel(unittest.TestCase):
    def test_time(self):
        # Событие ровно в момент среза идёт в ответ, а не в признаки.
        user = np.zeros(5, np.int32)
        item = np.array([3, 2, 1, 0, 0], np.int32)
        time = np.array([day, 0, -1, -3, -30000], np.int32)
        event = np.array([2, 2, 0, 0, 1], np.int8)
        buyers, anchors = local_queries(user, item, time, event, 0, 1)
        self.assertEqual(anchors.tolist(), [1])
        _, ids, _, stats, _ = make_pairs(user, item, time, event, item, 0, 1, 4)
        self.assertEqual(ids.tolist(), [1, 0])
        found = np.array([[0, 2]], np.int32)
        y, total, known = labels(user, item, time, event, 0, buyers, anchors,
                                 found, stats[:, 3] > 0)
        self.assertEqual(total.tolist(), [1])
        self.assertEqual(known.tolist(), [0])
        self.assertEqual(y.tolist(), [[0, 1]])

    def test_filters(self):
        # -5 смотрели дважды, 4 нет в каталоге, по 2 и 3 уже писали.
        h = pl.DataFrame({
            'user_id': [9] * 5, 'item_id': [1, 2, -5, -5, 4],
            'location_id': [10] * 5, 'time': [-1, -2, -4, -5, -8],
            'event': [0, 2, 0, 0, 0]
        }).cast(pl.Int32).with_columns(pl.col('event').cast(pl.Int8))
        catalog = pl.DataFrame({'item_id': [1, 2, 3, -5], 'location_id': [10]*4}).cast(pl.Int32)
        q = pl.DataFrame({'user_id': [9], 'anchor_item_id': [1], 'sent': [[3]]},
                         schema={'user_id': pl.Int32, 'anchor_item_id': pl.Int32,
                                 'sent': pl.List(pl.Int32)})
        found, _, items = recommend(h, catalog, q, 0, 0)
        self.assertEqual(items[found[found >= 0]].tolist(), [-5])
        found, _, _ = recommend(h, catalog.head(3), q, 0, 0)
        self.assertTrue((found == -1).all())

    def test_graph(self):
        # У второго покупателя единственное совпадение с первым по товару 12.
        # При оценке самого товара 12 это совпадение учитывать нельзя.
        h = pl.DataFrame({
            'user_id': [1, 1, 2, 2], 'item_id': [11, 12, 12, 13],
            'location_id': [1] * 4, 'time': [-1, -2, -4, -2],
            'event': [0, 0, 0, 2]
        }).cast(pl.Int32).with_columns(pl.col('event').cast(pl.Int8))
        catalog = pl.DataFrame({'item_id': [11, 12, 13], 'location_id': [1]*3}).cast(pl.Int32)
        q = pl.DataFrame({'user_id': [1], 'anchor_item_id': [11], 'sent': [[]]},
                         schema={'user_id': pl.Int32, 'anchor_item_id': pl.Int32,
                                 'sent': pl.List(pl.Int32)})
        found, x, items = recommend(h, catalog, q, 0, 0)
        values = {items[i]: row for i, row in zip(found[0], x[0]) if i >= 0}
        self.assertEqual(values[12][names.index('graph')], 0)
        self.assertGreater(values[13][names.index('graph_chats')], 0)
        self.assertEqual(values[13][names.index('i2i_rank')], 1)

    def test_outside_region(self):
        # Оба покупателя смотрели товар 0 в другом регионе.
        # Покупатель 1 также смотрел товар 1 в нашем регионе.
        from wide import expand
        from scipy.sparse import csr_matrix
        mat = csr_matrix(np.array([[1, 0, 0], [1, 1, 0]], dtype=np.float32))
        rev = mat.T.tocsr()
        graph = (mat.indptr, mat.indices, mat.data, rev.indptr, rev.indices, rev.data,
                 np.ones(3, np.float32), np.ones(2, np.float32))
        user = np.array([0], np.int32)
        local_items = np.array([1], np.int32)
        extra, info = expand(graph, user, local_items, np.array([True]))
        self.assertEqual(extra[0, 0], 0)
        self.assertGreater(info[0, 0, 8], 0)
        extra, _ = expand(graph, user, local_items, np.array([False]))
        self.assertEqual(extra[0, 0], -1)

    def test_missing_vectors(self):
        from wide import lookup
        keys = np.array([-100, 8, 15], np.int32)
        raw = np.array([-110, -100, 10, 15, 20], np.int32)
        # Для неизвестного объявления выделена отдельная нулевая строка.
        self.assertEqual(lookup(keys, raw).tolist(), [3, 0, 3, 2, 3])

    def test_metric(self):
        score = np.arange(10, 0, -1).reshape(1, 10)
        hit = np.zeros((1, 10))
        hit[0, 1] = 1
        self.assertAlmostEqual(ndcg(score, hit, np.array([1]))[0], 1 / np.log2(3))
        self.assertAlmostEqual(ndcg(score, hit, np.array([2]))[0], 1 / (1 + np.log2(3)))
        self.assertEqual(ndcg(score, hit * 0, np.array([2]))[0], 0)

    def test_future(self):
        # Если поменять событие после среза, признаки не должны измениться.
        user = np.array([0, 0, 0, 1, 1], np.int32)
        item = np.array([1, 2, 1, 2, 1], np.int32)
        time = np.array([40, -1, -3, -6, -8], np.int32)
        event = np.array([2, 0, 0, 0, 1], np.int8)
        city = np.zeros(5, np.int32)
        before = make_pairs(user, item, time, event, city, 0, 2, 3)
        item[0], event[0] = 2, 0
        after = make_pairs(user, item, time, event, city, 0, 2, 3)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
