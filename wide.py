"""Поиск похожих покупателей по всей микрокатегории."""
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from prepare import work, day

# Сначала считаем сходство покупателей. Регион проверяем у самих кандидатов.
global_names = [
    'wide', 'wide_fresh', 'wide_max', 'wide_people', 'wide_likes',
    'wide_chats', 'wide_count', 'wide_close', 'outside', 'outside_people',
    'outside_max', 'outside_likes', 'wide_score', 'wide_rank', 'wide_ratio',
    'outside_rank', 'outside_ratio', 'wide_share'
]

vector_names = [
    'als', 'anchor_cos', 'my_cos', 'saved_cos', 'recent_cos', 'city_cos',
    'best_cos', 'last_cos', 'log_norm', 'my_items', 'other_items',
    'rank_als', 'rank_anchor', 'rank_history', 'rank_saved', 'rank_best'
]


def lookup(keys, raw):
    pos = np.searchsorted(keys, raw)
    present = (pos < len(keys)) & (keys[np.minimum(pos, len(keys)-1)] == raw)
    return np.where(present, pos, len(keys)).astype(np.int32)


def make_graph(h, cat, d):
    cut = -d * day
    times = h['time'].to_numpy()
    use = times < cut
    users, buyer = np.unique(h['user_id'].to_numpy()[use], return_inverse=True)
    items, item = np.unique(h['item_id'].to_numpy()[use], return_inverse=True)
    age = cut - times[use]
    event = h['event'].to_numpy()[use]
    strength = np.array([1., 3., 6.], np.float32)[event]
    strength /= 1 + age / (6 * day)
    shape = (len(users)+1, len(items)+1)
    mat = csr_matrix((strength, (buyer, item)), shape=shape)
    del item, buyer, age, strength
    mat.data = np.sqrt(np.minimum(mat.data, 12.0))
    rev = mat.T.tocsr()
    rarity = (4 + np.diff(rev.indptr).astype(np.float32)) ** -0.5
    scale = (6 + np.diff(mat.indptr).astype(np.float32)) ** -0.55
    graph = (mat.indptr, mat.indices, mat.data, rev.indptr, rev.indices, rev.data, rarity, scale)
    with np.load(work / 'vectors' / f'{cat}_{d}.npz') as data:
        products = np.zeros((shape[1], data['products'].shape[1]), np.float32)
        profiles = np.zeros((shape[0], products.shape[1]), np.float32)
        products[lookup(items, data['items'])] = data['products']
        profiles[lookup(users, data['users'])] = data['buyers']
    lengths = np.sqrt(np.einsum('ij,ij->i', products, products))
    products /= np.maximum(lengths[:, None], 1e-7)
    return users, items, graph, (products, profiles, lengths)


@njit(cache=True, nogil=True)
def expand(graph, query_users, query_items, active):
    start, ids, value, offset, who, back, rarity, scale = graph
    # local переводит id из общей матрицы в номер объявления внутри региона.
    local = np.full(len(rarity), -1, np.int32)
    for i, index in enumerate(query_items):
        if index < len(local)-1:
            local[index] = i
    n_users, n_items = len(scale), len(active)
    own = np.zeros(n_items, np.float32)
    weight = np.zeros(n_users, np.float32)
    outside = np.zeros(n_users, np.float32)
    hits = np.zeros(n_users, np.int32)
    people = np.empty(n_users, np.int32)
    pool = np.empty(n_items, np.int32)
    scores = np.zeros((n_items, 13), np.float32)
    width = min(n_items, 180)
    candidates = np.full((len(query_users), width), -1, np.int32)
    features = np.zeros((len(query_users), width, 18), np.float32)
    for row, u in enumerate(query_users):
        left, right = start[u], start[u+1]
        if right == left:
            continue
        selected = np.arange(left, right)
        if right - left > 85:
            selected = left + np.argpartition(-value[left:right], 84)[:85]
        n = 0
        for j in selected:
            item = ids[j]
            i = local[item]
            factor = value[j] * rarity[item]
            if i >= 0:
                own[i] = factor
            for k in range(offset[item], offset[item+1]):
                v = who[k]
                if v == u:
                    continue
                if hits[v] == 0:
                    people[n] = v
                    n += 1
                hits[v] += 1
                weight[v] += factor * back[k]
                if i < 0:
                    outside[v] += factor * back[k]
        seen = people[:n]
        for v in seen:
            weight[v] *= scale[v]
            outside[v] *= scale[v]
        best = seen
        if n > 240:
            best = seen[np.argpartition(-(weight[seen]+outside[seen]), 239)[:240]]
        size = 0
        for v in best:
            for j in range(start[v], start[v+1]):
                item = ids[j]
                i = local[item]
                if i < 0 or not active[i]:
                    continue
                # Одно совпадение по самому кандидату ничего не говорит о сходстве.
                if hits[v] <= (own[i] > 0):
                    continue
                val = value[j]
                same = max(0., weight[v] - own[i]*val*scale[v])
                other = outside[v]
                s = scores[i]
                if s[3] == 0:
                    pool[size] = i
                    size += 1
                s[0] += same * val
                s[1] += same * val * val
                s[2] = max(s[2], same * val)
                s[3] += 1
                s[4] += val >= 1.6
                s[5] += val >= 2.3
                s[6] += hits[v] - (own[i] > 0)
                s[7] += same * same * val
                s[8] += other * val
                s[9] += other > 0
                s[10] = max(s[10], other * val)
                s[11] += other * val * val
        for v in seen:
            weight[v], outside[v], hits[v] = 0, 0, 0
        for j in selected:
            i = local[ids[j]]
            if i >= 0:
                own[i] = 0
        for k in range(size):
            i = pool[k]
            s = scores[i]
            s[12] = (s[0] + s[8] + 0.35*s[1]) * rarity[query_items[i]]
        top = pool[:size]
        if size > width:
            top = top[np.argpartition(-scores[top, 12], width-1)[:width]]
        if size:
            ranked = top[np.argsort(-scores[top, 12])]
            other_rank = np.argsort(-scores[ranked, 8])
            for k, i in enumerate(ranked):
                candidates[row, k] = i
                f = features[row, k]
                f[:13] = scores[i]
                f[13] = k + 1
                f[14] = scores[i, 12] / max(1e-7, scores[ranked[0], 12])
                f[17] = scores[i, 8] / max(1e-7, scores[i, 0])
                t = other_rank[k]
                if scores[ranked[t], 8] > 0:
                    features[row,t,15] = k + 1
                    features[row,t,16] = scores[ranked[t],8] / scores[ranked[other_rank[0]],8]
        for k in range(size):
            scores[pool[k], :] = 0
    return candidates, features


@njit(cache=True, nogil=True, fastmath=True)
def similarities(vectors, graph, users, items, buyers, anchors, ids, pair, start, found, place):
    products, profiles, lengths = vectors
    wide_start = graph[0]
    width = products.shape[1]
    result = np.zeros((len(buyers), found.shape[1], 16), np.float32)
    for row, u in enumerate(buyers):
        a = anchors[row]
        user = users[row]
        first, end = start[u], start[u+1]
        for k, i in enumerate(found[row]):
            if i < 0:
                break
            item = items[i]
            vector = products[item]
            x = result[row, k]
            x[9] = wide_start[user+1] - wide_start[user]
            x[10] = x[9] - (end - first)
            if lengths[item] == 0:
                continue
            x[0] = np.dot(profiles[user], vector) * lengths[item]
            x[1] = np.dot(products[items[a]], vector)
            x[8] = lengths[item]
            recent, liked, city = 0., 0., 0.
            count = 0
            for j in range(first, min(first+25, end)):
                other = ids[j]
                if i == other or lengths[items[other]] == 0:
                    continue
                sim = np.dot(products[items[other]], vector)
                w = 1 / (1 + pair[j, 0]/day)
                x[2] += sim
                x[4] += sim * w
                recent += w
                if pair[j, 2] or pair[j, 3]:
                    x[3] += sim
                    liked += 1
                if place[i] == place[other]:
                    x[5] += sim
                    city += 1
                if count == 0:
                    x[7] = sim
                x[6] = max(x[6], sim)
                count += 1
                if count == 12:
                    break
            x[2] /= max(1, count)
            x[3] /= max(1., liked)
            x[4] /= max(0.01, recent)
            x[5] /= max(1., city)
        n = (found[row] >= 0).sum()
        for col in range(5):
            key = (0, 1, 4, 3, 6)[col]
            order = np.argsort(-result[row, :n, key])
            pos = 0
            for j in range(n):
                if j == 0 or result[row, order[j], key] != result[row, order[j-1], key]:
                    pos = j + 1
                result[row, order[j], col+11] = pos
    return result
