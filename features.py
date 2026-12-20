"""Поиск соседей и признаков для одной микрокатегории в одном регионе."""
import numpy as np
from numba import njit

from wide import global_names, vector_names, lookup, expand, similarities

day = 86400
week = 7 * day
popular_limit = 100

# Порядок полей нужен и для обучения, и для проверки.
names = [
    'age', 'last', 'views', 'people', 'likes', 'chats',
    'views_6h', 'views_1d', 'views_3d', 'views_7d',
    'likes_1d', 'chats_1d', 'likes_7d', 'chats_7d',
    'pop', 'chat_rate', 'like_rate', 'growth',
    'seen', 'liked', 'my_views', 'last_view', 'last_like', 'first_seen',
    'same_city', 'city_share', 'city_rank', 'region_rank',
    'overlap', 'from_anchor', 'near', 'next_view', 'next_chat',
    'similarity', 'max_similarity', 'liked_by_neighbors', 'chat_by_neighbors',
    'recent', 'last_pair', 'closest_time', 'best_match', 'audience',
    'history_size', 'my_likes', 'my_chats', 'anchor_age', 'anchor_views',
    'anchor_likes', 'anchor_people', 'size', 'category', 'region',
    'chat_share', 'view_share', 'chat_lift', 'repeat', 'like_share',
    'views_1h', 'likes_6h', 'chats_6h', 'last_like_item', 'last_chat_item',
    'recent_rate', 'prior_people', 'relative_views', 'saves_per_day',
    'near_chats', 'near_likes', 'from_chats', 'from_likes', 'closest_chat',
    'my_position', 'my_gap', 'my_recent_views', 'my_view_span', 'city_chats',
    'city_likes', 'since_chat', 'anchor_gap', 'near_share', 'last_other',
    'recent_pairs', 'fresh_chats',
    'graph', 'graph_fresh', 'graph_squared', 'graph_short', 'graph_chats', 'graph_likes',
    'common_count', 'most_common', 'strongest', 'several', 'shared_today', 'chat_today',
    'affinity', 'coverage', 'graph_rate', 'my_type', 'my_town', 'before_mine',
    'casual_visits', 'buyers', 'rare_chat', 'only_chat', 'long_view', 'people_day',
    'people_6h', 'returns', 'buyers_day', 'chat_per_buyer', 'buyer_share', 'return_share',
    'new_people', 'recent_buyers', 'my_view_rate', 'i2i_rank', 'chat_rank', 'rate_rank'
]
names += global_names + vector_names
n_features = len(names)


@njit(cache=True)
def local_queries(user, item, time, event, cut, n_users):
    # Берём последний просмотр до среза. Ответы лежат в следующих сутках.
    anchor = np.full(n_users, -1, np.int32)
    has_chat = np.zeros(n_users, np.bool_)
    for j in range(len(user) - 1, -1, -1):
        if cut - 21600 <= time[j] < cut and event[j] == 0:
            anchor[user[j]] = item[j]
        if cut <= time[j] < cut + day and event[j] == 2:
            has_chat[user[j]] = True
    buyers = np.where((anchor >= 0) & has_chat)[0].astype(np.int32)
    return buyers, anchor[buyers]


@njit(cache=True, nogil=True)
def make_pairs(user, item, time, event, city, cut, n_users, n_items):
    # Одна запись на пару покупатель — объявление. Сначала свежие пары.
    start = np.zeros(n_users + 1, np.int32)
    owner = np.full(n_items, -1, np.int32)
    pos = np.empty(n_items, np.int32)
    ids = np.empty(len(user), np.int32)
    # В паре храним давность событий, счётчики и время до следующего действия.
    pair = np.empty((len(user), 9), np.int32)
    place = np.zeros(n_items, np.int32)
    # Первые 14 колонок совпадают с началом names.
    stats = np.zeros((n_items, 22), np.float32)
    count = 0

    # Строки уже отсортированы по покупателю и времени.
    for j in range(len(user)):
        age = cut - time[j]
        if age <= 0:
            continue
        u, i, e = user[j], item[j], event[j]
        s = stats[i]
        if s[2] + s[4] + s[5] == 0 or age < s[1]:
            s[1] = age
            place[i] = city[j]
        # Два самых свежих события от разных покупателей.
        if s[19] == 0 or age < s[19]:
            if s[20] != u + 1:
                s[21] = s[19]
            s[19], s[20] = age, u + 1
        elif s[20] != u + 1 and (s[21] == 0 or age < s[21]):
            s[21] = age
        s[0] = max(s[0], age)
        if owner[i] != u:
            owner[i] = u
            pos[i] = count
            ids[count] = i
            pair[count, :] = 0
            pair[count, 0] = age
            start[u + 1] += 1
            s[3] += 1
            count += 1
        p = pair[pos[i]]
        if e == 0 and p[1] == 0 and j > 0 and user[j-1] == u and time[j-1] < cut:
            p[7] = time[j-1] - time[j]
        if p[e + 1] == 0:
            p[e + 1] = age
        p[6] = age
        if e == 0:
            p[4] += 1
            p[8] += age <= day
            s[14] += age <= 3600
            s[2] += 1
            s[6] += age <= 21600
            s[7] += age <= day
            s[8] += age <= 3 * day
            s[9] += age <= week
        else:
            s[14 + e] += age <= 21600
            if s[16 + e] == 0 or s[16 + e] > age:
                s[16 + e] = age
            p[5] += e == 1
            s[3 + e] += 1
            s[9 + e] += age <= day
            s[11 + e] += age <= week

    for u in range(n_users):
        start[u + 1] += start[u]
    return start, ids[:count], pair[:count], stats, place


@njit(cache=True)
def index_items(start, ids, pair, n_items):
    # Для каждого объявления храним тех, кто им интересовался.
    offset = np.zeros(n_items + 1, np.int32)
    for i in ids:
        offset[i + 1] += 1
    for i in range(n_items):
        offset[i + 1] += offset[i]
    rows = np.empty((len(ids), 2), np.int32)
    pos = offset[:-1].copy()
    for u in range(len(start) - 1):
        for j in range(start[u], start[u + 1]):
            i = ids[j]
            rows[pos[i], 0] = u
            rows[pos[i], 1] = j
            pos[i] += 1
    return offset, rows


@njit(cache=True)
def popular(stats, active, place, n_places):
    score = np.zeros(len(stats), np.float32)
    for i, s in enumerate(stats):
        # Свежие контакты важнее старых просмотров.
        score[i] = (s[6] + 0.4 * s[7] + 0.08 * s[8] + 2 * s[10] +
                    8 * s[11] + 0.7 * s[13] + 0.015 * s[9])
    order = np.argsort(-score)
    top = np.full((n_places + 1, popular_limit), -1, np.int32)
    size = np.zeros(n_places + 1, np.int32)
    rank = np.zeros((len(stats), 2), np.int32)
    for i in order:
        if active[i]:
            for col in range(2):
                k = place[i] if col == 0 else n_places
                if size[k] < popular_limit:
                    top[k, size[k]] = i
                size[k] += 1
                rank[i, col] = size[k]
    return top, rank, score



@njit(cache=True)
def interest(p):
    return 1.0 + 1.8 * (p[2] > 0) + 2.8 * (p[3] > 0) + 0.25 * min(p[4], 4)


@njit(cache=True)
def neighbors(u, a, start, ids, pair, offset, rows, weight, source,
              touched, shared, seed, rarity, activity):
    # Кроме последних просмотров, берём и более старые сохранения и контакты.
    n = 0
    used = 0
    for j in range(start[u] - 1, min(start[u] + 240, start[u + 1])):
        if j < start[u]:
            i = a
            strength = 1.8
        else:
            i = ids[j]
            if i == a:
                continue
            if used >= 35 and pair[j, 2] == 0 and pair[j, 3] == 0:
                continue
            if used >= 65:
                break
            strength = interest(pair[j]) / (1 + pair[j, 0] / (5 * day))
        used += 1
        left, right = offset[i], offset[i + 1]
        seed[i] = strength * rarity[i]
        for k in range(left, right):
            v, p = rows[k, 0], rows[k, 1]
            if v == u:
                continue
            if shared[v] == 0:
                touched[n] = v
                n += 1
                source[v] = p
            shared[v] += 1
            weight[v] += seed[i] * interest(pair[p]) / (1 + pair[p, 0] / week)
    for k in range(n):
        v = touched[k]
        weight[v] *= activity[v]
    return n


@njit(cache=True)
def related(a, start, ids, pair, weight, source, users, scores, touched,
            personal, shared, seed, activity):
    n = 0
    for u in users:
        p = source[u]
        when = pair[p, 0]
        anchor = ids[p] == a
        w = weight[u]
        own = personal[ids[p]]
        from_chat = own >= 0 and pair[own, 3] > 0
        from_like = own >= 0 and pair[own, 2] > 0
        left = max(start[u], p - 54)
        right = min(start[u + 1], p + 42)
        for j in range(left, right):
            i = ids[j]
            if i == a:
                continue
            s = scores[i]
            if s[0] == 0:
                touched[n] = i
                n += 1
                s[10] = 100 * day
                s[11] = 100 * day
            age = pair[j, 0]
            gap = abs(when - age)
            close = 1 / (1 + gap / 1800) ** 0.6
            chat = pair[j, 3] > 0
            like = pair[j, 2] > 0
            s[0] += 1
            s[1] += anchor
            s[2] += close
            s[3] += (age < when) * close
            s[4] += chat and age < when
            s[5] += w * (0.25 + close) * (1 + like + 3 * chat)
            s[6] = max(s[6], w)
            s[7] += like
            s[8] += chat
            s[9] += age <= day
            s[10] = min(s[10], age)
            s[11] = min(s[11], gap)
            s[13] += w * close * chat
            s[14] += w * close * like
            s[15] += w * close * from_chat
            s[16] += w * close * from_like
            s[17] = max(s[17], w * chat)
            s[18] += age <= 21600
            s[19] += chat and age <= day
            s[12] = max(s[12], w * close * (1 + like + 3 * chat))

            # При оценке товара вычитаем его собственный вклад в сходство.
            count = shared[u] - (seed[i] > 0)
            if count <= 0:
                continue
            match = max(0.0, w - seed[i] * interest(pair[j]) * activity[u] / (1 + age / week))
            recent = 1 / (1 + age / (3 * day))
            gain = match * interest(pair[j])
            s[20] += gain
            s[21] += gain * recent
            s[22] += gain * match
            s[23] += gain * activity[u]
            s[24] += match * chat
            s[25] += match * like
            s[26] += count
            s[27] = max(s[27], count)
            s[28] = max(s[28], gain)
            s[29] += count >= 3
            s[30] += match * (age <= 21600)
            s[31] += gain * recent * chat
    return n


@njit(cache=True)
def audience(start, ids, pair, n_items):
    # Письмо от человека, который пишет редко, и от активного покупателя.
    info = np.zeros((n_items, 9), np.float32)
    for u in range(len(start) - 1):
        left, right = start[u], start[u+1]
        chats = 0
        for j in range(left, right):
            chats += pair[j, 3] > 0
        for j in range(left, right):
            z = info[ids[j]]
            p = pair[j]
            z[0] += 1 / (right - left)
            z[1] += chats > 0
            z[2] += (p[3] > 0) / (chats + 1)
            z[3] += (p[3] > 0) and chats == 1
            z[4] += p[7] >= 15 and p[7] < 600
            z[5] += p[0] <= day
            z[6] += p[0] <= 21600
            z[7] += p[4] > 1
            z[8] += p[0] <= day and chats > 0
    return info


@njit(cache=True, nogil=True)
def build(buyers, anchors, start, ids, pair, stats, place, active,
          n_places, category, region, block_start, block_ids, extra, wide, limit):
    position = np.full(len(stats), -1, np.int32)
    blocked = np.full(len(stats), -1, np.int32)
    offset, rows = index_items(start, ids, pair, len(stats))
    top, rank, pop = popular(stats, active, place, n_places)
    info = audience(start, ids, pair, len(stats))
    scores = np.zeros((len(stats), 32), np.float32)
    shared = np.zeros(len(start), np.int32)
    seed = np.zeros(len(stats), np.float32)
    rarity = (3.0 + stats[:, 3]) ** -0.46
    activity = (5.0 + start[1:] - start[:-1]) ** -0.55
    weights = np.zeros(len(start), np.float32)
    source = np.empty(len(start), np.int32)
    people = np.empty(len(start), np.int32)
    touched = np.empty(len(stats), np.int32)
    personal = np.full(len(stats), -1, np.int32)
    cities = np.zeros(n_places, np.int32)
    city_chats = np.zeros(n_places, np.int32)
    city_likes = np.zeros(n_places, np.int32)
    pool = np.empty(len(stats), np.int32)
    priority = np.zeros(len(stats), np.float32)
    result = np.full((len(buyers), limit), -1, np.int32)
    features = np.zeros((len(buyers), limit, n_features), np.float32)
    for row in range(len(buyers)):
        u, a = buyers[row], anchors[row]
        left, right = start[u], start[u + 1]
        for b in range(block_start[row], block_start[row + 1]):
            blocked[block_ids[b]] = row
        likes, chats = 0, 0
        since_chat = 0
        for j in range(left, right):
            i = ids[j]
            personal[i] = j
            cities[place[i]] += 1
            likes += pair[j, 2] > 0
            chats += pair[j, 3] > 0
            city_likes[place[i]] += pair[j, 2] > 0
            if pair[j, 3] > 0:
                city_chats[place[i]] += 1
                if since_chat == 0 or pair[j, 3] < since_chat:
                    since_chat = pair[j, 3]

        n = neighbors(u, a, start, ids, pair, offset, rows, weights, source, people,
                      shared, seed, rarity, activity)
        users = people[:n]
        if n > 300:
            best = np.argpartition(weights[users], n - 300)[-300:]
            users = users[best]
        count = related(a, start, ids, pair, weights, source, users, scores, touched,
                        personal, shared, seed, activity)
        for k in range(n):
            weights[people[k]] = 0
            shared[people[k]] = 0
        seed[a] = 0

        # Смешиваем свои просмотры, связи между товарами и популярное рядом.
        size = 0
        for k in range(count):
            i = touched[k]
            s = scores[i]
            value = s[5] * 0.25 + 0.02 * s[2] + 0.04 * s[8] + s[21] + 0.3 * s[20]
            priority[i] = value / (5 + stats[i, 3]) ** 0.34 + 0.025 * s[19] + 1e-6
            pool[size] = i
            size += 1
        for j in range(left, right):
            i = ids[j]
            if priority[i] == 0:
                pool[size] = i
                size += 1
            priority[i] += 0.85 * interest(pair[j]) / (1 + pair[j, 0] / (1.5 * day))
        for t in range(2):
            loc = place[a] if t == 0 else n_places
            for k in range(popular_limit):
                i = top[loc, k]
                if i < 0:
                    break
                if priority[i] == 0:
                    pool[size] = i
                    size += 1
                priority[i] += 0.22 / (k + 3) ** 0.85

        # Расширяем подборку за счёт общих интересов в других регионах.
        for k in range(extra.shape[1]):
            i = extra[row, k]
            if i < 0:
                break
            position[i] = k
            if k >= 65:
                continue
            if priority[i] == 0:
                pool[size] = i
                size += 1
            priority[i] += 0.32 * wide[row,k,14] + 0.14 * wide[row,k,16] + 0.42/(k+3)**0.7

        # Не предлагаем опору и объявления, по которым уже писали.
        good = 0
        for k in range(size):
            i = pool[k]
            p = personal[i]
            if i == a or not active[i] or (p >= 0 and pair[p, 3] > 0) or blocked[i] == row:
                priority[i] = 0
                continue
            pool[good] = i
            good += 1
        items = pool[:good]
        if good > limit:
            items = items[np.argpartition(-priority[items], limit - 1)[:limit]]
        for k in range(len(items)):
            i = items[k]
            result[row, k] = i
            s, g, x = stats[i], scores[i], features[row, k]
            # Популярность самого объявления.
            x[:14] = s[:14]
            x[14] = pop[i]
            x[15] = (s[5] + 0.2) / (s[3] + 10)
            x[16] = (s[4] + 1) / (s[3] + 10)
            x[17] = (s[7] + 1) / (s[9] + 7)
            # Что с этим объявлением делал покупатель.
            p = personal[i]
            if p >= 0:
                x[18] = pair[p, 1] > 0
                x[19] = pair[p, 2] > 0
                x[20] = pair[p, 4]
                x[21] = pair[p, 1]
                x[22] = pair[p, 2]
                x[23] = pair[p, 6]
            x[24] = place[i] == place[a]
            x[25] = cities[place[i]] / max(right - left, 1)
            x[26] = rank[i, 0]
            x[27] = rank[i, 1]
            # Совместные действия и общие сведения о запросе.
            x[28:41] = g[:13]
            x[41] = g[0] / (3 + s[3])
            x[42] = right - left
            x[43] = likes
            x[44] = chats
            if personal[a] >= 0:
                x[45] = pair[personal[a], 0]
                x[46] = pair[personal[a], 4]
                x[47] = pair[personal[a], 2] > 0
            x[48] = stats[a, 3]
            x[49] = start[-1]
            x[50] = category
            x[51] = region
            x[52] = g[8] / (1 + s[5])
            x[53] = g[9] / (1 + s[7])
            x[54] = (s[11] + 0.2) / (s[7] + 10)
            x[55] = s[2] / (s[3] + 1)
            x[56] = g[7] / (1 + s[4])

            # Интерес в последние часы и контакты у соседей.
            x[57:62] = s[14:19]
            x[62] = (s[16] + 0.1) / (s[6] + 5)
            x[63] = s[3] - g[0]
            x[64] = (s[6] + 1) / (s[7] + 4)
            x[65] = (s[10] + 0.5) / (s[7] + 8)
            x[66:71] = g[13:18]
            if p >= 0:
                x[71] = p - left + 1
                x[72] = pair[p, 7]
                x[73] = pair[p, 8]
                x[74] = pair[p, 6] - pair[p, 0]
                x[78] = pair[p, 0] - x[45]
            x[75] = city_chats[place[i]]
            x[76] = city_likes[place[i]]
            x[77] = since_chat
            x[79] = g[2] / (1 + s[3])
            x[80] = s[21] if s[20] == u + 1 else s[19]
            x[81:83] = g[18:20]
            x[83:95] = g[20:32]
            x[95] = g[21] * rarity[i]
            x[96] = g[26] / (s[3] + 2)
            x[97] = g[24] / (g[20] + 0.25)
            x[98] = g[20] / (s[3] + 3)
            x[99] = (city_chats[place[i]] + 0.25) / (chats + 1)
            x[100] = s[0] - x[23] if p >= 0 else 0
            z = info[i]
            x[101:110] = z
            x[110] = (s[5] + 0.2) / (z[1] + 3)
            x[111] = (z[1] + 1) / (s[3] + 5)
            x[112] = (z[7] + 1) / (s[3] + 8)
            x[113] = (z[6] + 1) / (z[5] + 4)
            x[114] = (z[8] + 1) / (z[5] + 6)
            x[115] = x[20] / (s[2] + 1)
            if position[i] >= 0:
                x[119:137] = wide[row, position[i]]

        # Место кандидата среди вариантов для того же запроса.
        for col in range(3):
            key = (95, 87, 110)[col]
            order = np.argsort(-features[row, :len(items), key])
            rank_pos = 0
            for k in range(len(order)):
                v = features[row, order[k], key]
                if k == 0 or v != features[row, order[k-1], key]:
                    rank_pos = k + 1
                features[row, order[k], 116+col] = rank_pos

        for i in extra[row]:
            if i >= 0:
                position[i] = -1
        for k in range(good):
            priority[pool[k]] = 0
        for k in range(count):
            scores[touched[k], :] = 0
        for j in range(left, right):
            seed[ids[j]] = 0
            personal[ids[j]] = -1
            cities[place[ids[j]]] = 0
            city_chats[place[ids[j]]] = 0
            city_likes[place[ids[j]]] = 0
    return result, features


@njit(cache=True)
def labels(user, item, time, event, cut, buyers, anchors, found, active):
    # Знаменатель метрики учитывает и пропущенные релевантные товары.
    target = np.zeros_like(found, dtype=np.int8)
    total = np.zeros(len(buyers), np.int32)
    visible = np.zeros(len(buyers), np.int32)
    last = np.full(len(active), -1, np.int32)
    row = 0
    for j in range(len(user)):
        if event[j] != 2 or not (cut <= time[j] < cut + day):
            continue
        while row < len(buyers) and buyers[row] < user[j]:
            row += 1
        if row == len(buyers):
            break
        i = item[j]
        if user[j] != buyers[row] or i == anchors[row] or last[i] == row:
            continue
        last[i] = row
        total[row] += 1
        visible[row] += active[i]
        for k in range(found.shape[1]):
            if found[row, k] == i:
                target[row, k] = 1
    return target, total, visible


def candidates(buyers, anchors, start, ids, pair, stats, place, active,
               n_places, category, region, block_start, block_ids, people, products, context, limit=100):
    if context is not None:
        all_users, all_items, graph, vectors = context
        users = lookup(all_users, people[buyers])
        items = lookup(all_items, products)
        extra, wide = expand(graph, users, items, active)
    else:
        extra = np.empty((len(buyers), 0), np.int32)
        wide = np.empty((len(buyers), 0, 18), np.float32)

    found, x = build(buyers, anchors, start, ids, pair, stats, place, active,
                     n_places, category, region, block_start, block_ids, extra, wide, limit)
    if context is not None:
        x[:, :, 137:] = similarities(vectors, graph, users, items, buyers, anchors,
                                      ids, pair, start, found, place)
    return found, x
