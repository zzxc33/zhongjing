#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Node2Vec 异构图推荐 — 离线训练脚本
==================================

将音乐推荐系统的数据构建成异构图（用户/歌曲/艺人/流派/歌单），
用 Node2Vec 训练节点向量，存回 MySQL 供 Java 在线检索使用。

异构图结构：
    User ──LIKED──▶ Song
    User ──PLAYED──▶ Song
    Song ──IN──▶ Playlist
    Song ──BELONGS_TO──▶ Genre
    Song ──BY──▶ Artist

依赖安装（第一次跑，建议 Python 3.12，numpy/gensim 有现成 wheel）：
    pip install "setuptools<81" pymysql networkx node2vec numpy
    # node2vec 0.4.3 仍依赖 pkg_resources，setuptools>=81 已移除，需锁 <81

用法：
    # 默认连接 localhost:3306/music_recommendation，自动跑全流程
    python scripts/train_node2vec.py

    # 自定义 MySQL 连接
    python scripts/train_node2vec.py --host 127.0.0.1 --user root --password 123 --db music_recommendation

    # 只训练不写回（调试用）
    python scripts/train_node2vec.py --dry-run

产出：
    1. MySQL song_vectors 表：每个 song 一个 embedding（128 维 JSON）
    2. 控制台打印 Top-5 相似歌曲对（质量验证）
    3. 控制台打印冷启动新歌通过流派/艺人获得向量的示例
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Node2Vec 异构图训练脚本')
parser.add_argument('--host', default='localhost', help='MySQL host (default: localhost)')
parser.add_argument('--port', type=int, default=3306, help='MySQL port (default: 3306)')
parser.add_argument('--user', default='root', help='MySQL user (default: root)')
parser.add_argument('--password', default='123', help='MySQL password (default: 123)')
parser.add_argument('--db', default='music_recommendation', help='MySQL database (default: music_recommendation)')
parser.add_argument('--vector-dim', type=int, default=128, help='Embedding 维度 (default: 128)')
parser.add_argument('--dry-run', action='store_true', help='只训练验证，不写回数据库')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# 依赖检查 + 导入
# ---------------------------------------------------------------------------
try:
    import pymysql
    import numpy as np
    import networkx as nx
    from node2vec import Node2Vec
except ImportError as e:
    print(f'❌ 缺少依赖：{e}')
    print('请先运行：pip install pymysql networkx node2vec numpy')
    sys.exit(1)

print('=' * 60)
print('🎯 Node2Vec 异构图推荐训练')
print('=' * 60)

# ---------------------------------------------------------------------------
# Step 1: 从 MySQL 导出数据
# ---------------------------------------------------------------------------
print('\n📥 Step 1: 连接 MySQL 导出数据...')

try:
    conn = pymysql.connect(
        host=args.host, port=args.port,
        user=args.user, password=args.password,
        database=args.db, charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor
    )
except Exception as e:
    print(f'❌ MySQL 连接失败：{e}')
    print('   请检查 MySQL 是否启动、数据库是否存在、用户名密码是否正确')
    sys.exit(1)

with conn.cursor() as cur:
    # 歌曲
    cur.execute('SELECT id, title, artist, genre FROM songs')
    songs = cur.fetchall()
    print(f'   songs: {len(songs)} 条')

    # 歌曲所属歌单
    cur.execute('SELECT ps.song_id, ps.playlist_id, ps.sort_order FROM playlist_songs ps')
    playlist_songs = cur.fetchall()
    print(f'   playlist_songs: {len(playlist_songs)} 条')

    # 歌单（用于取 user_id）
    cur.execute('SELECT id, user_id FROM playlists')
    playlists = cur.fetchall()
    print(f'   playlists: {len(playlists)} 条')

    # 交互（播放 + 点赞）
    cur.execute('SELECT user_id, song_id, play_count, is_liked FROM user_song_interactions')
    interactions = cur.fetchall()
    print(f'   interactions: {len(interactions)} 条')

# 为了让图有更多边（种子数据里 interactions 可能为空），
# 用 playlist_songs 和 playlists 反推出"创建歌单的 user 与歌单内歌曲也有隐式交互"
playlist_creator_map = {pl['id']: pl['user_id'] for pl in playlists}  # playlist_id -> user_id

conn.close()

# ---------------------------------------------------------------------------
# Step 2: 构建异构图（NetworkX 无向图）
# ---------------------------------------------------------------------------
print('\n🕸️ Step 2: 构建异构图...')

G = nx.Graph()

# 节点命名约定：用前缀区分类型，避免 id 冲突
#   s_123 = Song #123
#   u_1   = User #1
#   a_周杰伦 = Artist
#   g_流行 = Genre
#   p_5   = Playlist #5

def song_id(sid):  return f's_{sid}'
def user_id(uid):  return f'u_{uid}'
def artist_id(a):  return f'a_{a}'
def genre_id(g):   return f'g_{g}'
def playlist_id(p): return f'p_{p}'

# 添加所有歌曲节点，并连到流派/艺人
song_meta = {}  # s_xxx -> {title, artist, genre}
for s in songs:
    sid = song_id(s['id'])
    G.add_node(sid, type='song', song_id=s['id'])
    song_meta[sid] = {'title': s['title'], 'artist': s['artist'], 'genre': s['genre']}

    # 歌曲 -> 流派（无向，权重 1）
    if s['genre']:
        g = genre_id(s['genre'])
        G.add_node(g, type='genre', name=s['genre'])
        G.add_edge(sid, g, weight=1.0, etype='BELONGS_TO')

    # 歌曲 -> 艺人（无向，权重 1）
    if s['artist']:
        a = artist_id(s['artist'])
        G.add_node(a, type='artist', name=s['artist'])
        G.add_edge(sid, a, weight=1.0, etype='BY')

print(f'   添加歌曲节点 + 流派/艺人边：{len(G.nodes)} 节点, {len(G.edges)} 边')

# User Song Interaction 边（加权）
for it in interactions:
    uid = user_id(it['user_id'])
    sid = song_id(it['song_id'])
    G.add_node(uid, type='user', user_id=it['user_id'])

    # 点赞权重最高，播放其次
    like_w = float(it['is_liked']) * 3.0      # 点赞 = 3，未点赞 = 0
    play_w = min(float(it['play_count']), 10.0) * 0.5  # 播放数折算，封顶 5
    w = like_w + play_w
    if w > 0:
        # 边可能已存在（同一 user-song 同时点赞和播放），累加权重
        if G.has_edge(uid, sid):
            G[uid][sid]['weight'] += w
        else:
            G.add_edge(uid, sid, weight=w, etype='INTERACTED')

print(f'   添加 User-Song 交互边：{len(G.nodes)} 节点, {len(G.edges)} 边')

# Playlist 边（Song -> Playlist -> User）
for ps in playlist_songs:
    pid = playlist_id(ps['playlist_id'])
    sid = song_id(ps['song_id'])
    sort_order = ps['sort_order'] or 0
    # sort_order 越小权重越高（排在前面的歌曲更重要）
    w = 2.0 / max(sort_order + 1, 1)

    if not G.has_node(pid):
        G.add_node(pid, type='playlist', playlist_id=ps['playlist_id'])
    G.add_edge(sid, pid, weight=w, etype='IN_PLAYLIST')

    # 创建歌单的 user -> playlist -> 歌单内的 song（隐式喜欢）
    creator = playlist_creator_map.get(ps['playlist_id'])
    if creator is not None:
        uid = user_id(creator)
        G.add_node(uid, type='user', user_id=creator)
        if G.has_edge(uid, pid):
            G[uid][pid]['weight'] += 2.0
        else:
            G.add_edge(uid, pid, weight=2.0, etype='CREATED')

print(f'   添加 Playlist 边：{len(G.nodes)} 节点, {len(G.edges)} 边')

if len(G.nodes) < 5:
    print('❌ 图太小（<5 节点），Node2Vec 无意义。请确认 MySQL 数据是否导入。')
    sys.exit(1)

# ---------------------------------------------------------------------------
# Step 3: Node2Vec 训练
# ---------------------------------------------------------------------------
print(f'\n🧠 Step 3: Node2Vec 训练（dim={args.vector_dim}）...')

t0 = time.time()

# Node2Vec 参数说明：
#   p = 1.0, q = 1.0 → DeepWalk 等价（随机游走）
#   p 大 → 少走回头路（BFS 倾向，偏向结构等价）
#   q 小 → 更容易走远方（DFS 倾向，偏向社区等价）
#   这里 p=2, q=0.5：鼓励探索远距离社区，适合异构图
node2vec = Node2Vec(
    G,
    dimensions=args.vector_dim,
    walk_length=80,          # 每次游走长度
    num_walks=20,            # 每个节点游走次数
    p=2.0,                   # 回退概率（大→少回头）
    q=0.5,                   # 进出概率（小→走远路）
    workers=1,               # 小规模数据不需要多进程
    seed=42
)

model = node2vec.fit(
    window=10,               # Word2Vec 上下文窗口
    min_count=1,             # 最低出现次数
    batch_words=5,
    epochs=5                 # 训练轮数
)

dt = time.time() - t0
print(f'   ✅ 训练完成，耗时 {dt:.1f}s ({len(model.wv.key_to_index)} 个节点向量化)')

# ---------------------------------------------------------------------------
# Step 4: 质量验证（打印相似歌曲对）
# ---------------------------------------------------------------------------
print('\n🔍 Step 4: 质量验证 — Top-5 相似歌曲对')

song_nodes = [n for n in G.nodes if G.nodes[n].get('type') == 'song']
similar_pairs = []
for i, a in enumerate(song_nodes):
    # 找 a 的 Top-5 相似节点（可能有 non-song，跳过）
    try:
        sims = model.wv.most_similar(a, topn=30)
    except KeyError:
        continue
    for b, score in sims:
        if b in song_nodes and a < b:  # 避免重复对 (a,b) 和 (b,a)
            similar_pairs.append((score, a, b))
        if len(similar_pairs) > 20:
            break
    if len(similar_pairs) > 20:
        break

similar_pairs.sort(reverse=True)
for score, a, b in similar_pairs[:10]:
    print(f'   {score:.3f}  {song_meta[a]["title"]}({song_meta[a]["genre"]}) ↔ {song_meta[b]["title"]}({song_meta[b]["genre"]})')

# ---------------------------------------------------------------------------
# Step 5: 冷启动验证 — 流派/艺人节点能否找到新歌
# ---------------------------------------------------------------------------
print('\n❄️  Step 5: 冷启动验证 — 流派节点最近邻（应该是该流派的歌）')

genre_nodes = [n for n in G.nodes if G.nodes[n].get('type') == 'genre']
for g in genre_nodes[:5]:
    gname = G.nodes[g].get('name', g)
    try:
        sims = model.wv.most_similar(g, topn=10)
    except KeyError:
        continue
    song_neighbors = [(n, s) for n, s in sims if n in song_nodes]
    print(f'   流派 [{gname}] → {len(song_neighbors)} 首歌，Top3:')
    for sn, sc in song_neighbors[:3]:
        print(f'      {sc:.3f}  {song_meta[sn]["title"]} - {song_meta[sn]["artist"]}')

# ---------------------------------------------------------------------------
# Step 6: 写回 MySQL（song_vectors 表）
# ---------------------------------------------------------------------------
if args.dry_run:
    print('\n⚠️  --dry-run 模式，跳过写回 MySQL')
else:
    print('\n💾 Step 6: 写回 MySQL song_vectors 表...')

    try:
        conn = pymysql.connect(
            host=args.host, port=args.port,
            user=args.user, password=args.password,
            database=args.db, charset='utf8mb4'
        )
    except Exception as e:
        print(f'❌ 写回连接失败：{e}')
        sys.exit(1)

    with conn.cursor() as cur:
        # 确保表存在
        cur.execute('''
            CREATE TABLE IF NOT EXISTS song_vectors (
                song_id    BIGINT PRIMARY KEY,
                vector     TEXT NOT NULL,           -- JSON 数组 [0.123, -0.456, ...] (MySQL 5.5 兼容)
                dim        INT NOT NULL,            -- 维度（方便 Java 侧校验）
                trained_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                CONSTRAINT fk_sv_song FOREIGN KEY (song_id) REFERENCES songs(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        ''')
        conn.commit()

        # 清空旧向量，重新写入
        cur.execute('DELETE FROM song_vectors')

        inserted = 0
        for sn in song_nodes:
            song_pk = G.nodes[sn]['song_id']
            try:
                vec = model.wv[sn]          # numpy array (dim,)
            except KeyError:
                continue                     # 极少数节点可能没被训练到
            vec_json = json.dumps(vec.tolist())
            cur.execute(
                'INSERT INTO song_vectors (song_id, vector, dim) VALUES (%s, %s, %s)',
                (song_pk, vec_json, args.vector_dim)
            )
            inserted += 1

        conn.commit()
    conn.close()

    print(f'   ✅ 已写入 {inserted}/{len(song_nodes)} 首歌的 {args.vector_dim} 维向量')

print('\n' + '=' * 60)
print('🏁 训练完成')
print('=' * 60)
