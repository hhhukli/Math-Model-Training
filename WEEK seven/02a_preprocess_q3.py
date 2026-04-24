import pandas as pd
import networkx as nx
import math


def get_rail_cost(dist):
    """最核心的包工头账本：铁路阶梯计价函数"""
    if pd.isna(dist) or dist == float('inf'): return float('inf')
    if dist == 0: return 0
    if dist <= 300: return 20
    if dist <= 350: return 23
    if dist <= 400: return 26
    if dist <= 450: return 29
    if dist <= 500: return 32
    if dist <= 600: return 37
    if dist <= 700: return 44
    if dist <= 800: return 50
    if dist <= 900: return 55
    if dist <= 1000: return 60
    return 60 + math.ceil((dist - 1000) / 100) * 5


def run_preprocessing():
    # 1. 读取你刚才手敲的完美底表 (严格遵守相对路径)
    df = pd.read_csv('./data/network_edges_q3.csv')

    # 2. 建立两个平行的物理世界：纯铁路网 和 纯公路网
    G_rail = nx.Graph()
    G_road = nx.Graph()
    nodes = set(df['source']).union(set(df['target']))

    G_rail.add_nodes_from(nodes)
    G_road.add_nodes_from(nodes)

    for _, row in df.iterrows():
        u, v, dist, e_type = row['source'], row['target'], row['distance'], row['type']
        if e_type == 'rail':
            G_rail.add_edge(u, v, weight=dist)
        elif e_type == 'road':
            G_road.add_edge(u, v, weight=dist * 0.1)  # 公路直接按 0.1万/公里 换算成钱

    # 3. 算出图上任意两点之间的“纯铁路物理距离”和“纯公路直达运费”
    rail_dist_dict = dict(nx.all_pairs_dijkstra_path_length(G_rail))
    road_cost_dict = dict(nx.all_pairs_dijkstra_path_length(G_road))

    # 4. 融合建立“公铁联运超级网” (G_intermodal)
    # 这个网的精髓在于：我们把所有两两之间的最便宜直达方式连起来
    G_intermodal = nx.Graph()
    G_intermodal.add_nodes_from(nodes)

    for u in nodes:
        for v in nodes:
            if u == v:
                continue

            # 算铁路的钱 (如果这两点之间通火车的话)
            rail_c = float('inf')
            if u in rail_dist_dict and v in rail_dist_dict[u]:
                rail_c = get_rail_cost(rail_dist_dict[u][v])

            # 算公路的钱
            road_c = float('inf')
            if u in road_cost_dict and v in road_cost_dict[u]:
                road_c = road_cost_dict[u][v]

            # 挑出“直达”最便宜的方式，连上线
            best_direct_cost = min(rail_c, road_c)
            if best_direct_cost < float('inf'):
                G_intermodal.add_edge(u, v, weight=best_direct_cost)

    # 5. 最后在超级网上再跑一次 Dijkstra
    # 这一步极其逆天，它能自动解决类似“坐一段火车，卸货，转卡车抄近道”的极限省钱路线
    final_cost_dict = dict(nx.all_pairs_dijkstra_path_length(G_intermodal))

    # 6. 把 7 个钢厂 (S1-S7) 到全网所有铺设节点的运费提取出来，存成表格
    plants = [f'S{i}' for i in range(1, 8)]
    records = []

    for p in plants:
        if p not in final_cost_dict: continue
        for target_node, cost in final_cost_dict[p].items():
            records.append({
                'Plant': p,
                'Target_Node': target_node,
                'Min_Transport_Cost': round(cost, 4)
            })

    # 转化为 DataFrame 并装进数据保险箱
    df_cost = pd.DataFrame(records)
    df_cost.to_csv('./data/Q3_cost_matrix.csv', index=False)

    print(f"🎉 预处理完成！全网最优公铁联运价格表已生成！")
    print(f"📊 探测到 {len(df_cost)} 条极其精准的发车底价记录，已保存至 ./data/Q3_cost_matrix.csv")


if __name__ == '__main__':
    run_preprocessing()