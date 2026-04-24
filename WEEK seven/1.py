#集成，结果是发货厂、目的节点、运费、单价、具体路线
import pandas as pd
import networkx as nx
import math
from gekko import GEKKO
import os

# ==========================================
# 1. 基础配置与咱们打好的地基
# ==========================================
MIN_PROD = 500
supply_info = {
    'S1': {'max_cap': 800, 'price': 160},
    'S2': {'max_cap': 800, 'price': 155},
    'S3': {'max_cap': 1000, 'price': 155},
    'S4': {'max_cap': 2000, 'price': 160},
    'S5': {'max_cap': 2000, 'price': 155},
    'S6': {'max_cap': 2000, 'price': 150},
    'S7': {'max_cap': 3000, 'price': 160}
}

pipeline_edges = [
    ('A1', 'A2', 104), ('A2', 'A3', 301), ('A3', 'A4', 750),
    ('A4', 'A5', 606), ('A5', 'A6', 194), ('A6', 'A7', 205),
    ('A7', 'A8', 201), ('A8', 'A9', 680), ('A9', 'A10', 480),
    ('A10', 'A11', 300), ('A11', 'A12', 220), ('A12', 'A13', 210),
    ('A13', 'A14', 420), ('A14', 'A15', 500)
]

# 提取所有需要铺设管道的节点
nodes = list(set([u for edge in pipeline_edges for u in edge[:2]]))
plants = list(supply_info.keys())


# ==========================================
# 2. 算死“最低直达单价”与“行军路线图”
# ==========================================
def get_cost_and_path_matrix(csv_path='./data/network_edges.csv'):
    df = pd.read_csv(csv_path)
    rail_graph, road_graph = nx.Graph(), nx.Graph()
    for _, row in df.iterrows():
        u, v, dist, t = str(row['source']).strip(), str(row['target']).strip(), row['distance'], str(
            row['type']).strip()
        if t == 'rail':
            rail_graph.add_edge(u, v, weight=dist)
        else:
            road_graph.add_edge(u, v, weight=0.1 * math.ceil(dist))

    final_graph = nx.Graph()
    final_graph.add_edges_from(road_graph.edges(data=True))

    rail_nodes = list(rail_graph.nodes())
    for i in range(len(rail_nodes)):
        for j in range(i + 1, len(rail_nodes)):
            u, v = rail_nodes[i], rail_nodes[j]
            try:
                r_dist = nx.shortest_path_length(rail_graph, u, v, weight='weight')
                r_cost = 0
                if r_dist <= 1000:
                    r_cost = next((cost for max_d, cost in
                                   [(300, 20), (350, 23), (400, 26), (450, 29), (500, 32), (600, 37), (700, 44),
                                    (800, 50), (900, 55), (1000, 60)] if r_dist <= max_d), 0)
                else:
                    r_cost = 60 + math.ceil((r_dist - 1000) / 100.0) * 5

                if final_graph.has_edge(u, v):
                    final_graph[u][v]['weight'] = min(final_graph[u][v]['weight'], r_cost)
                else:
                    final_graph.add_edge(u, v, weight=r_cost)
            except nx.NetworkXNoPath:
                pass

    distances = {}
    paths = {}
    for source, (dist_dict, path_dict) in nx.all_pairs_dijkstra(final_graph, weight='weight'):
        distances[source] = dist_dict
        paths[source] = path_dict

    return distances, paths


# ==========================================
# 3. 终极一战：非线性二次规划求解与表格导出！
# ==========================================
def run_gekko_miqp():
    print("雷达已启动，生成全网底价表与路线图...")
    cost_matrix, path_matrix = get_cost_and_path_matrix()

    print("正在唤醒 GEKKO 非线性求解引擎...")
    m = GEKKO(remote=False)
    m.options.SOLVER = 1

    y = {p: {n: m.Var(lb=0, name=f"y_{p}_{n}") for n in nodes} for p in plants}

    x = {}
    for u, v, L in pipeline_edges:
        x[(u, v)] = m.Var(lb=0, ub=L, name=f"x_{u}_{v}")
        x[(v, u)] = m.Var(lb=0, ub=L, name=f"x_{v}_{u}")

    z = {p: m.Var(lb=0, ub=1, integer=True, name=f"z_{p}") for p in plants}

    print("构建物理约束与二次抛物线目标函数...")

    for u, v, L in pipeline_edges:
        m.Equation(x[(u, v)] + x[(v, u)] == L)

    for n in nodes:
        inflow = sum([y[p][n] for p in plants])
        outflow_list = []
        for u, v, L in pipeline_edges:
            if u == n: outflow_list.append(x[(n, v)])
            if v == n: outflow_list.append(x[(n, u)])
        m.Equation(inflow == sum(outflow_list))

    for p in plants:
        total_prod = sum([y[p][n] for n in nodes])
        m.Equation(total_prod <= supply_info[p]['max_cap'] * z[p])
        m.Equation(total_prod >= MIN_PROD * z[p])

    obj = 0
    for p in plants:
        for n in nodes:
            obj += (supply_info[p]['price'] + cost_matrix[p][n]) * y[p][n]

    for u, v, L in pipeline_edges:
        obj += 0.05 * (x[(u, v)] ** 2)
        obj += 0.05 * (x[(v, u)] ** 2)

    m.Minimize(obj)

    print("发动算力，硬刚抛物线...")
    m.solve(disp=False)

    print("\n" + "=" * 50)
    print("🎉 MIQP 求解彻底成功！")
    print(f"【究极最低总费用】: {m.options.OBJFCNVAL:.2f} 万元")
    print("=" * 50)

    # ==========================================
    # 4. 数据提取与表格生成
    # ==========================================
    table_data = []

    print("\n🚚 详细物流发车单 (具体走哪条路)：")
    for p in plants:
        for n in nodes:
            qty = y[p][n].value[0]
            if qty > 0.1:
                route_str = " ➔ ".join(path_matrix[p][n])
                unit_cost = cost_matrix[p][n]

                # 打印到控制台
                print(f"  📦 [批次] 从 {p} 发往 {n}: 运送 {qty:.2f} 根")
                print(f"       [路线] {route_str}")
                print(f"       [运费] 每根 {unit_cost:.2f} 万元")

                # 收集到表格数据列表中
                table_data.append({
                    '发货钢厂': p,
                    '目的节点': n,
                    '运送数量(根)': round(qty, 2),
                    '单位运费(万元/根)': round(unit_cost, 4),
                    '出厂单价(万元/根)': supply_info[p]['price'],
                    '该批次总花销(万元)': round(qty * (unit_cost + supply_info[p]['price']), 2),
                    '具体运输路线': route_str
                })

    # 将数据转化为 pandas DataFrame 并导出为 CSV
    df = pd.DataFrame(table_data)

    # 确保 data 目录存在
    os.makedirs('./data', exist_ok=True)

    export_path = './data/Q1_detailed_logistics_plan111.csv'
    # 使用 utf-8-sig 编码，防止用 Excel 打开时中文乱码
    df.to_csv(export_path, index=False, encoding='utf-8-sig')
    print(f"\n📁 卧槽牛逼！完美的发车底单表格已生成：{export_path}")

    print("\n📍 管道黄金碰头点：")
    for u, v, L in pipeline_edges:
        铺设u = x[(u, v)].value[0]
        铺设v = x[(v, u)].value[0]
        print(f"  🔧 路段 {u}-{v}: 从 {u} 铺 {铺设u:.2f}km，从 {v} 铺 {铺设v:.2f}km")


if __name__ == '__main__':
    run_gekko_miqp()
