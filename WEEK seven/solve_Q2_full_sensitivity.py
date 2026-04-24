#代码的第三步，进行钢管价格和产量的敏感性测试，得出的是结果这些波动对工程总造价的影响
import pandas as pd
import networkx as nx
import math
import pulp
import copy

# ==========================================
# 0. 基础地基与运费计算器
# ==========================================
MIN_PROD = 500
pipeline_edges = [
    ('A1', 'A2', 104), ('A2', 'A3', 301), ('A3', 'A4', 750), ('A4', 'A5', 606),
    ('A5', 'A6', 194), ('A6', 'A7', 205), ('A7', 'A8', 201), ('A8', 'A9', 680),
    ('A9', 'A10', 480), ('A10', 'A11', 300), ('A11', 'A12', 220), ('A12', 'A13', 210),
    ('A13', 'A14', 420), ('A14', 'A15', 500)
]


def get_cost_matrix():
    df = pd.read_csv('./data/network_edges.csv')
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
    for i, u in enumerate(rail_graph.nodes()):
        for v in list(rail_graph.nodes())[i + 1:]:
            try:
                r_dist = nx.shortest_path_length(rail_graph, u, v, weight='weight')
                r_cost = next((c for max_d, c in
                               [(300, 20), (350, 23), (400, 26), (450, 29), (500, 32), (600, 37), (700, 44), (800, 50),
                                (900, 55), (1000, 60)] if r_dist <= max_d), 60 + math.ceil((r_dist - 1000) / 100.0) * 5)
                if final_graph.has_edge(u, v):
                    final_graph[u][v]['weight'] = min(final_graph[u][v]['weight'], r_cost)
                else:
                    final_graph.add_edge(u, v, weight=r_cost)
            except nx.NetworkXNoPath:
                pass
    return dict(nx.all_pairs_dijkstra_path_length(final_graph))


# ==========================================
# 1. 绝对纯洁的黑盒求解器 (基于模型三)
# ==========================================
def run_model_3_blackbox(supply_data, cost_matrix):
    """注意：它现在只看传进来的 supply_data 脸色行事，绝不受外界干扰"""
    plants = list(supply_data.keys())
    exact_node_demands = {node: 0.0 for edge in pipeline_edges for node in edge[:2]}
    laying_cost = 0

    for u, v, L in pipeline_edges:
        P_A = min(supply_data[p]['price'] + cost_matrix[p][u] for p in plants)
        P_B = min(supply_data[p]['price'] + cost_matrix[p][v] for p in plants)
        x_len = max(0, min(L, (L / 2.0) + (P_B - P_A) / 0.2))
        exact_node_demands[u] += x_len
        exact_node_demands[v] += (L - x_len)
        laying_cost += 0.1 * ((x_len ** 2) / 2 + ((L - x_len) ** 2) / 2)

    prob = pulp.LpProblem("Q2_Sensitivity", pulp.LpMinimize)
    x_vars = pulp.LpVariable.dicts("x", ((p, n) for p in plants for n in exact_node_demands.keys()), lowBound=0)
    z_vars = pulp.LpVariable.dicts("z", plants, cat='Binary')
    prob += pulp.lpSum((supply_data[p]['price'] + cost_matrix[p][n]) * x_vars[(p, n)] for p in plants for n in
                       exact_node_demands.keys())

    for n, d in exact_node_demands.items():
        if d > 0: prob += pulp.lpSum(x_vars[(p, n)] for p in plants) == d
    for p in plants:
        tot = pulp.lpSum(x_vars[(p, n)] for n in exact_node_demands.keys())
        prob += tot <= supply_data[p]['max_cap'] * z_vars[p]
        prob += tot >= MIN_PROD * z_vars[p]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    # 如果无解（比如产能砍太多导致供不上货），返回一个极大值
    if prob.status != pulp.LpStatusOptimal:
        return float('inf')
    return pulp.value(prob.objective) + laying_cost


# ==========================================
# 2. 全图打击引擎 A：价格大地震测试
# ==========================================
def analyze_all_prices(base_supply, base_matrix):
    print("🌍 启动全网【销价敏感性】雷达扫描...")
    plants = list(base_supply.keys())
    # 稍微精简一下幅度，测降价 10%，原价，涨价 10%
    rates = [-0.10, 0.0, 0.10]
    rows = []

    # 获取一波毫无干扰的“基准造价”
    baseline_cost = run_model_3_blackbox(base_supply, base_matrix)

    for p in plants:
        for rate in rates:
            if rate == 0.0: continue  # 基准不用重复测

            mock_supply = copy.deepcopy(base_supply)
            old_price = mock_supply[p]['price']
            new_price = old_price * (1 + rate)
            mock_supply[p]['price'] = new_price

            new_cost = run_model_3_blackbox(mock_supply, base_matrix)
            cost_change = new_cost - baseline_cost

            rows.append({
                "测试变量": f"{p} 钢厂价格",
                "波动幅度": f"{rate * 100:>+3.0f}%",
                "实际单价变动": f"{old_price:.1f} -> {new_price:.1f}",
                "新全局总造价": round(new_cost, 2),
                "造价波动差额": round(cost_change, 2)
            })
    return pd.DataFrame(rows)


# ==========================================
# 3. 全图打击引擎 B：产能大地震测试
# ==========================================
def analyze_all_capacities(base_supply, base_matrix):
    print("🌍 启动全网【产能上限敏感性】雷达扫描...")
    plants = list(base_supply.keys())
    # 测产能缩减 20% 和提升 20%
    rates = [-0.20, 0.20]
    rows = []
    baseline_cost = run_model_3_blackbox(base_supply, base_matrix)

    for p in plants:
        for rate in rates:
            mock_supply = copy.deepcopy(base_supply)
            old_cap = mock_supply[p]['max_cap']
            new_cap = old_cap * (1 + rate)
            mock_supply[p]['max_cap'] = new_cap

            new_cost = run_model_3_blackbox(mock_supply, base_matrix)

            # 如果算出来是 inf，说明产能不够导致工程烂尾了
            if new_cost == float('inf'):
                cost_change_str = "❌ 供货断裂，工程无解！"
            else:
                cost_change_str = f"{round(new_cost - baseline_cost, 2)}"

            rows.append({
                "测试变量": f"{p} 钢厂产能",
                "波动幅度": f"{rate * 100:>+3.0f}%",
                "实际产能变动": f"{old_cap} -> {new_cap:.0f}",
                "新全局总造价": "无解" if new_cost == float('inf') else round(new_cost, 2),
                "造价波动差额": cost_change_str
            })
    return pd.DataFrame(rows)


# ==========================================
# 终极总控台
# ==========================================
if __name__ == '__main__':
    supply_info = {
        'S1': {'max_cap': 800, 'price': 160}, 'S2': {'max_cap': 800, 'price': 155},
        'S3': {'max_cap': 1000, 'price': 155}, 'S4': {'max_cap': 2000, 'price': 160},
        'S5': {'max_cap': 2000, 'price': 155}, 'S6': {'max_cap': 2000, 'price': 150},
        'S7': {'max_cap': 3000, 'price': 160}
    }

    cm = get_cost_matrix()

    # 跑价格测试
    df_price = analyze_all_prices(supply_info, cm)
    price_csv = './data/sensitivity_price.csv'
    df_price.to_csv(price_csv, index=False, encoding='utf-8-sig')

    # 跑产能测试
    df_cap = analyze_all_capacities(supply_info, cm)
    cap_csv = './data/sensitivity_capacity111.csv'
    df_cap.to_csv(cap_csv, index=False, encoding='utf-8-sig')

    print("\n🎉 大满贯！第二问的核心分析表已生成！")
    print(f"📁 价格敏感度报告：{price_csv}")
    print(f"📁 产能敏感度报告：{cap_csv}")