#第五步：破坏具体的路段，根据造价和物流的波动对重要路段进行排名
import pandas as pd
import networkx as nx
import math
import pulp

# ==========================================
# 0. 基础地基与全网总需求
# ==========================================
MIN_PROD = 500
pipeline_edges = [
    ('A1', 'A2', 104), ('A2', 'A3', 301), ('A3', 'A4', 750), ('A4', 'A5', 606),
    ('A5', 'A6', 194), ('A6', 'A7', 205), ('A7', 'A8', 201), ('A8', 'A9', 680),
    ('A9', 'A10', 480), ('A10', 'A11', 300), ('A11', 'A12', 220), ('A12', 'A13', 210),
    ('A13', 'A14', 420), ('A14', 'A15', 500)
]
TOTAL_DEMAND = sum([L for u, v, L in pipeline_edges])

supply_info = {
    'S1': {'max_cap': 800, 'price': 160}, 'S2': {'max_cap': 800, 'price': 155},
    'S3': {'max_cap': 1000, 'price': 155}, 'S4': {'max_cap': 2000, 'price': 160},
    'S5': {'max_cap': 2000, 'price': 155}, 'S6': {'max_cap': 2000, 'price': 150},
    'S7': {'max_cap': 3000, 'price': 160}
}
plants = list(supply_info.keys())


# ==========================================
# 1. 带“定向爆破”功能的雷达探路系统
# ==========================================
def get_cost_matrix(broken_edge=None):
    """
    如果传入了 broken_edge (比如 ('A1', 'A2'))，这条路在图里就会彻底消失！
    """
    df = pd.read_csv('./data/network_edges.csv')
    rail_graph, road_graph = nx.Graph(), nx.Graph()

    for _, row in df.iterrows():
        u, v = str(row['source']).strip(), str(row['target']).strip()
        dist, t = row['distance'], str(row['type']).strip()

        # 💣 爆破判定：如果这条路正好是咱们要炸的目标，直接跳过，不修这条路！
        if broken_edge and ({u, v} == set(broken_edge)):
            continue

        if t == 'rail':
            rail_graph.add_edge(u, v, weight=dist)
        else:
            road_graph.add_edge(u, v, weight=0.1 * math.ceil(dist))

    final_graph = nx.Graph()
    final_graph.add_edges_from(road_graph.edges(data=True))

    # 铁路转运逻辑 (同前)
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

    # 如果图被炸断成两截了，这里可能会报错，咱们抓一下异常防崩溃
    try:
        return dict(nx.all_pairs_dijkstra_path_length(final_graph))
    except Exception:
        return None


# ==========================================
# 2. 纯洁的求解器与对账单
# ==========================================
def run_model_perfect(supply_data, cost_matrix):
    if cost_matrix is None: return float('inf'), {}
    exact_node_demands = {node: 0.0 for edge in pipeline_edges for node in edge[:2]}
    laying_cost = 0
    for u, v, L in pipeline_edges:
        P_A = min(supply_data[p]['price'] + cost_matrix[p].get(u, float('inf')) for p in plants)
        P_B = min(supply_data[p]['price'] + cost_matrix[p].get(v, float('inf')) for p in plants)
        x_len = max(0, min(L, (L / 2.0) + (P_B - P_A) / 0.2))
        exact_node_demands[u] += x_len
        exact_node_demands[v] += (L - x_len)
        laying_cost += 0.1 * ((x_len ** 2) / 2 + ((L - x_len) ** 2) / 2)

    prob = pulp.LpProblem("Q2_Road", pulp.LpMinimize)
    x_vars = pulp.LpVariable.dicts("x", ((p, n) for p in plants for n in exact_node_demands.keys()), lowBound=0)
    z_vars = pulp.LpVariable.dicts("z", plants, cat='Binary')

    # 🛠️ 核心修复点：用单行推导式把全网造价一次性打包成【唯一的目标函数】
    prob += pulp.lpSum(
        (supply_data[p]['price'] + cost_matrix[p].get(n, 999999)) * x_vars[(p, n)]
        for p in plants for n in exact_node_demands.keys()
    )

    for n, d in exact_node_demands.items():
        if d > 0: prob += pulp.lpSum(x_vars[(p, n)] for p in plants) == d
    for p in plants:
        tot = pulp.lpSum(x_vars[(p, n)] for n in exact_node_demands.keys())
        prob += tot <= supply_data[p]['max_cap'] * z_vars[p]
        prob += tot >= MIN_PROD * z_vars[p]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if prob.status != pulp.LpStatusOptimal: return float('inf'), {}

    plan = {(p, n): x_vars[(p, n)].varValue for p in plants for n in exact_node_demands.keys() if
            x_vars[(p, n)].varValue > 0.01}
    return pulp.value(prob.objective) + laying_cost, plan


def compare_plans(plan_A, plan_B):
    if not plan_B: return "全网瘫痪", "100%"
    all_routes = set(plan_A.keys()).union(set(plan_B.keys()))
    shift_volume = sum(abs(plan_A.get(r, 0.0) - plan_B.get(r, 0.0)) for r in all_routes)
    actual_shifted_pipes = shift_volume / 2.0
    return round(actual_shifted_pipes, 2), f"{(actual_shifted_pipes / TOTAL_DEMAND) * 100:.2f}%"


# ==========================================
# 终极总控台：开始全网大破坏
# ==========================================
# ==========================================
# 终极总控台：全图地毯式轰炸与灾难定级排序
# ==========================================
# ==========================================
# 终极总控台：全图地毯式轰炸（带白名单保护）
# ==========================================
if __name__ == '__main__':
    print("📸 正在扫描原版地图，生成基准线...")
    base_cm = get_cost_matrix()
    baseline_cost, baseline_plan = run_model_perfect(supply_info, base_cm)

    # 🛡️ 绝对保护名单（白名单）：写在这里的路，拥有免死金牌！
    # 你可以去 network_edges.csv 里查一下 S2 具体连着哪个点，把它填进来
    # 比如 ('S2', '某个火车站或A点')
    whitelist_roads = [
        ('S2', 'J5'),  ('S3', 'J9'), ('S4', 'J12'), ('S5', 'J11'), # 假设这是S2的咽喉，你自己改成真实的节点名
        # ('S1', 'T1'), # 如果还有别的碰不得的路，继续往这加
    ]

    # 将白名单转化为无向集合，防止起点终点写反导致漏网
    protected_set = {frozenset(road) for road in whitelist_roads}

    df_edges = pd.read_csv('./data/network_edges.csv')
    all_roads_in_network = []
    for _, row in df_edges.iterrows():
        all_roads_in_network.append((str(row['source']).strip(), str(row['target']).strip()))

    print(f"🌍 雷达扫描完毕！全网共计发现 {len(all_roads_in_network)} 条独立路段...")

    report_card = []

    for i, broken_road in enumerate(all_roads_in_network):
        # 🕊️ 白名单拦截判定！
        if frozenset(broken_road) in protected_set:
            print(
                f"🕊️ [{i + 1}/{len(all_roads_in_network)}] 触发白名单保护：跳过咽喉要道 {broken_road[0]} <-> {broken_road[1]}")
            continue

        print(f"💣 [{i + 1}/{len(all_roads_in_network)}] 正在定向爆破路段: {broken_road[0]} <-> {broken_road[1]} ...")

        new_cm = get_cost_matrix(broken_edge=broken_road)
        new_cost, new_plan = run_model_perfect(supply_info, new_cm)

        if new_cost == float('inf'):
            report_card.append({
                '瘫痪路段': f"{broken_road[0]} <-> {broken_road[1]}",
                '_raw_diff': 99999999,
                '_raw_shift': 999999,
                '新全局造价(万元)': "❌ 无路可走 (死局)",
                '相比原计划多花(万元)': "---",
                '卡车被迫绕路规模(根)': "全网瘫痪",
                '全网物流大洗牌程度': "100.00%"
            })
        else:
            cost_diff = new_cost - baseline_cost
            shifted_pipes, shift_rate = compare_plans(baseline_plan, new_plan)
            report_card.append({
                '瘫痪路段': f"{broken_road[0]} <-> {broken_road[1]}",
                '_raw_diff': cost_diff,
                '_raw_shift': shifted_pipes,
                '新全局造价(万元)': round(new_cost, 2),
                '相比原计划多花(万元)': round(cost_diff, 2),
                '卡车被迫绕路规模(根)': shifted_pipes,
                '全网物流大洗牌程度': shift_rate
            })

    # 生成 DataFrame 并按灾难程度排序
    df = pd.DataFrame(report_card)
    df = df.sort_values(by=['_raw_diff', '_raw_shift'], ascending=[False, False])
    df = df.drop(columns=['_raw_diff', '_raw_shift'])

    export_path = './data/sensitivity_road_network_FULL111.csv'
    df.to_csv(export_path, index=False, encoding='utf-8-sig')

    print(f"\n🎉 炸裂！全网排查完毕，白名单路段已安全越过！")
    print(f"📁 报告已生成：{export_path}")