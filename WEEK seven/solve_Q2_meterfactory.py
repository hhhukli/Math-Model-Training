#这是代码的第四步，量化钢管的涨价对于运输网络的实际影响，称为物流洗牌程度。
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
# 全网需要铺设的总管子长度（用于算偏移百分比）
TOTAL_DEMAND = sum([L for u, v, L in pipeline_edges])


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
# 1. 绝对纯洁的黑盒求解器（吐出总造价和发货单）
# ==========================================
def run_model_perfect(supply_data, cost_matrix):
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

    prob = pulp.LpProblem("Q2", pulp.LpMinimize)
    x_vars = pulp.LpVariable.dicts("x", ((p, n) for p in plants for n in exact_node_demands.keys()), lowBound=0)
    z_vars = pulp.LpVariable.dicts("z", plants, cat='Binary')
    prob += pulp.lpSum((supply_data[p]['price'] + cost_matrix[p][n]) * x_vars[(p, n)] for p in plants for n in
                       exact_node_demands.keys())

    for n, d in exact_node_demands.items():
        if d > 0: prob += pulp.lpSum(x_vars[(p, n)] for p in plants) == d
    for p in plants:
        tot = pulp.lpSum(x_vars[(p, n)] for n in exact_node_demands.keys())
        prob += tot <= supply_data[p]['max_cap'] * z_vars[p];
        prob += tot >= MIN_PROD * z_vars[p]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    if prob.status != pulp.LpStatusOptimal:
        return float('inf'), {}

    # 提取发货单 (把非 0 的运货路线装进字典)
    plan = {}
    for p in plants:
        for n in exact_node_demands.keys():
            val = x_vars[(p, n)].varValue
            if val and val > 0.01:
                plan[(p, n)] = val

    return pulp.value(prob.objective) + laying_cost, plan


# ==========================================
# 2. 核心比对引擎：曼哈顿距离对账法
# ==========================================
def compare_plans(plan_A, plan_B):
    """把两套发货单放在一起对账，算出了多少根管子跑偏了"""
    if not plan_B:  # 如果新方案无解，全网崩溃
        return "全网崩溃", "100%"

    # 取两套方案所有路线的并集
    all_routes = set(plan_A.keys()).union(set(plan_B.keys()))
    shift_volume = 0.0

    for route in all_routes:
        val_A = plan_A.get(route, 0.0)
        val_B = plan_B.get(route, 0.0)
        shift_volume += abs(val_A - val_B)

    # 实体管子转移量 = 总绝对差值 / 2 (因为一进一出算了两次)
    actual_shifted_pipes = shift_volume / 2.0
    shift_percentage = (actual_shifted_pipes / TOTAL_DEMAND) * 100

    return round(actual_shifted_pipes, 2), f"{shift_percentage:.2f}%"


# ==========================================
# 终极总控台：自动遍历与报告生成
# ==========================================
if __name__ == '__main__':
    supply_info = {
        'S1': {'max_cap': 800, 'price': 160}, 'S2': {'max_cap': 800, 'price': 155},
        'S3': {'max_cap': 1000, 'price': 155}, 'S4': {'max_cap': 2000, 'price': 160},
        'S5': {'max_cap': 2000, 'price': 155}, 'S6': {'max_cap': 2000, 'price': 150},
        'S7': {'max_cap': 3000, 'price': 160}
    }
    plants = list(supply_info.keys())

    print("🚀 启动地图扫描与运费雷达...")
    cm = get_cost_matrix()

    print("📸 正在拍摄完美基准线快照 (Baseline)...")
    baseline_cost, baseline_plan = run_model_perfect(supply_info, cm)

    print("⚔️ 开启平行宇宙，全图抗压测试中...")
    report_card = []

    for plant in plants:
        # 我们就拿涨跌 10% 来做个极其典型的敏感度摸底
        for rate in [-0.10, 0.10]:
            mock_data = copy.deepcopy(supply_info)
            mock_data[plant]['price'] *= (1 + rate)

            # 在平行宇宙里重新算账
            new_cost, new_plan = run_model_perfect(mock_data, cm)

            # 现场火拼对账
            cost_diff = new_cost - baseline_cost
            shifted_pipes, shift_rate = compare_plans(baseline_plan, new_plan)

            report_card.append({
                '测试目标': f"{plant}钢厂",
                '价格波动': f"{rate * 100:>+3.0f}%",
                '全局总造价(万元)': round(new_cost, 2),
                '钱数波动(万元)': round(cost_diff, 2),
                '物流大洗牌(偏移管数)': shifted_pipes,
                '全网大洗牌程度': shift_rate
            })

    # 把大账本倒出来
    df = pd.DataFrame(report_card)
    export_path = './data/sensitivity_final_report.csv'
    df.to_csv(export_path, index=False, encoding='utf-8-sig')

    print(f"\n🎉 炸裂！你的终极敏感性对账报告已生成！")
    print(f"📁 赶紧去打开看看吧：{export_path}")