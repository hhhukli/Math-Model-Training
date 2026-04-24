#代码注释：代码的第二步，解决“买钢管+运钢管+铺设碰头”的一揽子问题，通过四种方式计算：虚拟中点法、微元离散法、解析求导断点法、GEKKO 二次规划
import pandas as pd
import networkx as nx
import math
import pulp
import time
from gekko import GEKKO

# ==========================================
# 0. 共享地基数据与运费生成器
# ==========================================
MIN_PROD = 500
supply_info = {
    'S1': {'max_cap': 800, 'price': 160}, 'S2': {'max_cap': 800, 'price': 155},
    'S3': {'max_cap': 1000, 'price': 155}, 'S4': {'max_cap': 2000, 'price': 160},
    'S5': {'max_cap': 2000, 'price': 155}, 'S6': {'max_cap': 2000, 'price': 150},
    'S7': {'max_cap': 3000, 'price': 160}
}
pipeline_edges = [
    ('A1', 'A2', 104), ('A2', 'A3', 301), ('A3', 'A4', 750), ('A4', 'A5', 606),
    ('A5', 'A6', 194), ('A6', 'A7', 205), ('A7', 'A8', 201), ('A8', 'A9', 680),
    ('A9', 'A10', 480), ('A10', 'A11', 300), ('A11', 'A12', 220), ('A12', 'A13', 210),
    ('A13', 'A14', 420), ('A14', 'A15', 500)
]
plants = list(supply_info.keys())
nodes = list(set([u for edge in pipeline_edges for u in edge[:2]]))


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
# 1. 方案一：虚拟中点法 (线性极速版)
# ==========================================
def run_model_1_midpoint(cost_matrix):
    start = time.time()
    midpoint_costs = {
        p: {f"{u}_{v}": min(cost_matrix[p][u], cost_matrix[p][v]) + 0.1 * (L / 2.0) for u, v, L in pipeline_edges} for p
        in plants}
    prob = pulp.LpProblem("Model_1", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", ((p, f"{u}_{v}") for p in plants for u, v, L in pipeline_edges), lowBound=0)
    z = pulp.LpVariable.dicts("z", plants, cat='Binary')
    prob += pulp.lpSum(
        (supply_info[p]['price'] + midpoint_costs[p][f"{u}_{v}"]) * x[(p, f"{u}_{v}")] for p in plants for u, v, L in
        pipeline_edges)
    for u, v, L in pipeline_edges: prob += pulp.lpSum(x[(p, f"{u}_{v}")] for p in plants) == L
    for p in plants:
        tot = pulp.lpSum(x[(p, f"{u}_{v}")] for u, v, L in pipeline_edges)
        prob += tot <= supply_info[p]['max_cap'] * z[p];
        prob += tot >= MIN_PROD * z[p]
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return pulp.value(prob.objective), time.time() - start


# ==========================================
# 2. 方案二：微元离散化法 (切香肠逼近)
# ==========================================
def run_model_2_micro(cost_matrix):
    start = time.time()
    micro_costs, discrete_nodes = {p: {} for p in plants}, []
    for u, v, L in pipeline_edges:
        for k in range(int(L)):
            name = f"{u}_{v}_{k}"
            discrete_nodes.append(name)
            for p in plants: micro_costs[p][name] = min(cost_matrix[p][u] + (k + 0.5) * 0.1,
                                                        cost_matrix[p][v] + (int(L) - k - 0.5) * 0.1)
    prob = pulp.LpProblem("Model_2", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", ((p, n) for p in plants for n in discrete_nodes), lowBound=0)
    z = pulp.LpVariable.dicts("z", plants, cat='Binary')
    prob += pulp.lpSum(
        (supply_info[p]['price'] + micro_costs[p][n]) * x[(p, n)] for p in plants for n in discrete_nodes)
    for n in discrete_nodes: prob += pulp.lpSum(x[(p, n)] for p in plants) == 1
    for p in plants:
        tot = pulp.lpSum(x[(p, n)] for n in discrete_nodes)
        prob += tot <= supply_info[p]['max_cap'] * z[p];
        prob += tot >= MIN_PROD * z[p]
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return pulp.value(prob.objective), time.time() - start


# ==========================================
# 3. 方案三：解析求导断点法 (数学的优雅)
# ==========================================
def run_model_3_iterative(cost_matrix):
    start = time.time()
    exact_node_demands = {node: 0.0 for edge in pipeline_edges for node in edge[:2]}
    laying_cost = 0
    for u, v, L in pipeline_edges:
        P_A, P_B = min(supply_info[p]['price'] + cost_matrix[p][u] for p in plants), min(
            supply_info[p]['price'] + cost_matrix[p][v] for p in plants)
        x_len = max(0, min(L, (L / 2.0) + (P_B - P_A) / 0.2))
        exact_node_demands[u] += x_len;
        exact_node_demands[v] += (L - x_len)
        laying_cost += 0.1 * ((x_len ** 2) / 2 + ((L - x_len) ** 2) / 2)

    prob = pulp.LpProblem("Model_3", pulp.LpMinimize)
    x_vars = pulp.LpVariable.dicts("x", ((p, n) for p in plants for n in exact_node_demands.keys()), lowBound=0)
    z_vars = pulp.LpVariable.dicts("z", plants, cat='Binary')
    prob += pulp.lpSum((supply_info[p]['price'] + cost_matrix[p][n]) * x_vars[(p, n)] for p in plants for n in
                       exact_node_demands.keys())
    for n, d in exact_node_demands.items():
        if d > 0: prob += pulp.lpSum(x_vars[(p, n)] for p in plants) == d
    for p in plants:
        tot = pulp.lpSum(x_vars[(p, n)] for n in exact_node_demands.keys())
        prob += tot <= supply_info[p]['max_cap'] * z_vars[p];
        prob += tot >= MIN_PROD * z_vars[p]
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return pulp.value(prob.objective) + laying_cost, time.time() - start


# ==========================================
# 4. 方案四：GEKKO 二次非线性规划 (暴力原力)
# ==========================================
def run_model_4_miqp(cost_matrix):
    start = time.time()
    m = GEKKO(remote=False);
    m.options.SOLVER = 1
    y = {p: {n: m.Var(lb=0) for n in nodes} for p in plants}
    x = {(u, v): m.Var(lb=0, ub=L) for u, v, L in pipeline_edges for _ in range(1)}
    for u, v, L in pipeline_edges: x[(v, u)] = m.Var(lb=0, ub=L)
    z = {p: m.Var(lb=0, ub=1, integer=True) for p in plants}

    for u, v, L in pipeline_edges: m.Equation(x[(u, v)] + x[(v, u)] == L)
    for n in nodes:
        inflow = sum([y[p][n] for p in plants])
        outflow = sum(
            [x[(n, v)] for u, v, L in pipeline_edges if u == n] + [x[(n, u)] for u, v, L in pipeline_edges if v == n])
        m.Equation(inflow == outflow)
    for p in plants:
        tot = sum([y[p][n] for n in nodes])
        m.Equation(tot <= supply_info[p]['max_cap'] * z[p]);
        m.Equation(tot >= MIN_PROD * z[p])

    obj = sum((supply_info[p]['price'] + cost_matrix[p][n]) * y[p][n] for p in plants for n in nodes)
    for u, v, L in pipeline_edges: obj += 0.05 * (x[(u, v)] ** 2) + 0.05 * (x[(v, u)] ** 2)
    m.Minimize(obj);
    m.solve(disp=False)
    return m.options.OBJFCNVAL, time.time() - start


# ==========================================
# 终极总控台
# ==========================================
if __name__ == '__main__':
    print("🚀 正在生成全网底价矩阵雷达...\n")
    cm = get_cost_matrix()
    results = []

    print("⚔️  模型一（虚拟中点法）运算中...")
    c1, t1 = run_model_1_midpoint(cm)
    results.append(("模型一：虚拟中点 (线性近似)", c1, t1))

    print("⚔️  模型二（微元离散法）运算中 (正在切碎地图)...")
    c2, t2 = run_model_2_micro(cm)
    results.append(("模型二：微元切片 (线性逼近)", c2, t2))

    print("⚔️  模型三（求导断点法）运算中 (正在解析微积分)...")
    c3, t3 = run_model_3_iterative(cm)
    results.append(("模型三：解析求导 (极限微调)", c3, t3))

    print("⚔️  模型四（MIQP 二次规划）运算中 (唤醒 GEKKO 引擎)...")
    c4, t4 = run_model_4_miqp(cm)
    results.append(("模型四：二次规划 (硬刚抛物线)", c4, t4))

    # --- 打印超级战报 ---
    print("\n" + "=" * 65)
    print(f"{'模型名称':<25} | {'总费用 (万元)':<15} | {'耗时 (秒)':<10}")
    print("-" * 65)
    for name, cost, t in results:
        print(f"{name:<25} | {cost:<15.2f} | {t:<10.3f}")
    print("=" * 65)