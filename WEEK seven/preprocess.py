#代码注释：代码的第一步，把复杂的运输网络，降维成单位数量的铁管，从一点到到另点的最低运输费用
import pandas as pd
import networkx as nx
import math

# ==========================================
# 1. 敲定“物资清单”（供应与价格字典）
# ==========================================
# 题目硬性规定：钢厂要么不生产，只要生产就至少得是 500 单位
MIN_PROD = 500

# 将题目表格中的各个钢厂的最大产量和单价录入字典
supply_info = {
    'S1': {'max_cap': 800, 'price': 160},
    'S2': {'max_cap': 800, 'price': 155},
    'S3': {'max_cap': 1000, 'price': 155},
    'S4': {'max_cap': 2000, 'price': 160},
    'S5': {'max_cap': 2000, 'price': 155},
    'S6': {'max_cap': 2000, 'price': 150},
    'S7': {'max_cap': 3000, 'price': 160}
}


# ==========================================
# 2. 封印“计价器”函数（运费规则代码化）
# ==========================================
def calculate_rail_cost(distance):
    """铁路阶梯运价计算器"""
    if distance == 0: return 0
    if distance <= 300:
        return 20
    elif distance <= 350:
        return 23
    elif distance <= 400:
        return 26
    elif distance <= 450:
        return 29
    elif distance <= 500:
        return 32
    elif distance <= 600:
        return 37
    elif distance <= 700:
        return 44
    elif distance <= 800:
        return 50
    elif distance <= 900:
        return 55
    elif distance <= 1000:
        return 60
    else:
        # 1000km以上每增加1至100km运价增加5万元（向上取整）
        extra_dist = distance - 1000
        extra_steps = math.ceil(extra_dist / 100.0)
        return 60 + extra_steps * 5


def calculate_road_cost(distance):
    """公路运价计算器：不足整公里部分按整公里计算"""
    return 0.1 * math.ceil(distance)


# ==========================================
# 3. 算死“最低直达单价”（生成终极运费矩阵）
# ==========================================
def generate_cost_matrix(csv_path='./data/network_edges.csv'):
    # 读取你刚刚辛苦整理好的路网数据
    df = pd.read_csv(csv_path)

    rail_graph = nx.Graph()
    road_graph = nx.Graph()

    # 把图拆成“纯铁路”和“纯公路”两张网
    for _, row in df.iterrows():
        u, v, dist, t = row['source'], row['target'], row['distance'], row['type']
        # 去掉可能的首尾空格，防止读取错误
        u, v, t = str(u).strip(), str(v).strip(), str(t).strip()

        if t == 'rail':
            rail_graph.add_edge(u, v, weight=dist)
        else:
            # 只要是 road，直接把距离换算成公路运费（钱）
            road_graph.add_edge(u, v, weight=calculate_road_cost(dist))

    # 创建一个只看“钱”的终极混合网络
    final_graph = nx.Graph()

    # 先把公路的边（已经是钱了）贴上去
    final_graph.add_edges_from(road_graph.edges(data=True))

    # 算铁路的“直达机票”并贴上去
    rail_nodes = list(rail_graph.nodes())
    for i in range(len(rail_nodes)):
        for j in range(i + 1, len(rail_nodes)):
            u, v = rail_nodes[i], rail_nodes[j]
            try:
                # 算出两个火车站之间的最短物理距离
                rail_dist = nx.shortest_path_length(rail_graph, u, v, weight='weight')
                # 用计价器翻译成“机票钱”
                rail_cost = calculate_rail_cost(rail_dist)

                # 如果图里已经有这俩点的连线（比如有并行的公路），只保留更便宜的
                if final_graph.has_edge(u, v):
                    old_cost = final_graph[u][v]['weight']
                    final_graph[u][v]['weight'] = min(old_cost, rail_cost)
                else:
                    final_graph.add_edge(u, v, weight=rail_cost)
            except nx.NetworkXNoPath:
                pass  # 铁路如果不通就跳过

    # 放出超级探子 Dijkstra，一次性算出所有点到所有点的最低花费
    min_costs = dict(nx.all_pairs_dijkstra_path_length(final_graph))
    return min_costs


# ==========================================
# 运行测试一下咱们的地基稳不稳
# ==========================================
if __name__ == '__main__':
    print("开始生成全网最低运价矩阵...")
    cost_matrix = generate_cost_matrix('./data/network_edges.csv')

    # 随便抽查几个数据看看效果
    print("\n--- 预处理完成，抽查运费单价 ---")
    if 'S1' in cost_matrix and 'A1' in cost_matrix['S1']:
        print(f"从 S1 运到 A1 的最低单位运费是: {cost_matrix['S1']['A1']:.2f} 万元")
    if 'S7' in cost_matrix and 'A15' in cost_matrix['S7']:
        print(f"从 S7 运到 A15 的最低单位运费是: {cost_matrix['S7']['A15']:.2f} 万元")

    print("\n地基全部打完！可以随时喂给优化模型了。")