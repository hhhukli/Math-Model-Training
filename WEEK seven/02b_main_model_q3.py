import pandas as pd
from gekko import GEKKO
import networkx as nx


def run_main_model():
    print("🚀 启动 GEKKO 全网联合规划引擎...")

    # ==========================================
    # 1. 读取我们辛辛苦苦打下的数据底座
    # ==========================================
    try:
        # 读取运输底价账本
        cost_df = pd.read_csv('./data/Q3_cost_matrix.csv')
    except FileNotFoundError:
        print("❌ 找不到报价单！请先运行 02a_preprocess_q3.py")
        return

    # 将底价账本转换成快查字典: cost_dict['S1']['A10'] = 35.5
    cost_dict = {}
    for _, row in cost_df.iterrows():
        p, t, c = row['Plant'], row['Target_Node'], row['Min_Transport_Cost']
        if p not in cost_dict: cost_dict[p] = {}
        cost_dict[p][t] = c

    # 钢厂名单与最大产能上限 (单位: 万吨, 假设值, 请根据题目真实产能修改)
    plants = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
    plant_capacity = {'S1': 800, 'S2': 800, 'S3': 1000, 'S4': 2000, 'S5': 2000, 'S6': 2000, 'S7': 3000}


    # ==========================================
    # 2. 定义候选管道清单 (你需要在这里把图二的分叉线补全)
    # 格式: ('端点1', '端点2', 管道长度)
    # ==========================================
    pipeline_edges = [
        ('A1', 'A2', 104),
        ('A2', 'A3', 301),
        ('A3', 'A4', 750),
        ('A4', 'A5', 606),
        ('A5', 'A6', 194),
        ('A6', 'A7', 205),
        ('A7', 'A8', 201),
        ('A8', 'A9', 680),
        ('A9', 'A10', 480),
        ('A10', 'A11', 300),
        ('A11', 'A12', 220),
        ('A12', 'A13', 210),
        ('A13', 'A14', 420),
        ('A14', 'A15', 500),
        ('A9', 'A16', 42),
        ('A11', 'A17', 10),
        ('A17', 'A18', 130),
        ('A17', 'A19', 190),
        ('A19', 'A20', 260),
        ('A20', 'A21', 100),
    ]

    # 提取所有需要连通的节点 (不包含钢厂，仅限管道交汇点 A 和 J)
    # 树状网的神奇数学定律: 选中的管道数 = 节点总数 - 1
    pipe_nodes = set()
    for u, v, length in pipeline_edges:
        pipe_nodes.add(u)
        pipe_nodes.add(v)

    required_edges_count = len(pipe_nodes) - 1

    # ==========================================
    # 3. 召唤 GEKKO 建立数学模型
    # ==========================================
    m = GEKKO(remote=False)

    # 核心决策变量 1: 这条管道到底修不修？ (0:不修, 1:修)
    build_vars = {i: m.Var(value=0, lb=0, ub=1, integer=True) for i in range(len(pipeline_edges))}

    # 核心决策变量 2: 某个钢厂给某条管道发了多少货？
    # supply_vars['S1'][0] 表示 S1 给第 0 条管道发的数量
    supply_vars = {p: {i: m.Var(value=0, lb=0) for i in range(len(pipeline_edges))} for p in plants}

    # ==========================================
    # 4. 施加包工头铁律 (约束条件)
    # ==========================================

    # 铁律 1: 树状管网约束 (修的管子总数 必须等于 节点数-1)
    m.Equation(m.sum([build_vars[i] for i in range(len(pipeline_edges))]) == required_edges_count)

    # 铁律 2: 供需约束 (如果决定修这条管子，各钢厂发来的货加起来必须等于管子长度)
    for i, (u, v, length) in enumerate(pipeline_edges):
        total_supply_for_this_pipe = m.sum([supply_vars[p][i] for p in plants])
        # 如果 build_vars[i] 是 1，供货等于 length；如果是 0，供货必须是 0
        m.Equation(total_supply_for_this_pipe == length * build_vars[i])

    # 铁律 3: 产能约束 (每个钢厂发往全国的货，不能超过它的最大产能)
    for p in plants:
        total_out_from_p = m.sum([supply_vars[p][i] for i in range(len(pipeline_edges))])
        m.Equation(total_out_from_p <= plant_capacity[p])

    # ==========================================
    # 5. 终极算账 (目标函数：让总造价最低)
    # ==========================================
    total_cost = 0

    # 管线建设费 (假设铺设费用为 0.1万/公里，请根据题目改动)
    unit_build_cost = 0.1
    for i, (u, v, length) in enumerate(pipeline_edges):
        total_cost += build_vars[i] * length * unit_build_cost

    # 运费计算
    for p in plants:
        for i, (u, v, length) in enumerate(pipeline_edges):
            # 管子两端，谁离钢厂近，我们就把钢管卸在谁那儿，然后往另一头铺
            cost_to_u = cost_dict[p].get(u, 999999)
            cost_to_v = cost_dict[p].get(v, 999999)
            cheaper_delivery_cost = min(cost_to_u, cost_to_v)

            # 运费 = 供货量 * 吨公里单价
            total_cost += supply_vars[p][i] * cheaper_delivery_cost

    m.Minimize(total_cost)

    # ==========================================
    # 6. 求解并生成施工图纸
    # ==========================================
    m.options.SOLVER = 1  # 启用 APOPT 混合整数规划求解器
    print("⏳ 包工头疯狂拨算盘中，请稍候...")
    m.solve(disp=False)

    print("\n🎉 求解成功！GEKKO 找到了全网最低造价方案！")
    print(f"💰 【工程总预算】: {m.options.OBJFCNVAL:.2f} 万元\n")

    print("📜 【管网铺设与发货清单】:")
    records = []
    for i, (u, v, length) in enumerate(pipeline_edges):
        if build_vars[i].value[0] > 0.5:  # 因为是 0-1 变量，大于0.5说明被选中了
            print(f"🚧 铺设路段: {u} <---> {v} (长度: {length}km)")
            for p in plants:
                vol = supply_vars[p][i].value[0]
                if vol > 0.01:
                    print(f"   🚛 供应商: {p} 发货量: {vol:.2f} 吨")
                    records.append({'pra': f'{u}-{v}', 'length': length, 'factory': p, 'quantity': round(vol, 2)})

    # 保存最终成绩单
    final_df = pd.DataFrame(records)
    final_df.to_csv('./data/Q3_detailed_logistics.csv', index=False)
    print("\n💾 详细施工账本已保存至 ./data/Q3_detailed_logistics.csv")


if __name__ == '__main__':
    run_main_model()