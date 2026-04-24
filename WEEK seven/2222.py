#道路重要性的可视化
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.colors as mcolors
import matplotlib.cm as cm


def render_paper_quality_map():
    # 1. Robust relative path handling
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = "."

    image_path = os.path.join(base_dir, "b15b9576975ae37d0790cddeb8ceb207.jpg")
    csv_path = os.path.join(base_dir, "sensitivity_road_network_FULL.csv")
    output_path = os.path.join(base_dir, "paper_ready_heatmap.png")

    # 2. Node Coordinates
    node_coords = {
        "A1": (65, 1016), "A2": (122, 971), "A3": (200, 925), "A4": (253, 882),
        "A5": (336, 837), "A6": (413, 796), "A7": (520, 770), "A8": (601, 674),
        "A9": (666, 624), "A10": (749, 598), "A11": (820, 576), "A12": (961, 503),
        "A13": (1020, 455), "A14": (1141, 376), "A15": (1217, 288), "S1": (477, 488),
        "S2": (362, 251), "S3": (556, 209), "S4": (674, 180), "S5": (857, 470),
        "S6": (1031, 289), "S7": (1219, 123), "J1": (80, 870), "J2": (169, 853),
        "J3": (108, 768), "J4": (171, 624), "J5": (478, 369), "J6": (221, 698),
        "J7": (292, 620), "J8": (407, 624), "J9": (593, 396), "J10": (677, 382),
        "J11": (745, 428), "J12": (704, 279), "J13": (816, 186), "J14": (902, 359),
        "J15": (935, 240), "J16": (1065, 145), "J17": (1154, 121)
    }

    # 3. Load Data
    try:
        img = mpimg.imread(image_path)
        df = pd.read_csv(csv_path)
    except FileNotFoundError as e:
        print(f"Error loading files. Details: {e}")
        return

    # 4. Canvas Setup
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    ax.imshow(img)
    ax.axis('off')

    # 5. Colormap Setup (Fixing DeprecationWarning)
    max_cost = df['相比原计划多花(万元)'].max()
    norm = mcolors.Normalize(vmin=0, vmax=1.0)
    # 使用新版推荐的获取方式：plt.colormaps.get_cmap
    cmap = plt.colormaps.get_cmap('Reds')

    # 6. Draw the specific edges
    for _, row in df.iterrows():
        edge_str = row['瘫痪路段']
        cost = row['相比原计划多花(万元)']

        normalized_importance = cost / max_cost if max_cost != 0 else 0

        if "<->" in edge_str:
            nodes = [n.strip() for n in edge_str.split("<->")]
            if len(nodes) == 2:
                u, v = nodes[0], nodes[1]
                if u in node_coords and v in node_coords:
                    x_values = [node_coords[u][0], node_coords[v][0]]
                    y_values = [node_coords[u][1], node_coords[v][1]]

                    color = cmap(norm(normalized_importance))
                    thickness = 2 + 6 * normalized_importance
                    ax.plot(x_values, y_values, color=color, linewidth=thickness,
                            solid_capstyle='round', alpha=0.85)

    # 7. Add Academic Legend (Colorbar)
    # 先创建 ScalarMappable，然后创建 colorbar，最后再设置 label
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
    # 在这里设置 label，确保 cbar 变量已经存在
    cbar.set_label('Relative Vulnerability Index (0 - 1.0)', rotation=270, labelpad=20)

    # 8. Render and Save
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
    print(f"Success! High-resolution publication image saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    render_paper_quality_map()