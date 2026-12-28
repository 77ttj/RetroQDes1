from pathlib import Path

from PIL import Image, ImageDraw, ImageChops
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor


# ============================================================
# 1. 绘图参数
# ============================================================

# 背景颜色
BACKGROUND_COLOR = "#FFFFFF"

# 起始原料边框颜色
STARTING_COLOR = "#287A38"

# 中间体与目标分子边框颜色
PRODUCT_COLOR = "#D5A627"

# 连接线和反应节点颜色
LINE_COLOR = "#111111"

# 节点间距
HORIZONTAL_GAP = 110
VERTICAL_GAP = 65

# 分子图片内边距
PADDING = 18

# 圆角半径
CORNER_RADIUS = 12

# 边框宽度
BORDER_WIDTH = 1

# 连接线宽度
LINE_WIDTH = 1

# 黑色反应节点半径
REACTION_RADIUS = 8

# 图片外围留白
MARGIN = 30

# 高清绘图倍率
SCALE = 3

# 分子结构图尺寸限制
MIN_WIDTH = 130
MIN_HEIGHT = 85
MAX_WIDTH = 320
MAX_HEIGHT = 235


# ============================================================
# 2. 分子节点
# ============================================================

class MoleculeNode:

    def __init__(self, smiles):
        self.smiles = smiles

        self.children = []

        self.image = None

        self.width = 0
        self.height = 0

        self.x = 0
        self.y = 0

        self.depth = 0

        self.subtree_height = 0

    @property
    def is_starting(self):
        return len(self.children) == 0


# ============================================================
# 3. 解析 MCTS 输出的 routes
# ============================================================

def parse_route(route_string):

    if not route_string or not route_string.strip():
        raise ValueError("Route string is empty.")

    reactions = {}

    reaction_list = route_string.strip().split("|")

    for reaction in reaction_list:

        reaction = reaction.strip()

        # 处理目标分子本身就是可购买原料的情况
        if ">>" not in reaction:
            if len(reaction_list) == 1:
                return MoleculeNode(reaction)

            raise ValueError(
                f"Invalid reaction format: {reaction}"
            )

        product, reactants = reaction.split(">>", 1)

        product = product.strip()

        reactant_list = [
            smi.strip()
            for smi in reactants.split(".")
            if smi.strip()
        ]

        if not product or not reactant_list:
            raise ValueError(
                f"Invalid reaction: {reaction}"
            )

        if product in reactions:
            if reactions[product] != reactant_list:
                raise ValueError(
                    f"Multiple routes found for: {product}"
                )

        reactions[product] = reactant_list

    # 第一条反应的产物是最终目标分子
    target_smiles = reaction_list[0].split(">>", 1)[0].strip()

    def build_tree(smiles, ancestors):

        if smiles in ancestors:
            raise ValueError(
                f"Circular route detected: {smiles}"
            )

        node = MoleculeNode(smiles)

        if smiles in reactions:

            for reactant in reactions[smiles]:

                child = build_tree(
                    reactant,
                    ancestors | {smiles}
                )

                node.children.append(child)

        return node

    return build_tree(target_smiles, set())


# ============================================================
# 4. 使用 RDKit 绘制分子结构
# ============================================================

def draw_molecule(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES: {smiles}"
        )

    # 生成二维坐标
    rdDepictor.Compute2DCoords(mol)

    # 根据分子的重原子数量调整绘图尺寸
    atom_num = mol.GetNumHeavyAtoms()

    draw_width = min(
        MAX_WIDTH,
        max(MIN_WIDTH, 100 + atom_num * 13)
    )

    draw_height = min(
        MAX_HEIGHT,
        max(MIN_HEIGHT, 75 + atom_num * 7)
    )

    # RDKit 绘图选项
    options = Draw.MolDrawOptions()

    options.bondLineWidth = 1.8 * SCALE
    options.padding = 0.06
    options.minFontSize = 10 * SCALE
    options.maxFontSize = 15 * SCALE

    # 生成分子结构图片
    image = Draw.MolToImage(
        mol,
        size=(
            draw_width * SCALE,
            draw_height * SCALE
        ),
        kekulize=True,
        wedgeBonds=True,
        options=options
    ).convert("RGB")

    # 自动裁剪分子周围多余的白色区域
    background = Image.new(
        "RGB",
        image.size,
        "white"
    )

    difference = ImageChops.difference(
        image,
        background
    )

    bbox = difference.getbbox()

    if bbox:
        image = image.crop(bbox)

    return image


# ============================================================
# 5. 计算每个节点的尺寸和子树高度
# ============================================================

def calculate_layout(node, level_widths, depth=0):

    node.depth = depth

    # 绘制当前分子
    node.image = draw_molecule(node.smiles)

    # 自适应节点宽度
    node.width = max(
        MIN_WIDTH,
        node.image.width / SCALE + 2 * PADDING
    )

    # 自适应节点高度
    node.height = max(
        MIN_HEIGHT,
        node.image.height / SCALE + 2 * PADDING
    )

    # 记录每一层最大的节点宽度
    level_widths[depth] = max(
        level_widths.get(depth, 0),
        node.width
    )

    # 叶子节点
    if node.is_starting:

        node.subtree_height = node.height

        return node.subtree_height

    # 递归计算所有反应物的子树高度
    children_height = 0

    for child in node.children:

        children_height += calculate_layout(
            child,
            level_widths,
            depth + 1
        )

    # 增加分支之间的间距
    children_height += (
        len(node.children) - 1
    ) * VERTICAL_GAP

    node.subtree_height = max(
        node.height,
        children_height
    )

    return node.subtree_height


# ============================================================
# 6. 计算每个分子的坐标
# ============================================================

def assign_positions(node, level_centers, top):

    # 水平坐标
    node.x = level_centers[node.depth]

    # 垂直坐标
    node.y = top + node.subtree_height / 2

    if node.is_starting:
        return

    total_children_height = sum(
        child.subtree_height
        for child in node.children
    )

    total_children_height += (
        len(node.children) - 1
    ) * VERTICAL_GAP

    current_top = (
        top
        + (node.subtree_height - total_children_height) / 2
    )

    for child in node.children:

        assign_positions(
            child,
            level_centers,
            current_top
        )

        current_top += (
            child.subtree_height + VERTICAL_GAP
        )

    # 使产物位于上下反应物中心之间
    if len(node.children) == 1:

        node.y = node.children[0].y

    else:

        node.y = (
            node.children[0].y
            + node.children[-1].y
        ) / 2

    # 保证边框位于自己的布局区域内
    node.y = max(
        top + node.height / 2,
        min(
            node.y,
            top + node.subtree_height - node.height / 2
        )
    )


# ============================================================
# 7. 绘制连接线和黑色反应节点
# ============================================================

def draw_connections(draw, node, level_widths):

    if node.is_starting:
        return

    # 当前产物左边框坐标
    product_left = node.x - node.width / 2

    # 将反应节点放在两列分子之间
    reaction_x = (
        node.x
        - level_widths[node.depth] / 2
        - HORIZONTAL_GAP / 2
    )

    reaction_y = node.y

    def draw_line(x1, y1, x2, y2):

        draw.line(
            [
                (round(x1 * SCALE), round(y1 * SCALE)),
                (round(x2 * SCALE), round(y2 * SCALE))
            ],
            fill=LINE_COLOR,
            width=LINE_WIDTH * SCALE
        )

    # 反应节点连接到产物
    draw_line(
        reaction_x,
        reaction_y,
        product_left,
        reaction_y
    )

    # 所有反应物连接到反应节点
    for child in node.children:

        child_right = child.x + child.width / 2

        # 水平连接线
        draw_line(
            child_right,
            child.y,
            reaction_x,
            child.y
        )

        # 垂直连接线
        draw_line(
            reaction_x,
            child.y,
            reaction_x,
            reaction_y
        )

        # 递归绘制后续连接线
        draw_connections(
            draw,
            child,
            level_widths
        )

    # 绘制黑色实心反应节点
    radius = REACTION_RADIUS * SCALE

    rx = round(reaction_x * SCALE)
    ry = round(reaction_y * SCALE)

    draw.ellipse(
        (
            rx - radius,
            ry - radius,
            rx + radius,
            ry + radius
        ),
        fill="#000000"
    )


# ============================================================
# 8. 绘制分子节点和圆角边框
# ============================================================

def draw_nodes(canvas, draw, node):

    x = round(node.x * SCALE)
    y = round(node.y * SCALE)

    width = round(node.width * SCALE)
    height = round(node.height * SCALE)

    left = x - width // 2
    top = y - height // 2

    right = left + width
    bottom = top + height

    # 叶子节点为绿色，其他节点为金黄色
    if node.is_starting:
        border_color = STARTING_COLOR
    else:
        border_color = PRODUCT_COLOR

    # 白底圆角矩形
    draw.rounded_rectangle(
        (left, top, right, bottom),
        radius=CORNER_RADIUS * SCALE,
        fill=BACKGROUND_COLOR,
        outline=border_color,
        width=BORDER_WIDTH * SCALE
    )

    # 分子结构居中
    image_x = x - node.image.width // 2
    image_y = y - node.image.height // 2

    canvas.paste(
        node.image,
        (image_x, image_y)
    )

    # 递归绘制所有反应物
    for child in node.children:

        draw_nodes(
            canvas,
            draw,
            child
        )


# ============================================================
# 9. 主绘图函数
# ============================================================

def visualize_route(
    result,
    output_path="results/synthesis_route.png"
):

    if result is None:
        print("No synthesis route found.")
        return None

    if not result.get("succ", False):
        print("Synthesis planning failed.")
        return None

    route_string = result.get("routes")

    if not route_string:
        raise ValueError("Missing routes in result.")

    # 解析反应路线
    root = parse_route(route_string)

    # 计算布局
    level_widths = {}

    calculate_layout(
        root,
        level_widths
    )

    max_depth = max(level_widths.keys())

    # 计算图片总宽度
    canvas_width = (
        sum(level_widths.values())
        + max_depth * HORIZONTAL_GAP
        + 2 * MARGIN
    )

    # 计算图片总高度
    canvas_height = (
        root.subtree_height
        + 2 * MARGIN
    )

    # 从右向左分配各层的位置
    level_centers = {}

    current_right = canvas_width - MARGIN

    for depth in range(max_depth + 1):

        level_centers[depth] = (
            current_right - level_widths[depth] / 2
        )

        current_right -= (
            level_widths[depth]
            + HORIZONTAL_GAP
        )

    # 计算所有节点坐标
    assign_positions(
        root,
        level_centers,
        MARGIN
    )

    # 创建高清白色画布
    canvas = Image.new(
        "RGB",
        (
            round(canvas_width * SCALE),
            round(canvas_height * SCALE)
        ),
        BACKGROUND_COLOR
    )

    draw = ImageDraw.Draw(canvas)

    # 先画连接线
    draw_connections(
        draw,
        root,
        level_widths
    )

    # 再画分子和边框
    draw_nodes(
        canvas,
        draw,
        root
    )

    # 创建输出目录
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存高清 PNG
    canvas.save(
        output_path,
        format="PNG",
        dpi=(300, 300)
    )

    print("=" * 55)
    print("Synthesis route visualization completed.")
    print(f"Reaction steps: {result.get('route_len', 'Unknown')}")
    print(f"Maximum depth: {max_depth}")
    print(f"Image size: {canvas.width} x {canvas.height}")
    print(f"Saved to: {output_path.resolve()}")
    print("=" * 55)

    return canvas

if __name__ == "__main__":

    result = {
        "succ": True,
        "route_len": 15,
        "routes": (
            "O=C1C2CC2C(=O)N1C1=CN=C(N[C@H]2CC[C@H](NC3=NC=C(OC(F)F)C=N3)C2)C=C1"
            ">>FC(F)Oc1cnc(Cl)nc1.N[C@H]1CC[C@H](Nc2ccc(N3C(=O)C4CC4C3=O)cn2)C1"
            "|FC(F)Oc1cnc(Cl)nc1>>FC(F)Cl.Oc1cnc(Cl)nc1"
            "|N[C@H]1CC[C@H](Nc2ccc(N3C(=O)C4CC4C3=O)cn2)C1"
            ">>O=C1C2CC2C(=O)N1c1ccc(F)nc1.N[C@H]1CC[C@H](N)C1"
            "|FC(F)Cl>>CC(C)(C)OC(=O)C(F)(F)Cl"
            "|Oc1cnc(Cl)nc1>>COc1cnc(Cl)nc1"
            "|O=C1C2CC2C(=O)N1c1ccc(F)nc1>>O=C1OC(=O)C2CC12.Nc1ccc(F)nc1"
            "|N[C@H]1CC[C@H](N)C1>>N[C@H]1CC[C@H](NC(=O)OCC2c3ccccc3-c3ccccc32)C1"
            "|COc1cnc(Cl)nc1>>Clc1ncc(Br)cn1.C[O-]"
            "|N[C@H]1CC[C@H](NC(=O)OCC2c3ccccc3-c3ccccc32)C1"
            ">>O=C(Cl)OCC1c2ccccc2-c2ccccc21.N[C@H]1CC[C@H]([NH3+])C1"
            "|N[C@H]1CC[C@H]([NH3+])C1"
            ">>CC(C)(C)OC(=O)N[C@H]1CC[C@H]([NH3+])C1"
            "|CC(C)(C)OC(=O)N[C@H]1CC[C@H]([NH3+])C1"
            ">>CC(C)(C)OC(=O)N[C@H]1CC[C@H](NC(=O)OC(C)(C)C)C1"
            "|CC(C)(C)OC(=O)N[C@H]1CC[C@H](NC(=O)OC(C)(C)C)C1"
            ">>CC(C)(C)OC(=O)N[C@H]1CC[C@H](N(C(=O)OCc2ccccc2)C(=O)OC(C)(C)C)C1"
            "|CC(C)(C)OC(=O)N[C@H]1CC[C@H](N(C(=O)OCc2ccccc2)C(=O)OC(C)(C)C)C1"
            ">>CC(C)(C)OC(=O)N[C@H]1CC[C@H](O)C1.CC(C)(C)OC(=O)NC(=O)OCc1ccccc1"
            "|CC(C)(C)OC(=O)N[C@H]1CC[C@H](O)C1"
            ">>O.CC(C)(C)OC(=O)NC1CC=CC1"
            "|CC(C)(C)OC(=O)NC(=O)OCc1ccccc1"
            ">>NC(=O)OCc1ccccc1.CC(C)(C)OC(=O)OC(=O)OC(C)(C)C"
        )
    }

    visualize_route(
        result,
        output_path="synthesis_route_Comp1.png.png"
    )