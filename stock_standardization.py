import pickle
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger


# ============================================================
# 1. 文件路径
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "MCTS" / "dataset"

INPUT_FILE = DATA_DIR / "origin_dict.csv"

OUTPUT_FILE = DATA_DIR / "origin_dict_canonical.pkl"

OUTPUT_CSV = DATA_DIR / "origin_dict_canonical.csv"

INVALID_FILE = DATA_DIR / "invalid_smiles.csv"


# ============================================================
# 2. SMILES 标准化
# ============================================================

def canonicalize_smiles(smiles):

    if not isinstance(smiles, str):
        return None

    smiles = smiles.strip()

    if not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        # 清除原子映射编号
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

        # 标准化并保留立体化学信息
        canonical_smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
            kekuleSmiles=False
        )

        return canonical_smiles or None

    except (ValueError, RuntimeError):
        return None


# ============================================================
# 3. 原料库标准化
# ============================================================

def standardize_stock():

    print("=" * 70)
    print("Loading original building blocks...")
    print("=" * 70)

    df = pd.read_csv(
        INPUT_FILE,
        usecols=["mol"],
        dtype=str,
        keep_default_na=False
    )

    original_count = len(df)

    original_unique = df["mol"].nunique()

    canonical_stock = set()

    invalid_smiles = []

    changed_count = 0
    valid_count = 0

    print(f"Original records: {original_count:,}")
    print(f"Original unique SMILES: {original_unique:,}")

    for smiles in tqdm(
        df["mol"],
        total=original_count,
        desc="Canonicalizing SMILES"
    ):

        canonical = canonicalize_smiles(smiles)

        if canonical is None:

            invalid_smiles.append(smiles)
            continue

        valid_count += 1

        if canonical != smiles:
            changed_count += 1

        canonical_stock.add(canonical)

    if not canonical_stock:
        raise ValueError("No valid building blocks found.")

    # 保存标准化原料库
    with open(OUTPUT_FILE, "wb") as f:

        pickle.dump(
            canonical_stock,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    # 保存标准化后的 CSV 文件
    pd.DataFrame({
        "mol": sorted(canonical_stock)
    }).to_csv(
        OUTPUT_CSV,
        index=False
    )

    # 保存无效 SMILES
    pd.DataFrame({
        "invalid_smiles": invalid_smiles
    }).to_csv(
        INVALID_FILE,
        index=False
    )

    # 标准化统计
    print("\n" + "=" * 70)
    print("Stock standardization completed")
    print("=" * 70)

    print(f"Original records       : {original_count:,}")

    print(f"Original unique SMILES : {original_unique:,}")

    print(f"Valid records          : {valid_count:,}")

    print(f"Invalid records        : {len(invalid_smiles):,}")

    print(f"Changed SMILES         : {changed_count:,}")

    print(f"Canonical unique stock : {len(canonical_stock):,}")

    print(
        f"Duplicate valid records: "
        f"{valid_count - len(canonical_stock):,}"
    )

    print(
        f"Valid rate             : "
        f"{valid_count / original_count * 100:.2f}%"
    )

    print(
        f"SMILES change rate     : "
        f"{changed_count / original_count * 100:.2f}%"
    )

    print("=" * 70)

    print(f"PKL saved to: {OUTPUT_FILE}")
    print(f"CSV saved to: {OUTPUT_CSV}")

    return canonical_stock


# ============================================================
# 4. 自动检查 MCTS 预测路线中的原料覆盖率
# ============================================================

def check_route_coverage(
    result,
    output_path="results/route_stock_coverage.csv"
):

    if not result or not result.get("succ"):
        print("No successful route.")
        return None

    # 加载原始原料库
    raw_stock = set(
        pd.read_csv(
            INPUT_FILE,
            usecols=["mol"],
            dtype=str,
            keep_default_na=False
        )["mol"]
    )

    # 加载标准化原料库
    with open(OUTPUT_FILE, "rb") as f:
        canonical_stock = pickle.load(f)

    # 自动解析 MCTS 输出
    route = result["routes"]

    reactions = route.split("|")

    products = set()
    reactants = set()

    target = reactions[0].split(">>")[0]

    for reaction in reactions:

        if ">>" not in reaction:
            continue

        product, precursors = reaction.split(">>", 1)

        products.add(product)

        for smi in precursors.split("."):

            if smi:
                reactants.add(smi)

    # 自动提取整条路线的所有分子
    all_molecules = products | reactants | {target}

    records = []

    for smiles in sorted(all_molecules):

        canonical = canonicalize_smiles(smiles)

        original_match = smiles in raw_stock

        canonical_match = (
            canonical is not None
            and canonical in canonical_stock
        )

        # 分子类型
        if smiles == target:

            molecule_type = "Target"

        elif smiles in products:

            molecule_type = "Intermediate"

        else:

            molecule_type = "Starting material"

        # 匹配状态
        if canonical is None:

            status = "Invalid SMILES"

        elif original_match:

            status = "Original match"

        elif canonical_match:

            status = "Recovered by canonicalization"

        else:

            status = "Not found"

        records.append({

            "SMILES": smiles,

            "Canonical_SMILES": canonical,

            "Type": molecule_type,

            "Original_match": original_match,

            "Canonical_match": canonical_match,

            "Status": status,

            "Potential_shortcut": (
                molecule_type == "Intermediate"
                and canonical_match
            )
        })

    report = pd.DataFrame(records)

    # 保存覆盖率检查报告
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 排除最终目标分子，统计路线覆盖率
    molecules = report[
        report["Type"] != "Target"
    ]

    intermediates = report[
        report["Type"] == "Intermediate"
    ]

    shortcuts = report[
        report["Potential_shortcut"]
    ]

    recovered = report[
        report["Status"] == "Recovered by canonicalization"
    ]

    print("\n" + "=" * 70)
    print("MCTS route coverage analysis")
    print("=" * 70)

    print(f"Reaction steps       : {result['route_len']}")

    print(f"Unique molecules     : {len(report)}")

    print(f"Intermediates        : {len(intermediates)}")

    print(f"Recovered molecules  : {len(recovered)}")

    print(f"Potential shortcuts  : {len(shortcuts)}")

    if len(molecules) > 0:

        original_rate = (
            molecules["Original_match"].mean() * 100
        )

        canonical_rate = (
            molecules["Canonical_match"].mean() * 100
        )

        print(f"Original coverage    : {original_rate:.2f}%")

        print(f"Canonical coverage   : {canonical_rate:.2f}%")

        print(
            f"Coverage improvement : "
            f"{canonical_rate - original_rate:.2f} percentage points"
        )

    if not shortcuts.empty:

        print("\nPotentially purchasable intermediates:")

        print(
            shortcuts[
                [
                    "SMILES",
                    "Canonical_SMILES",
                    "Status"
                ]
            ].to_string(index=False)
        )

    print("=" * 70)

    print(f"Report saved to: {output_path}")

    return report


# ============================================================
# 5. 主程序
# ============================================================

if __name__ == "__main__":

    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")

    standardize_stock()