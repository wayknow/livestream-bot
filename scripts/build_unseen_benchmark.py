#!/usr/bin/env python3
"""Build a frozen, product-disjoint benchmark for generalization checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline import parse_prompt_facts  # noqa: E402


SCENES = ["开场暖场", "逼单成交", "痛点切入", "成分科普", "对比种草", "场景种草"]
VARIANTS = [
    "none",
    "price",
    "stock",
    "promo",
    "none",
    "price",
    "price_stock",
    "stock",
    "price_promo",
    "none",
]
DURATIONS = ["30秒", "1分钟", "2分钟"]

PRODUCTS = [
    {"name": "唇釉", "category": "美妆", "audience": "化妆党", "selling_points": ["丝绒质地", "显色持久", "不拔干"], "price": 79, "original_price": 159, "stock": 60, "stock_unit": "支", "promotion": "限时优惠"},
    {"name": "洗发水", "category": "美妆", "audience": "油头姐妹", "selling_points": ["控油配方", "蓬松清爽", "温和清洁"], "price": 59, "original_price": 119, "stock": 80, "stock_unit": "瓶", "promotion": "买2送1"},
    {"name": "护发精油", "category": "美妆", "audience": "烫染党", "selling_points": ["修护毛躁", "清爽不油", "持久留香"], "price": 69, "original_price": 129, "stock": 40, "stock_unit": "瓶", "promotion": "限时优惠"},
    {"name": "洁面巾", "category": "美妆", "audience": "敏感肌", "selling_points": ["一次性使用", "柔软亲肤", "干湿两用"], "price": 29.9, "original_price": 59.9, "stock": 100, "stock_unit": "包", "promotion": "买2送1"},
    {"name": "眼线笔", "category": "美妆", "audience": "化妆新手", "selling_points": ["防水防汗", "极细笔头", "不易晕染"], "price": 49, "original_price": 99, "stock": 50, "stock_unit": "支", "promotion": "限时半价"},

    {"name": "游戏手柄", "category": "数码", "audience": "游戏党", "selling_points": ["无线连接", "低延迟", "续航20小时"], "price": 199, "original_price": 299, "stock": 30, "stock_unit": "个", "promotion": "限时优惠"},
    {"name": "智能门锁", "category": "数码", "audience": "上班族", "selling_points": ["指纹解锁", "密码开锁", "防撬报警"], "price": 699, "original_price": 999, "stock": 20, "stock_unit": "套", "promotion": "限时优惠"},
    {"name": "行车记录仪", "category": "数码", "audience": "车主", "selling_points": ["2K画质", "夜视清晰", "循环录制"], "price": 399, "original_price": 599, "stock": 25, "stock_unit": "台", "promotion": "买2送1"},
    {"name": "迷你投影仪", "category": "数码", "audience": "租房党", "selling_points": ["自动对焦", "1080P画质", "无线投屏"], "price": 899, "original_price": 1299, "stock": 15, "stock_unit": "台", "promotion": "限时优惠"},
    {"name": "无线充电器", "category": "数码", "audience": "通勤党", "selling_points": ["15W快充", "磁吸固定", "轻薄便携"], "price": 99, "original_price": 169, "stock": 60, "stock_unit": "个", "promotion": "买2送1"},

    {"name": "蜂蜜", "category": "食品", "audience": "养生党", "selling_points": ["天然成熟蜜", "口感清甜", "玻璃瓶装"], "price": 59, "original_price": 99, "stock": 80, "stock_unit": "瓶", "promotion": "限时优惠"},
    {"name": "红豆薏米茶", "category": "食品", "audience": "上班族", "selling_points": ["独立茶包", "谷物清香", "冷泡热泡都方便"], "price": 39, "original_price": 69, "stock": 100, "stock_unit": "盒", "promotion": "买2送1"},
    {"name": "黑巧克力", "category": "食品", "audience": "控糖党", "selling_points": ["85%可可", "微苦回甘", "独立包装"], "price": 49, "original_price": 89, "stock": 70, "stock_unit": "盒", "promotion": "限时优惠"},
    {"name": "海苔脆", "category": "食品", "audience": "追剧党", "selling_points": ["酥脆不油", "独立小包", "原味鲜香"], "price": 29.9, "original_price": 49.9, "stock": 120, "stock_unit": "袋", "promotion": "买2送1"},
    {"name": "山药粉", "category": "食品", "audience": "早餐党", "selling_points": ["细腻易冲", "谷物清香", "独立小袋"], "price": 69, "original_price": 119, "stock": 60, "stock_unit": "盒", "promotion": "限时半价"},

    {"name": "床品四件套", "category": "家居", "audience": "租房党", "selling_points": ["全棉面料", "亲肤透气", "多色可选"], "price": 199, "original_price": 399, "stock": 30, "stock_unit": "套", "promotion": "限时优惠"},
    {"name": "电热水壶", "category": "家居", "audience": "上班族", "selling_points": ["1.7L容量", "快速烧水", "自动断电"], "price": 129, "original_price": 199, "stock": 45, "stock_unit": "个", "promotion": "买2送1"},
    {"name": "空气炸锅", "category": "家居", "audience": "厨房新手", "selling_points": ["5L容量", "可视窗口", "不粘炸篮"], "price": 299, "original_price": 499, "stock": 20, "stock_unit": "台", "promotion": "限时半价"},
    {"name": "置物架", "category": "家居", "audience": "小户型", "selling_points": ["免打孔安装", "承重20kg", "多层收纳"], "price": 89, "original_price": 159, "stock": 50, "stock_unit": "个", "promotion": "限时优惠"},
    {"name": "除螨仪", "category": "家居", "audience": "养宠家庭", "selling_points": ["强吸力", "拍打功能", "可水洗滤网"], "price": 399, "original_price": 699, "stock": 18, "stock_unit": "台", "promotion": "买2送1"},

    {"name": "冲锋衣", "category": "服饰", "audience": "户外党", "selling_points": ["防风防水", "透气面料", "可拆帽"], "price": 299, "original_price": 599, "stock": 40, "stock_unit": "件", "promotion": "限时优惠"},
    {"name": "阔腿裤", "category": "服饰", "audience": "通勤党", "selling_points": ["高腰显瘦", "垂感面料", "多色可选"], "price": 129, "original_price": 229, "stock": 70, "stock_unit": "条", "promotion": "买2送1"},
    {"name": "拖鞋", "category": "服饰", "audience": "居家党", "selling_points": ["防滑鞋底", "软弹脚感", "速干材质"], "price": 39, "original_price": 69, "stock": 100, "stock_unit": "双", "promotion": "限时优惠"},
    {"name": "羊绒围巾", "category": "服饰", "audience": "通勤党", "selling_points": ["柔软亲肤", "保暖轻盈", "经典配色"], "price": 199, "original_price": 399, "stock": 25, "stock_unit": "条", "promotion": "限时半价"},
    {"name": "运动内衣", "category": "服饰", "audience": "运动女生", "selling_points": ["高支撑", "透气速干", "可调节肩带"], "price": 99, "original_price": 169, "stock": 60, "stock_unit": "件", "promotion": "买2送1"},

    {"name": "儿童餐椅", "category": "母婴", "audience": "宝妈", "selling_points": ["可调节高度", "防倾倒设计", "易清洁餐盘"], "price": 399, "original_price": 699, "stock": 20, "stock_unit": "台", "promotion": "限时优惠"},
    {"name": "婴儿背带", "category": "母婴", "audience": "新手爸妈", "selling_points": ["透气网面", "多姿势背法", "减负肩带"], "price": 199, "original_price": 329, "stock": 30, "stock_unit": "个", "promotion": "限时优惠"},
    {"name": "安全座椅", "category": "母婴", "audience": "有车家庭", "selling_points": ["360度旋转", "五点式卡扣", "侧翼防护"], "price": 1299, "original_price": 1999, "stock": 12, "stock_unit": "台", "promotion": "买2送1"},
    {"name": "宝宝洗衣液", "category": "母婴", "audience": "宝妈", "selling_points": ["温和配方", "易漂洗", "清新无残留"], "price": 49, "original_price": 89, "stock": 80, "stock_unit": "瓶", "promotion": "限时半价"},
    {"name": "儿童雨衣", "category": "母婴", "audience": "宝妈", "selling_points": ["防水面料", "反光条", "可收纳帽"], "price": 59, "original_price": 99, "stock": 50, "stock_unit": "件", "promotion": "限时优惠"},

    {"name": "跑步鞋", "category": "运动户外", "audience": "跑步党", "selling_points": ["缓震鞋底", "透气网面", "轻量设计"], "price": 299, "original_price": 499, "stock": 40, "stock_unit": "双", "promotion": "限时优惠"},
    {"name": "跳绳", "category": "运动户外", "audience": "健身党", "selling_points": ["钢丝绳", "可调长度", "防滑手柄"], "price": 39, "original_price": 69, "stock": 100, "stock_unit": "条", "promotion": "买2送1"},
    {"name": "登山杖", "category": "运动户外", "audience": "徒步党", "selling_points": ["铝合金材质", "可伸缩", "防滑握把"], "price": 89, "original_price": 159, "stock": 35, "stock_unit": "套", "promotion": "限时半价"},
    {"name": "露营灯", "category": "运动户外", "audience": "露营党", "selling_points": ["三档亮度", "充电款", "防水设计"], "price": 79, "original_price": 129, "stock": 60, "stock_unit": "个", "promotion": "买2送1"},
    {"name": "速干T恤", "category": "运动户外", "audience": "健身党", "selling_points": ["吸湿速干", "透气面料", "轻量贴身"], "price": 69, "original_price": 119, "stock": 80, "stock_unit": "件", "promotion": "限时优惠"},

    {"name": "猫砂盆", "category": "宠物", "audience": "养猫家庭", "selling_points": ["全封闭设计", "防带砂", "易拆卸清洗"], "price": 129, "original_price": 229, "stock": 30, "stock_unit": "个", "promotion": "限时优惠"},
    {"name": "宠物饮水机", "category": "宠物", "audience": "养宠家庭", "selling_points": ["循环过滤", "静音水泵", "2L容量"], "price": 159, "original_price": 259, "stock": 25, "stock_unit": "台", "promotion": "买2送1"},
    {"name": "猫抓板", "category": "宠物", "audience": "养猫家庭", "selling_points": ["瓦楞纸材质", "耐磨耐抓", "可双面使用"], "price": 39, "original_price": 69, "stock": 100, "stock_unit": "个", "promotion": "买2送1"},
    {"name": "狗粮", "category": "宠物", "audience": "养狗家庭", "selling_points": ["鸡肉配方", "颗粒适中", "密封包装"], "price": 199, "original_price": 299, "stock": 40, "stock_unit": "袋", "promotion": "限时优惠"},
    {"name": "宠物梳子", "category": "宠物", "audience": "养宠家庭", "selling_points": ["一键退毛", "圆头梳齿", "防滑手柄"], "price": 49, "original_price": 79, "stock": 70, "stock_unit": "个", "promotion": "买2送1"},
]


def build_prompt(product: Dict, variant: str, duration: str, audience: str | None) -> str:
    parts = [f"产品：{product['name']}", f"卖点：{'、'.join(product['selling_points'])}", f"时长：{duration}"]
    if audience:
        parts.append(f"目标人群：{audience}")
    if variant in {"price", "price_stock", "price_promo"}:
        parts.append(f"价格：{product['price']:g}元")
        parts.append(f"原价：{product['original_price']:g}元")
    if variant in {"stock", "price_stock"}:
        parts.append(f"最后{product['stock']}{product['stock_unit']}")
    if variant in {"promo", "price_promo"}:
        parts.append(product["promotion"])
    return "；".join(parts)


def _product_sets() -> Tuple[set[str], set[str]]:
    with open(ROOT / "data" / "sft_v4" / "metadata.json", encoding="utf-8") as handle:
        metadata = json.load(handle)
    sft_products = set(metadata["train_products"]) | set(metadata["valid_products"])
    benchmark_products = set()
    with open(ROOT / "data" / "benchmark_prompts.jsonl", encoding="utf-8") as handle:
        for line in handle:
            benchmark_products.add(json.loads(line)["facts"]["product"])
    return sft_products, benchmark_products


def build_rows() -> List[Dict]:
    names = [product["name"] for product in PRODUCTS]
    if len(names) != len(set(names)):
        raise SystemExit("unseen benchmark contains duplicate products")
    sft_products, old_benchmark_products = _product_sets()
    overlap = sorted(set(names) & (sft_products | old_benchmark_products))
    if overlap:
        raise SystemExit(f"unseen benchmark overlaps existing products: {overlap}")

    rows = []
    for index, product in enumerate(PRODUCTS):
        variant = VARIANTS[index % len(VARIANTS)]
        scene = SCENES[index % len(SCENES)]
        duration = DURATIONS[index % len(DURATIONS)]
        audience = product["audience"] if index % 3 != 0 else None
        prompt = build_prompt(product, variant, duration, audience)
        facts = {key: value for key, value in parse_prompt_facts(prompt).items() if not key.startswith("_")}
        rows.append({
            "id": f"U{index + 1:03d}",
            "category": product["category"],
            "scene": scene,
            "prompt": prompt,
            "facts": facts,
            "variant": variant,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/benchmark_unseen_prompts.jsonl")
    parser.add_argument("--metadata", default="data/benchmark_unseen_metadata.json")
    parser.add_argument("--force", action="store_true", help="overwrite an already frozen benchmark")
    args = parser.parse_args()

    out_path = ROOT / args.out
    metadata_path = ROOT / args.metadata
    if out_path.exists() and not args.force:
        raise SystemExit(f"benchmark already frozen: {out_path}; use --force only for a deliberate new version")

    rows = build_rows()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    sft_products, old_benchmark_products = _product_sets()
    names = {row["facts"]["product"] for row in rows}
    metadata = {
        "version": "unseen-v1",
        "frozen": True,
        "frozen_at": date.today().isoformat(),
        "sha256": digest,
        "prompt_count": len(rows),
        "product_count": len(names),
        "category_counts": dict(Counter(row["category"] for row in rows)),
        "scene_counts": dict(Counter(row["scene"] for row in rows)),
        "variant_counts": dict(Counter(row["variant"] for row in rows)),
        "sft_product_overlap": sorted(names & sft_products),
        "legacy_benchmark_overlap": sorted(names & old_benchmark_products),
        "split": "product-disjoint from SFT-v4 train/valid and legacy benchmark",
    }
    if metadata["sft_product_overlap"] or metadata["legacy_benchmark_overlap"]:
        raise SystemExit("unseen benchmark overlap check failed")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
