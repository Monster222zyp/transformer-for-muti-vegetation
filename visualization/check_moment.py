"""用相同的实测总阻力验算三种逐株分配的顺流力矩，输出逐样本结果与散点图。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset.jsonl"
FULL = ROOT.parent / "ablation_with_physical_baselines/sample__rope_on__relative_value_on/artifacts/cv_plant_coefficients.csv"
OUTPUT = ROOT / "output/moment_check"
REPLAY = OUTPUT / "replay/trial_13_seed_20261028"
SPACING = 0.075
ORIGIN_Y = 0.0
TZ_SIGN = 1
TZ_SCALE = 1.0
MIN_TZ = 0.0
METHODS = ("equal", "isolated", "network")
METHOD_LABELS = ("均分", "孤立单株比例", "网络逐株比例")
GROUP_LABELS = {"full": "消融完整模型", "tuned": "最佳超参数重训"}
FONT = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
DPI = 160


def read_csv(path):
    """path 为逐株或逐样本 CSV，兼容带签名的 UTF-8 文件。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    """path 为输出路径；rows 为结构相同、非空的字典行。"""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(samples, sources, args):
    """samples 是按编号索引的实测记录；sources 每项包含逐株表、总力表及折号。"""
    results = []
    for plant_rows, totals, fold in sources:
        # 用样本编号和株编号配对，而不依赖两个输入文件的行序。
        groups = defaultdict(list)
        for row in plant_rows:
            groups[row["sample_id"]].append(row)
        if set(groups) != {row["sample_id"] for row in totals}:
            raise ValueError("逐株与总力记录的样本编号不匹配")
        for total in totals:
            key = total["sample_id"]
            sample = samples[key]
            measurements = sample["measurements"]
            plants = sorted(sample["plants"], key=lambda row: row["plant_index"])
            rows = sorted(groups[key], key=lambda row: int(row["plant_index"]))
            for plant, row in zip(plants, rows, strict=True):
                if (plant["plant_index"] != int(row["plant_index"]) or
                    not np.allclose([plant["x"], plant["y"]], [float(row["x"]), float(row["y"])]) or
                    row.get("fold") != total.get("fold")):
                    raise ValueError(f"{key} 的株序、坐标或折号不匹配")
            # 核实导出的单株受力之和与模型总力，以及传感器标签与训练数据的一致性。
            weights = [np.ones(len(rows))] + [np.array([float(row[col]) for row in rows])
                       for col in ("single_drag", "predicted_plant_drag")]
            drag = measurements["FX_0"]
            if not np.allclose([drag, weights[1].sum(), weights[2].sum()],
                               [float(total[col]) for col in ("raw_target_drag", "isolated_drag", "predicted_drag")],
                               rtol=1e-5, atol=1e-6):
                raise ValueError(f"{key} 的总力未对齐")
            # 将网格坐标转换成相对传感器中心的米数；TZ_SIGN/TZ_SCALE 仅用于实测轴和单位校准。
            arm = np.array([plant["y"] * args.spacing - args.origin_y for plant in plants])
            target = measurements["TZ"] * args.tz_scale * args.tz_sign
            if not np.isfinite(target):
                raise ValueError(f"{key} 的 TZ 无效")
            record = dict(sample_id=key, fold=total.get("fold", fold), FX_0=drag, target_TZ=target)
            for method, weight in zip(METHODS, weights):
                if not np.isfinite(weight).all() or weight.min() < 0 or weight.sum() <= 0:
                    raise ValueError(f"{key} 的 {method} 分配权重无效")
                force = drag * weight / weight.sum()
                record[method] = float(-arm @ force)
            results.append(record)
    if len(results) != len(samples) or {row["sample_id"] for row in results} != set(samples):
        raise ValueError("折外样本未恰好各覆盖一次")
    return sorted(results, key=lambda row: row["sample_id"])


def main():
    """命令行可指定两组来源、输出位置、实测单位换算及传感器坐标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("data", DATA), ("full", FULL), ("replay", REPLAY), ("output", OUTPUT)]:
        parser.add_argument("--" + name, type=Path, default=default)
    parser.add_argument("--spacing", type=float, default=SPACING, help="相邻网格中心距离，单位米")
    parser.add_argument("--origin-y", type=float, default=ORIGIN_Y, help="力矩原点相对网格中心沿 y 轴的偏移，单位米")
    parser.add_argument("--tz-scale", type=float, default=TZ_SCALE, help="传感器读数乘此正数得到 N·m")
    parser.add_argument("--tz-sign", type=int, choices=(-1, 1), default=TZ_SIGN, help="传感器 TZ 到计算坐标正方向的符号")
    parser.add_argument("--min-tz", type=float, default=MIN_TZ, help="仅当实测力矩绝对值大于此阈值时计入 MAPE，单位 N·m")
    args = parser.parse_args()
    if args.spacing <= 0 or args.tz_scale <= 0 or args.min_tz < 0:
        parser.error("距离与换算系数须为正，误差阈值不能为负")
    args.output.mkdir(parents=True, exist_ok=True)
    samples = {row["sample_id"]: row for row in map(json.loads, args.data.read_text(encoding="utf-8-sig").splitlines())}
    # 第一组直接读折外汇总，第二组读最佳参数重放的各折测试集。
    sources = {"full": [(read_csv(args.full), read_csv(args.full.with_name("cv_predictions.csv")), None)],
               "tuned": [(read_csv(path / "plants.csv"), read_csv(path / "predictions.csv"), path.name)
                         for path in sorted(args.replay.glob("fold_*"))]}
    results = {group: evaluate(samples, source, args) for group, source in sources.items()}

    # 六图共用坐标范围与等比例轴，虚线表示目标与预测完全一致。
    plt.rcParams["font.sans-serif"] = FONT
    plt.rcParams["axes.unicode_minus"] = False
    limit = max(abs(row[col]) for rows in results.values() for row in rows for col in ("target_TZ", *METHODS)) * 1.05
    gallery, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    summary = []
    for index, (group, rows) in enumerate(results.items()):
        write_csv(args.output / f"{group}_samples.csv", rows)
        target = np.array([row["target_TZ"] for row in rows])
        valid = abs(target) > args.min_tz
        if not valid.any():
            raise ValueError("没有可计算百分比误差的样本")
        for column, (method, label) in enumerate(zip(METHODS, METHOD_LABELS)):
            predicted = np.array([row[method] for row in rows])
            # 分母取绝对值，避免正负抵消；默认仅剔除严格等于零的分母，不裁剪近零值。
            ape = 100 * abs(predicted[valid] - target[valid]) / abs(target[valid])
            summary.append(dict(group=group, method=method, n=len(target), valid=int(valid.sum()),
                                MAPE_percent=ape.mean(), MAE_Nm=abs(predicted-target).mean(), median_APE_percent=np.median(ape)))
            single, panel = plt.subplots(figsize=(5, 5), constrained_layout=True)
            for axis in (panel, axes[index, column]):
                axis.plot([-limit, limit], [-limit, limit], "--", color="gray", linewidth=1)
                axis.scatter(target, predicted, s=13, alpha=0.55, linewidths=0)
                axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="实测 TZ（假定 N·m）",
                         ylabel="顺流阻力贡献（N·m）", title=f"{GROUP_LABELS[group]} · {label}\nMAPE = {ape.mean():.2f}%")
            single.savefig(args.output / f"{group}_{method}.png", dpi=DPI)
            plt.close(single)
    gallery.savefig(args.output / "six_moments.png", dpi=DPI)
    plt.close(gallery)
    write_csv(args.output / "summary.csv", summary)
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    for row in summary:
        print(row["group"], row["method"], f"{row['MAPE_percent']:.2f}%")


if __name__ == "__main__":
    main()
