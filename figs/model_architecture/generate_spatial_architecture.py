"""基于最终简洁版绘制 Spatial Transformer 专题架构图，移除单株物理支路。"""
from pathlib import Path
import argparse
import importlib.util
import json
import zipfile
import re
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

# 导出参数集中配置；复用已有矢量绘制工具，不依赖项目训练环境。
DEFAULT_SOURCE = Path(__file__).with_name("generate_figures.py")
DEFAULT_OUTPUT = DEFAULT_SOURCE.parents[2] / "论文初稿" / "模型架构主图" / "Spatial_Transformer架构图"
DEFAULT_STEM = "Spatial_Transformer_Architecture"
DEFAULT_SIZE = (2200, 702)
# 绘图沿用原稿坐标，裁去标题区并将边缘紧贴实际内容。
VIEW_LEFT = 16
VIEW_TOP = 129
# 各层级共用画布字号，节点宽度随内容安排，禁止对单个词自动缩放。
SIZE_FRAME = 34
SIZE_MODULE = 28
SIZE_MATH = 25
SIZE_BODY = 22
SIZE_LEGEND = 22
DEFAULT_PDF_WIDTH = 300
DEFAULT_SCALE = 1
LAYER_OFFSETS = (24, 16, 8, 0)
# 描边保留原色相，缩减 RGB 亮度；箭头尖端使用与线身相同的深色。
LINE_BRIGHTNESS = 0.70
TEXT_BRIGHTNESS = 0.72  # 加深浅底上的文字与数学符号，蓝底叠层角标使用白字。
# 论文使用 LaTeX 数学排版，公式沿用 Computer Modern，说明文字沿用 Arial。
MATH_STYLE = {"mathtext.fontset": "cm", "font.family": "Arial", "pdf.fonttype": 42}
RENDER_DPI = 186.2666666667  # 300 mm 宽对应 2200 个画布单位。
spec = importlib.util.spec_from_file_location("base", DEFAULT_SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class ArticleScene(base.Scene):
    """保留图中文字的锚点，由数学排版器测量含分式、上下标和粗体向量的标签。"""

    def node(self, box, title, detail, color="blue"):
        """以统一字号排两行，公式与说明分别采用数学和正文字号。"""
        x, y, width, height = box
        self.rect(x, y, width, height, color + "_light", None)
        self.rect(x, y + 14, 4, height - 28, color, None, 2)
        self.text(x + width / 2, y + height * .38, title, SIZE_MODULE, color, True, "middle", width - 12)
        detail_size = SIZE_MATH if detail.startswith("$") else SIZE_BODY
        self.text(x + width / 2, y + height * .80, detail, detail_size, "muted", anchor="middle", maxw=width - 12)

    def text(self, x, y, label, size=24, color="ink", bold=False, anchor="start", maxw=None):
        # 保存原始坐标，避免旧排版器将 LaTeX 控制词当作可见文字测量。
        self.items.append(("text", dict(x=x, y=y, label=label, size=size, color=self.color(color),
                                        bold=bold, anchor=anchor, maxw=maxw)))


def create():
    """保留编码器与系数头作为边界，将主要篇幅用于层内空间注意力。"""
    s = ArticleScene(*DEFAULT_SIZE, "Spatial Transformer architecture")
    # 每株的角度与抗弯刚度先转换为三个特征，再由 Plant encoder 编码。
    s.text(190, 410, r"$\sin\theta_i,\quad\cos\theta_i,\quad\ln\frac{EI_i}{EI_{\rm ref}}$", SIZE_MATH, "ink", anchor="middle", maxw=330)
    s.arrow([(190, 428), (190, 448)], "blue", head=8)
    # 分别定位两行基线，给标题的下标和输出向量的上标预留间距。
    s.rect(40, 456, 300, 112, "blue_light", None)
    s.rect(40, 470, 4, 84, "blue", None, 2)
    s.text(190, 499, r"Plant encoder $f_p$", SIZE_MODULE, "blue", True, anchor="middle", maxw=276)
    s.text(190, 549, r"Plant feature vector $\mathbf{h}_i^{(0)}$", SIZE_BODY, "muted", anchor="middle", maxw=276)

    # 整个展开的 Transformer 层采用四张错位叠片，保留用户选定的视觉效果。
    for offset in LAYER_OFFSETS:
        s.rect(390+offset, 170-offset, 1428, 593, "paper", "blue_mid", 20, 2)
    s.text(425, 215, "Spatial Transformer", SIZE_FRAME, "blue", True)
    s.text(1690, 215, r"$8$ heads · $256$ channels", SIZE_BODY, "blue", anchor="end")
    s.rect(1750, 143, 76, 53, "blue", None, 12)
    s.text(1788, 181, r"$\times\,4$", SIZE_FRAME, "paper", True, anchor="middle")
    s.node((435, 470, 172, 85), "LayerNorm", r"FiLM $\mathcal{M}_{\mathbf{g}}$")
    s.arrow([(340, 512), (425, 512)], "blue", sw=3)

    # 上支路按常见数学图式排列 Q/K、RoPE、Attention 权重 A；A 再流入乘号。
    # Q/K 的线性投影在箭头标签中概括，不新增一串实现级节点。
    # 单独的坐标端口说明位置直接参与旋转，不由 Plant encoder 输出。
    s.text(915, 278, r"Plant centres $\mathbf{p}_i,\ \mathbf{p}_j$", SIZE_BODY, "teal", anchor="middle")
    s.arrow([(915, 284), (915, 295)], "teal", head=6)
    s.rect(700, 300, 430, 135, "blue_light", None, 18)
    s.text(718, 342, "2D RoPE & soft mask", SIZE_MODULE, "blue", True)
    s.text(718, 376, r"Rotate $\mathbf{q}_i,\mathbf{k}_j$; penalize downstream $\xi_{ij}$", SIZE_BODY, "blue", maxw=396)
    s.arrow([(607, 512), (645, 512), (645, 370), (690, 370)], "blue")
    s.text(634, 349, r"$\mathbf{q}_i,\mathbf{k}_j$", SIZE_MATH, "blue")
    s.text(718, 416, r"$e_{ij}=(R_i\mathbf{q}_i)^\top(R_j\mathbf{k}_j)/\sqrt{d_h}-\lambda_{\mathrm{dir}}\xi_{ij}$", 22.5, "blue", maxw=400)
    s.arrow([(1130, 370), (1142, 370)], "blue", sw=2.5)
    s.rect(1148, 272, 362, 174, "blue_light", None, 16)
    s.text(1329, 308, "Attention weights", SIZE_MODULE, "blue", True, anchor="middle", maxw=342)
    s.text(1329, 363, r"$a_{ij}=\frac{\exp(e_{ij})}{\sum_{k=1}^{N}\exp(e_{ik})},\quad j=1,\ldots,N$", 23.0, "ink", anchor="middle", maxw=342)
    s.text(1329, 431, r"$\xi_{ij}=\mathrm{ReLU}(x_i-x_j-\delta_x)$", 23.0, "ink", anchor="middle", maxw=342)
    s.arrow([(1275, 446), (1275, 485)], "blue", sw=2.5)
    s.text(1295, 473, r"$a_{ij}$", SIZE_MATH, "blue", False)
    s.node((700, 470, 280, 85), "Plant value", r"$\mathbf{v}_j\ \longmapsto\ \widetilde{\mathbf{v}}_j$  (FiLM)", "purple")
    s.arrow([(645, 512), (690, 512)], "blue")
    # 下支路从位置构造成对 Relative Value，在加权之前用圆圈加号加入内容消息。
    s.rect(885, 588, 430, 127, "purple_light", None, 18)
    s.text(906, 629, "Relative value", SIZE_MODULE, "purple", True)
    s.text(906, 668, r"$\Delta x_{ij},\quad |\Delta y_{ij}|,\quad \Vert\Delta\mathbf{p}_{ij}\Vert_2$", SIZE_MATH, "purple")
    s.text(906, 702, r"MLP and FiLM $\longrightarrow\ \widetilde{\mathbf{r}}_{ij}$", SIZE_BODY, "muted")
    base.plus(s, 1100, 512, 18)
    s.arrow([(980, 512), (1075, 512)], "purple")
    s.arrow([(1100, 588), (1100, 538)], "purple")
    s.arrow([(1125, 512), (1248, 512)], "purple")
    # 圆圈乘号表示沿来源植株维度的加权聚合，不是逐元素乘 Attention 矩阵。
    s.circle(1275, 512, 20, "paper", "blue", 2)
    s.text(1275, 522, r"$\times$", 33, "blue", anchor="middle")
    s.arrow([(1302, 512), (1330, 512)], "blue")
    s.node((1340, 470, 150, 85), "Output", "Projection")

    # 两次残差只保留路径与加号，不写出残差公式和网络维度。
    base.plus(s, 1530, 512, 16)
    s.arrow([(1490, 512), (1507, 512)], "blue", head=5)
    s.arrow([(412, 512), (412, 243), (1530, 243), (1530, 488)], "muted", sw=1.6)
    s.node((1565, 470, 198, 85), r"Norm $\to$ FFN", "FiLM on Norm")
    s.arrow([(1553, 512), (1564, 512)], "blue", head=5)
    base.plus(s, 1791, 512, 16)
    s.arrow([(1763, 512), (1769, 512)], "blue", head=4)
    s.arrow([(1557, 512), (1557, 425), (1791, 425), (1791, 488)], "muted", sw=1.6)
    s.arrow([(1814, 512), (1840, 512)], "blue", sw=3)

    # 条件总线在层内分到四处；绕开 Relative Value 色块，避免交叉误读。
    # 全局输入只对流速做标准化，构型角用正弦和余弦表示。
    s.text(197, 636, r"$\frac{U-\mu_{\rm tr}}{\sigma_{\rm tr}},\quad\sin\theta,\quad\cos\theta$", SIZE_MATH, "ink", anchor="middle", maxw=330)
    s.arrow([(197, 652), (197, 676)], "purple", head=8)
    s.node((40, 683, 300, 90), r"Global encoder $f_g$", r"Shared vector $\mathbf{g}$", "purple")
    s.line(340, 738, 1640, 738, "purple", 2, True)
    s.arrow([(512, 738), (512, 564)], "purple", sw=2, dash=True, head=7)
    s.arrow([(840, 738), (840, 564)], "purple", sw=2, dash=True, head=7)
    s.arrow([(1100, 738), (1100, 723)], "purple", sw=2, dash=True, head=7)
    # 条件线绕开 FFN 注释，仍落在第二个归一化节点，而非 FFN 的输出。
    s.arrow([(1640, 738), (1640, 564)], "purple", sw=2, dash=True, head=7)

    # 图到逐株系数为止；不再展示单株物理模型及总力汇合。
    s.node((1850, 470, 325, 85), "Coefficient head", r"$c_i=\exp[\mathrm{clip}(z_i,-5,5)]$", color="orange")
    s.arrow([(2012, 555), (2012, 600)], "orange")
    base.bars(s, 1940, 615, 145, 80, "orange")
    s.text(2012, 737, r"Correction coefficient $c_i$", SIZE_BODY, "orange", anchor="middle")
    # 简短图例固定符号含义；细节说明放在配套文档中，避免继续堆满框内文字。
    base.plus(s, 510, 798, 10)
    s.text(533, 806, "Addition", SIZE_LEGEND, "ink")
    s.circle(755, 798, 10, "paper", "blue", 1.5)
    s.text(755, 805, r"$\times$", 21, "blue", anchor="middle")
    s.text(778, 806, "Attention-weighted aggregation", SIZE_LEGEND, "blue")
    s.text(1310, 806, "Dashed lines: global conditioning", SIZE_LEGEND, "purple")
    return s


def export_scene(scene, output):
    """按同一布局输出数学文本 SVG、轮廓 SVG、PDF 和 PNG，所有尺寸由画布单位换算。"""
    output.mkdir(parents=True, exist_ok=True)
    width_inches = DEFAULT_PDF_WIDTH / 25.4
    unit = width_inches * 72 / scene.width
    fig = Figure(figsize=(width_inches, width_inches * scene.height / scene.width), dpi=RENDER_DPI)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(VIEW_LEFT, VIEW_LEFT + scene.width), ylim=(VIEW_TOP + scene.height, VIEW_TOP), frameon=False)
    ax.set_axis_off()
    # 同一 zorder 保持原图的遮挡顺序。文字解析由 MathText 负责，行内普通英文保留原字体。
    for kind, p in scene.items:
        if kind == "text":
            rgb = mpl.colors.to_rgb(p["color"])
            text_color = rgb if rgb == (1, 1, 1) else tuple(channel * TEXT_BRIGHTNESS for channel in rgb)
            artist = ax.text(p["x"], p["y"], p["label"], fontsize=p["size"] * unit,
                             ha={"start": "left", "end": "right", "middle": "center"}[p["anchor"]],
                             va="baseline", weight="bold" if p["bold"] else "normal", color=text_color, zorder=1)
            if p["maxw"]:
                width = artist.get_window_extent(canvas.get_renderer()).width
                limit = p["maxw"] * unit * fig.dpi / 72
                if width > limit:
                    raise ValueError(f"请加宽文本区域：{p['label']}，所需宽度 {width:.1f}，可用宽度 {limit:.1f}")
            continue
        # 描边包括连线、圆圈、叠片边框；实心小路径在本图中表示箭头尖端。
        def line_color(color):
            return tuple(channel * LINE_BRIGHTNESS for channel in mpl.colors.to_rgb(color))

        edge = line_color(p["stroke"]) if p["stroke"] else "none"
        fill = p["fill"] or "none"
        if kind == "path" and p["fill"]:
            fill = line_color(p["fill"])
        style = dict(edgecolor=edge, facecolor=fill,
                     linewidth=p["sw"]*unit, zorder=1)
        if kind == "rect":
            patch = FancyBboxPatch((p["x"], p["y"]), p["w"], p["h"],
                                   boxstyle=f"round,pad=0,rounding_size={p['radius']}", **style)
        elif kind == "circle":
            patch = Circle((p["x"], p["y"]), p["r"], **style)
        else:
            # 此图的箭头及连线均由直线段构成，末尾的 Z 表示实心箭头闭合。
            points = [(float(x), float(y)) for x,y in re.findall(r"[ML]([-\d.]+),([-\d.]+)", p["d"])]
            patch = Polygon(points, closed=p["d"].endswith("Z"), **style)
            if p["dash"]:
                patch.set_linestyle("--")
        ax.add_patch(patch)
    # 两版 SVG 分别服务于文字编辑和跨机器排版；PDF 嵌入使用的字体。
    for suffix, fonttype in ((".svg", "none"), ("_文字轮廓.svg", "path"), (".pdf", "none"), (".png", "none")):
        with mpl.rc_context({"svg.fonttype": fonttype}):
            target = output / (DEFAULT_STEM + suffix)
            temporary = target.with_name(target.stem + ".tmp" + target.suffix)
            fig.savefig(temporary, dpi=RENDER_DPI)
            temporary.replace(target)


def main():
    """输出可编辑及轮廓 SVG、纯矢量 PDF、预览图和统一下载包。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="精简主图的输出文件夹")
    args = parser.parse_args()
    with mpl.rc_context(MATH_STYLE):
        export_scene(create(), args.output)
    with base.fitz.open(args.output / (DEFAULT_STEM + ".pdf")) as document:
        report = {"math_font": "Computer Modern", "pdf_embedded_images": len(document[0].get_images())}
    (args.output / "检查记录.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(args.output / "Spatial_Transformer_全部格式.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in args.output.iterdir():
            if path.suffix in (".svg", ".pdf", ".png"):
                bundle.write(path, path.name)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
