"""生成四种论文模型架构主图；所有图形均由矢量几何和文字构成。"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from xml.sax.saxutils import escape


# 输出与运行参数：工具库来自用户基础环境和 Codex 独立运行时，不安装到项目环境。
DEFAULT_ROOT = Path(r"C:\Users\Mayn\Desktop\myfiles\Transformer project\transformer-for-muti-vegetation")
DEFAULT_OUTPUT = DEFAULT_ROOT / "文档" / "论文初稿" / "模型架构主图"
DEFAULT_RUNTIME_LIBS = Path(r"C:\Users\Mayn\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages")
DEFAULT_FONT_ROOT = Path(r"C:\Windows\Fonts")
DEFAULT_DESIGN_FONTS = Path(r"C:\Users\Mayn\.codex\skills\canvas-design\canvas-fonts")
DEFAULT_PDF_WIDTH_MM = 200.0
DEFAULT_PREVIEW_SCALE = 1.35
DEFAULT_CONTACT_WIDTH = 1600
DEFAULT_FONT_SIZE = 24
DEFAULT_STROKE = 2.0
DEFAULT_RADIUS = 16
DEFAULT_ARROW = 10

# 配色编码信息角色；各版本保持含义一致，D 版将非物理部分转为黑白。
COLORS = {
    "ink": "#182C40", "muted": "#627487", "border": "#D8E2EA",
    "blue": "#356DAA", "blue_light": "#EAF2FB", "blue_mid": "#87ABD2",
    "teal": "#258A83", "teal_light": "#E9F6F2", "teal_mid": "#78B9B2",
    "purple": "#8266AE", "purple_light": "#F2EDF8",
    "orange": "#C97B39", "orange_light": "#FFF3E6", "orange_mid": "#DDA875",
    "paper": "#FFFFFF", "pale": "#F7F9FB", "gray": "#AEBBC5",
}

# 科学信息：主图只展示结构，参考刚度用符号避免混用配置值与类默认值。
MODEL = {"width": 256, "layers": 4, "heads": 8, "head_width": 32,
         "ffn": 1024, "dropout": 0.05, "clip_min": -5, "clip_max": 5}

# 每个版本的主画布、主节点位置和面板范围集中列出，便于后续改版。
LAYOUTS = {
    "A": {"size": (1600, 1120), "scene": (62, 175, 246, 244),
          "plant_enc": (365, 222, 196, 100), "stack": (629, 199, 272, 166),
          "head": (978, 224, 200, 98), "coef": (1234, 213, 150, 125),
          "global": (363, 418, 198, 82), "physics": (629, 488, 272, 84),
          "force": (970, 485, 200, 87), "multiply": (1280, 530), "out": (1372, 483, 175, 95),
          "block": (55, 720, 945, 324), "space": (1050, 710, 490, 330)},
    "B": {"size": (1600, 1100), "prior": (48, 128, 440, 645),
          "network": (533, 128, 515, 645), "fusion": (1094, 128, 458, 645),
          "block": (64, 850, 1450, 170)},
    "C": {"size": (1600, 1130), "input": (60, 256, 240, 280),
          "enc": (369, 182, 195, 94), "stack": (635, 161, 270, 164),
          "coef": (991, 194, 200, 105), "phys": (410, 481, 280, 115),
          "force": (896, 480, 200, 110), "multiply": (1292, 398), "out": (1374, 350, 180, 105),
          "attention": (55, 735, 970, 330), "block": (1081, 745, 450, 310)},
    "D": {"size": (1800, 840), "input": (55, 145, 270, 180),
          "enc": (389, 175, 200, 100), "stack": (676, 156, 266, 150),
          "head": (1042, 177, 225, 100), "out": (1475, 177, 264, 100),
          "phys": (688, 354, 245, 70), "block": (56, 548, 1110, 220),
          "geometry": (1240, 526, 510, 235)},
}

# 外部库仅追加到模块搜索路径，不覆盖已有 Python 库或改动项目依赖。
sys.path.append(str(DEFAULT_RUNTIME_LIBS))
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.reportLabPen import ReportLabPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.svgLib.path import parse_path
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.lib.colors import HexColor
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz


class CanvasPen(ReportLabPen):
    """将 fontTools 的闭合路径命令适配到 ReportLab Canvas 路径对象。"""

    def _closePath(self):
        self.path.close()


class Fonts:
    """统一文字测量、SVG 转轮廓和 PDF 字形绘制，避免字体替换引起版式变化。"""

    def __init__(self):
        # 中文使用微软雅黑，英文使用 Arial；均为当前电脑已有字体，编辑版无需安装新字体。
        paths = {
            "cn": DEFAULT_FONT_ROOT / "msyh.ttc", "cn_b": DEFAULT_FONT_ROOT / "msyhbd.ttc",
            "en": DEFAULT_FONT_ROOT / "arial.ttf",
            "en_b": DEFAULT_FONT_ROOT / "arialbd.ttf",
        }
        self.data = {}
        self.glyph_paths = {}
        self.bounds = {}
        self.missing = set()
        for key, path in paths.items():
            font = TTFont(path, fontNumber=0)
            self.data[key] = (font, font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm)

    def glyph(self, char, bold=False):
        """参数 char 为字符、bold 为是否粗体；返回字体键、字形名和字体单位宽度。"""
        suffix = "_b" if bold else ""
        preferred = "en" if ord(char) < 128 else "cn"
        for family in (preferred, "cn", "en"):
            key = family + suffix
            font, _, cmap, _ = self.data[key]
            if ord(char) in cmap:
                name = cmap[ord(char)]
                return key, name, font["hmtx"][name][0]
        self.missing.add(char)
        return self.glyph("?", bold)

    def width(self, text, size, bold=False):
        """使用真实字宽测量文本，返回画布坐标中的宽度。"""
        return self.layout(text, size, bold)[1]

    def layout(self, text, size, bold=False):
        """将简短公式的下划线/脱字符排为上下标，并正确放置组合帽号。"""
        runs, x, index, script_anchor = [], 0.0, 0, None
        previous = (0, size*.5)
        while index < len(text):
            char = text[index]
            # ASCII 数学标记只作为排版语法，不以原始下划线显示在图中。
            match = re.match(r"[_^]([A-Za-z0-9]+)", text[index:])
            if match:
                script_anchor = x if script_anchor is None else script_anchor
                local = script_anchor
                small = size*.68
                shift = size*.24 if char == "_" else -size*.46
                for part in match.group(1):
                    key, _, advance = self.glyph(part, bold)
                    runs.append((part, small, local, shift))
                    local += advance*small/self.data[key][3]
                x = max(x, local)
                index += len(match.group(0))
                continue
            key, name, advance = self.glyph(char, bold)
            if unicodedata.combining(char):
                cache_key = (key, name)
                if cache_key not in self.bounds:
                    pen = BoundsPen(self.data[key][1])
                    self.data[key][1][name].draw(pen)
                    self.bounds[cache_key] = pen.bounds
                bounds = self.bounds[cache_key]
                center = (bounds[0]+bounds[2])*.5*size/self.data[key][3]
                runs.append((char, size, previous[0]+previous[1]*.5-center, 0))
            else:
                width = advance*size/self.data[key][3]
                runs.append((char, size, x, 0))
                previous = (x, width)
                x += width
                script_anchor = None
            index += 1
        return runs, x

    def outline(self, key, glyph_name):
        """缓存单字形 SVG 路径；同一轮廓在文件中仅定义一次。"""
        cache_key = (key, glyph_name)
        if cache_key not in self.glyph_paths:
            pen = SVGPathPen(self.data[key][1])
            self.data[key][1][glyph_name].draw(pen)
            self.glyph_paths[cache_key] = pen.getCommands()
        return self.glyph_paths[cache_key]


FONTS = Fonts()


class Scene:
    """记录可复用的矢量场景，并输出可编辑 SVG、轮廓 SVG、纯矢量 PDF 与预览。"""

    def __init__(self, width, height, title, monochrome=False):
        self.width, self.height, self.title = width, height, title
        self.items, self.warnings = [], []
        self.mono = monochrome
        self.rect(0, 0, width, height, fill="paper", stroke=None, radius=0)

    def color(self, name):
        """将语义色转为实际颜色；极简版本保留青绿色，其余彩色转为灰度。"""
        if self.mono:
            name = {"blue": "ink", "blue_light": "pale", "blue_mid": "gray",
                    "purple": "muted", "purple_light": "pale",
                    "orange": "ink", "orange_light": "pale", "orange_mid": "gray"}.get(name, name)
        return COLORS.get(name, name)

    def rect(self, x, y, w, h, fill="paper", stroke="border", radius=DEFAULT_RADIUS, sw=DEFAULT_STROKE):
        self.items.append(("rect", dict(x=x, y=y, w=w, h=h, fill=self.color(fill),
                                        stroke=self.color(stroke) if stroke else None, radius=radius, sw=sw)))

    def circle(self, x, y, r, fill="paper", stroke="border", sw=DEFAULT_STROKE):
        self.items.append(("circle", dict(x=x, y=y, r=r, fill=self.color(fill),
                                          stroke=self.color(stroke) if stroke else None, sw=sw)))

    def path(self, d, stroke="ink", fill=None, sw=DEFAULT_STROKE, dash=False):
        self.items.append(("path", dict(d=d, stroke=self.color(stroke) if stroke else None,
                                        fill=self.color(fill) if fill else None, sw=sw, dash=dash)))

    def line(self, x1, y1, x2, y2, color="ink", sw=DEFAULT_STROKE, dash=False):
        self.path(f"M{x1},{y1} L{x2},{y2}", stroke=color, sw=sw, dash=dash)

    def arrow(self, pts, color="ink", sw=2.4, dash=False, head=DEFAULT_ARROW):
        """以点列绘制折线箭头；head 控制箭头大小，dash 表示条件连接。"""
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.path(d, stroke=color, sw=sw, dash=dash)
        (x0, y0), (x, y) = pts[-2:]
        a = math.atan2(y-y0, x-x0)
        left = (x-head*math.cos(a)+head*.48*math.sin(a), y-head*math.sin(a)-head*.48*math.cos(a))
        right = (x-head*math.cos(a)-head*.48*math.sin(a), y-head*math.sin(a)+head*.48*math.cos(a))
        self.path(f"M{x},{y} L{left[0]},{left[1]} L{right[0]},{right[1]} Z", stroke=None, fill=color)

    def text(self, x, y, label, size=DEFAULT_FONT_SIZE, color="ink", bold=False, anchor="start", maxw=None):
        """y 为基线，anchor 支持 start/middle/end；maxw 防止文字超出所在栏。"""
        width = FONTS.width(label, size, bold)
        if maxw and width > maxw:
            size *= maxw / width
            width = maxw
        if anchor == "middle":
            x -= width / 2
        elif anchor == "end":
            x -= width
        if x < 0 or x + width > self.width or y - size < 0 or y + size*.22 > self.height:
            self.warnings.append(f"文字越界：{label}")
        if size < 17:
            self.warnings.append(f"文字较小：{label} ({size:.1f})")
        self.items.append(("text", dict(x=x, y=y, label=label, size=size,
                                        color=self.color(color), bold=bold, width=width)))

    def label(self, x, y, lines, size=23, color="ink", bold=False, gap=31, anchor="start", maxw=None):
        for index, line in enumerate(lines):
            self.text(x, y+index*gap, line, size, color, bold, anchor, maxw)

    def node(self, box, title, detail=None, color="blue", title_size=25):
        """结构节点仅保留一行功能和一行必要参数，避免逐层文字堆叠。"""
        x, y, w, h = box
        self.rect(x, y, w, h, fill=color+"_light", stroke=None)
        self.rect(x, y+14, 4, h-28, fill=color, stroke=None, radius=2)
        self.text(x+w/2, y+h*.43, title, title_size, color, True, "middle", w-24)
        if detail:
            self.text(x+w/2, y+h*.76, detail, 21, "muted", False, "middle", w-24)

    def panel(self, x, y, letter, title, detail=None):
        self.text(x, y, letter, 29, "ink", True)
        self.text(x+35, y, title, 26, "ink", True)
        if detail:
            self.text(x+35, y+33, detail, 20, "muted")

    def header(self, name, sub):
        self.text(48, 55, name, 32, "ink", True)
        self.text(48, 88, sub, 21, "muted")
        self.line(48, 108, self.width-48, 108, "border", 1.5)

    def save(self, output, stem, physical_width_mm, preview_scale):
        """保存两种 SVG 与全轮廓 PDF；PNG 仅作为方便浏览的派生预览。"""
        output.mkdir(parents=True, exist_ok=True)
        for outlined in (False, True):
            defs, body = {}, []
            for kind, p in self.items:
                if kind == "rect":
                    body.append(f'<rect x="{p["x"]}" y="{p["y"]}" width="{p["w"]}" height="{p["h"]}" rx="{p["radius"]}" fill="{p["fill"]}" stroke="{p["stroke"] or "none"}" stroke-width="{p["sw"]}"/>')
                elif kind == "circle":
                    body.append(f'<circle cx="{p["x"]}" cy="{p["y"]}" r="{p["r"]}" fill="{p["fill"]}" stroke="{p["stroke"] or "none"}" stroke-width="{p["sw"]}"/>')
                elif kind == "path":
                    dash = ' stroke-dasharray="7 6"' if p["dash"] else ""
                    body.append(f'<path d="{p["d"]}" fill="{p["fill"] or "none"}" stroke="{p["stroke"] or "none"}" stroke-width="{p["sw"]}" stroke-linecap="round" stroke-linejoin="round"{dash}/>')
                elif not outlined:
                    weight = 700 if p["bold"] else 400
                    spans = []
                    for char, size, dx, dy in FONTS.layout(p["label"], p["size"], p["bold"])[0]:
                        key, _, _ = FONTS.glyph(char, p["bold"])
                        family = "Microsoft YaHei, sans-serif" if key.startswith("cn") else "Arial, sans-serif"
                        spans.append(f'<tspan x="{p["x"]+dx:.5f}" y="{p["y"]+dy:.5f}" font-size="{size:.5f}" font-family="{family}">{escape(char)}</tspan>')
                    body.append(f'<text font-weight="{weight}" fill="{p["color"]}" aria-label="{escape(p["label"])}">{"".join(spans)}</text>')
                else:
                    group = [f'<g fill="{p["color"]}" aria-label="{escape(p["label"])}">']
                    for char, size, dx, dy in FONTS.layout(p["label"], p["size"], p["bold"])[0]:
                        key, name, advance = FONTS.glyph(char, p["bold"])
                        gid = f'g{len(defs)}'
                        glyph_key = (key, name)
                        if glyph_key not in defs:
                            defs[glyph_key] = (gid, FONTS.outline(key, name))
                        gid = defs[glyph_key][0]
                        scale = size / FONTS.data[key][3]
                        group.append(f'<use href="#{gid}" xlink:href="#{gid}" transform="translate({p["x"]+dx:.5f},{p["y"]+dy:.5f}) scale({scale:.8f},{-scale:.8f})"/>')
                    group.append("</g>")
                    body.extend(group)
            definition = "<defs>" + "".join(f'<path id="{gid}" d="{d}"/>' for gid, d in defs.values()) + "</defs>"
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}"><title>{escape(self.title)}</title><desc>模型架构示意图；植株、色块和条形均为示意，不表示实验结果。</desc>{definition}' + "\n".join(body) + "</svg>"
            suffix = "_文字轮廓.svg" if outlined else ".svg"
            (output / (stem+suffix)).write_text(svg, encoding="utf-8")

        # 在 PDF 中也使用字形路径，保证文件全矢量且不依赖查看器的中文字体。
        pdf_path = output / (stem+".pdf")
        factor = physical_width_mm * 72 / 25.4 / self.width
        c = pdfcanvas.Canvas(str(pdf_path), pagesize=(self.width*factor, self.height*factor))
        c.setTitle(self.title)
        c.setAuthor("模型架构图")
        c.translate(0, self.height*factor)
        c.scale(factor, -factor)
        c.setLineCap(1)
        c.setLineJoin(1)
        for kind, p in self.items:
            c.saveState()
            if kind == "text":
                c.setFillColor(HexColor(p["color"]))
                for char, size, dx, dy in FONTS.layout(p["label"], p["size"], p["bold"])[0]:
                    key, name, advance = FONTS.glyph(char, p["bold"])
                    unit = size/FONTS.data[key][3]
                    c.saveState()
                    c.translate(p["x"]+dx, p["y"]+dy)
                    c.scale(unit, -unit)
                    path = c.beginPath()
                    pen = CanvasPen(FONTS.data[key][1], path)
                    FONTS.data[key][1][name].draw(pen)
                    c.drawPath(path, stroke=0, fill=1, fillMode=1)
                    c.restoreState()
            else:
                c.setLineWidth(p["sw"])
                if p["stroke"]:
                    c.setStrokeColor(HexColor(p["stroke"]))
                if p["fill"]:
                    c.setFillColor(HexColor(p["fill"]))
                stroke, fill = int(bool(p["stroke"])), int(bool(p["fill"]))
                if kind == "rect":
                    c.roundRect(p["x"], p["y"], p["w"], p["h"], p["radius"], stroke=stroke, fill=fill)
                elif kind == "circle":
                    c.circle(p["x"], p["y"], p["r"], stroke=stroke, fill=fill)
                else:
                    if p["dash"]:
                        c.setDash(7, 6)
                    path = c.beginPath()
                    parse_path(p["d"], CanvasPen(None, path))
                    c.drawPath(path, stroke=stroke, fill=fill, fillMode=1)
            c.restoreState()
        c.showPage()
        c.save()

        # 以矢量 PDF 为渲染源；预览与最终矢量版本使用同一几何场景。
        doc = fitz.open(pdf_path)
        matrix = fitz.Matrix(preview_scale/factor, preview_scale/factor)
        pix = doc[0].get_pixmap(matrix=matrix, alpha=False)
        pix.save(str(output / (stem+".png")))
        image_count = len(doc[0].get_images())
        doc.close()
        return {"stem": stem, "size": [self.width, self.height], "pdf_embedded_images": image_count,
                "warnings": self.warnings, "text_count": sum(k == "text" for k, _ in self.items)}


def token_matrix(s, x, y, width=136, height=92, rows=5, cols=7, color="blue"):
    """以规则矩阵表示逐株特征，颜色仅为示意，不编码实测数值。"""
    gap = 3
    cw, ch = (width-(cols-1)*gap)/cols, (height-(rows-1)*gap)/rows
    for row in range(rows):
        for col in range(cols):
            tone = color if (row*3+col*2) % 7 < 2 else color+"_mid" if (row+col) % 3 == 0 else color+"_light"
            s.rect(x+col*(cw+gap), y+row*(ch+gap), cw, ch, tone, None, 2)


def bars(s, x, y, width=140, height=72, color="orange"):
    """绘制五个示意值组成的向量，供参考力和系数支路共享图形语言。"""
    heights = (.42, .72, .56, .94, .66)
    bw = width/7
    for i, fraction in enumerate(heights):
        s.rect(x+i*width/5, y+height*(1-fraction), bw, height*fraction, color, None, 3)


def plant_array(s, box, title=True, coefficients=False):
    """用七株示意植被和网格表达变长群体；不是具体实验构型或系数结果。"""
    x, y, w, h = box
    s.rect(x, y, w, h, fill="pale", stroke=None)
    if title:
        s.text(x+18, y+31, "群体构型", 23, "ink", True)
    cy = y+h*(.38 if h < 220 else .46)
    cx = x+w*.51
    step = min(w*.24, h*(.18 if h < 220 else .20))
    points = [(0, 0), (-1, 0), (1, 0), (-.5, -.86), (.5, -.86), (-.5, .86), (.5, .86)]
    for i, (a, b) in enumerate(points):
        px, py = cx+a*step, cy+b*step
        for j in range(i):
            a2, b2 = points[j]
            if .85 < math.hypot(a-a2, b-b2) < 1.1:
                s.line(px, py, cx+a2*step, cy+b2*step, "border", 1.5)
    for i, (a, b) in enumerate(points):
        px, py = cx+a*step, cy+b*step
        col = "orange" if coefficients else "teal"
        radius = 10+(i%3)*3 if coefficients else 9
        s.circle(px, py, radius, col, None)
        if not coefficients:
            s.path(f"M{px},{py} Q{px-18},{py-24} {px-21},{py-10} Q{px-14},{py+1} {px},{py}", stroke=None, fill="teal_mid")
            s.path(f"M{px},{py} Q{px+15},{py-21} {px+21},{py-6} Q{px+13},{py+4} {px},{py}", stroke=None, fill="teal_mid")
    s.arrow([(x+w-25, y+h-36), (x+28, y+h-36)], "teal", 2.8)
    s.text(x+w/2, y+h-48, "来流 U", 21, "teal", False, "middle")


def single_plant(s, x, y, scale=1.0):
    """刚性支撑与柔性叶片的矢量示意，曲线强调形变而非真实计算结果。"""
    s.rect(x-8*scale, y-115*scale, 16*scale, 150*scale, "teal_mid", None, 4)
    for offset in (-95, -48, -1):
        for direction in (-1, 1):
            xx = x+direction*78*scale
            yy = y+offset*scale
            s.path(f"M{x},{yy} C{x+direction*28*scale},{yy-18*scale} {xx},{yy-23*scale} {xx},{yy+8*scale} C{xx-12*direction*scale},{yy+19*scale} {x+direction*21*scale},{yy+7*scale} {x},{yy}", stroke="teal", fill="teal_light", sw=1.6)
    s.path(f"M{x-48*scale},{y+35*scale} L{x+48*scale},{y+35*scale} L{x+62*scale},{y+52*scale} L{x-62*scale},{y+52*scale} Z", stroke="teal", fill="teal_light")


def network_stack(s, box, text="空间交互层"):
    """四层网络以错位叠片表达；维度与层数用独立标记说明。"""
    x, y, w, h = box
    for offset in (24, 16, 8, 0):
        s.rect(x+offset, y-offset*.7, w-24, h-10, "paper", "blue_mid", 12, 1.5)
    token_matrix(s, x+20, y+19, width=w-66, height=h*.40, rows=3, cols=8)
    s.text(x+(w-24)/2, y+h*.72, text, 26, "blue", True, "middle", w-48)
    s.text(x+(w-24)/2, y+h*.91, "4 层 · N×256", 21, "muted", False, "middle")
    s.rect(x+w-23, y-25, 45, 32, "blue", None, 8)
    s.text(x+w-.5, y-2, "×4", 20, "paper", True, "middle")


def plus(s, x, y, radius=17):
    """残差相加符号，避免与逐株力相乘混淆。"""
    s.circle(x, y, radius, "paper", "ink", 2)
    s.line(x-radius*.45, y, x+radius*.45, y, "ink", 2)
    s.line(x, y-radius*.45, x, y+radius*.45, "ink", 2)


def product(s, x, y, radius=24):
    s.circle(x, y, radius, "orange_light", "orange", 2)
    s.line(x-8, y-8, x+8, y+8, "orange", 3)
    s.line(x-8, y+8, x+8, y-8, "orange", 3)


def mask(s, x, y, cell=25):
    """下三角表示按上下游排序后保留上游及自身；浅格为被屏蔽连接。"""
    for i in range(5):
        for j in range(5):
            s.rect(x+j*cell, y+i*cell, cell-3, cell-3,
                   "blue" if j <= i else "pale", None, 3)
    s.text(x+cell*2.5, y+cell*5+28, "上游 / 同截面 / 自身", 19, "muted", False, "middle")


def relative_pair(s, x, y, width=140):
    """显示来源 j 到接收株 i 的纵横关系，箭头不冒充真实流线。"""
    s.circle(x, y+60, 10, "teal", None)
    s.circle(x+width, y, 10, "blue", None)
    s.line(x, y+60, x+width, y+60, "gray", 1.5, True)
    s.line(x+width, y, x+width, y+60, "gray", 1.5, True)
    s.arrow([(x+width-12, y+5), (x+12, y+55)], "blue", 2.4)
    s.text(x-12, y+91, "i", 22, "teal")
    s.text(x+width+6, y-8, "j", 22, "blue")
    s.text(x+width*.5, y+91, "Δx", 20, "muted", False, "middle")
    s.text(x+width+10, y+40, "|Δy|", 20, "muted")


def mini_block(s, box, condensed=False):
    """展开一个 Pre-Norm Transformer 层，保留两次独立残差和四类 FiLM。"""
    x, y, w, h = box
    cy = y+h*.46
    # 位置按可用宽度比例计算，使同一科学结构可用于横向不同版式。
    pos = [x+w*t for t in (.02, .13, .34, .52, .63, .81, .97)]
    bw1, bwa, bwf = w*.135, w*.155, w*.14
    bh = min(86, h*.42)
    s.text(pos[0], cy+8, "h", 28, "ink", True)
    s.node((pos[1]-.5*bw1, cy-bh/2, bw1, bh), "LN + FiLM", "条件归一化", title_size=22)
    s.node((pos[2]-.5*bwa, cy-bh/2, bwa, bh), "Attention", "8 头 × 32", title_size=23)
    plus(s, pos[3], cy, 17)
    s.node((pos[4]-.5*bw1, cy-bh/2, bw1, bh), "LN + FiLM", "条件归一化", title_size=22)
    s.node((pos[5]-.5*bwf, cy-bh/2, bwf, bh), "FFN", "隐藏层 1024", title_size=24)
    plus(s, pos[6], cy, 17)
    # 顺向信息流使用实线；两条绕行线分别对应第一次和第二次残差。
    ends = [(pos[0]+20, pos[1]-bw1/2-5), (pos[1]+bw1/2+4, pos[2]-bwa/2-5),
            (pos[2]+bwa/2+4, pos[3]-19), (pos[3]+19, pos[4]-bw1/2-5),
            (pos[4]+bw1/2+4, pos[5]-bwf/2-5), (pos[5]+bwf/2+4, pos[6]-19)]
    for left, right in ends:
        s.arrow([(left, cy), (right, cy)], head=7)
    top, low = cy-bh/2-36, cy+bh/2+36
    s.arrow([(pos[0]+24, cy), (pos[0]+24, top), (pos[3], top), (pos[3], cy-19)], "muted", 1.8, head=7)
    s.arrow([(pos[3], cy+19), (pos[3], low), (pos[6], low), (pos[6], cy+19)], "muted", 1.8, head=7)
    if not condensed:
        s.text(x+12, y+h-18, "FiLM(g)：归一化、V、相对 Value", 22, "purple")
        s.text(x+w-12, y+h-18, "Dropout 0.05", 20, "muted", False, "end")


def legend(s, y, start=52):
    """仅使用线型与短语说明颜色；不将过多说明放进网络节点。"""
    entries = [("blue", "可学习网络"), ("teal", "固定物理参照"),
               ("purple", "全局条件"), ("orange", "系数与总力")]
    for index, (color, title) in enumerate(entries):
        x = start+index*245
        s.line(x, y-7, x+27, y-7, color, 4, color == "purple")
        s.text(x+38, y, title, 20, "muted")


def version_a():
    """A：上方完整推理路径，下方展开单层机制和空间约束，适合作为正文主图。"""
    p = LAYOUTS["A"]
    s = Scene(*p["size"], "A｜双层总览")
    s.header("物理参照与空间交互驱动的阻力预测", "分层预测框架  /  从逐株表征到群体总力")
    s.panel(55, 151, "a", "整体架构")
    plant_array(s, p["scene"])
    s.label(70, 451, ["p_i = (x_i, y_i)", "逐株 θ_i、EI_i"], 22, "muted", gap=31)
    s.node(p["plant_enc"], "逐株编码", "3→128→256")
    s.text(463, 370, "sinθ_i · cosθ_i · log(EI_i/EI_ref)", 19, "muted", False, "middle", 250)
    network_stack(s, p["stack"])
    s.node(p["head"], "系数预测", "256→128→1")
    x, y, w, h = p["coef"]
    bars(s, x+8, y+5, w-20, 62)
    s.text(x+w/2, y+97, "正系数 c_i", 25, "orange", True, "middle")
    s.text(x+w/2, y+127, "exp[clip(z_i, −5, 5)]", 20, "muted", False, "middle")
    for a, b in ((308, 360), (561, 619), (912, 969), (1178, 1226)):
        s.arrow([(a, 270), (b, 270)], "blue")
    s.text(629, 400, "位置 → RoPE / 相对几何", 22, "muted", maxw=280)
    s.arrow([(308, 389), (596, 389), (596, 333), (619, 333)], "muted", 1.8, True)
    s.node(p["global"], "全局编码", "标准化 U · sinθ · cosθ", "purple", 25)
    s.arrow([(561, 459), (929, 459), (929, 343), (902, 343)], "purple", 2, True)
    s.text(589, 446, "g ∈ R^256", 21, "purple")
    s.text(70, 547, "U、θ_i、EI_i、几何参数", 22, "teal")
    s.arrow([(335, 539), (618, 539)], "teal")
    s.node(p["physics"], "单株力学参照", "固定求解器 · 非神经网络", "teal", 25)
    bars(s, 992, 493, 147, 46, "teal")
    s.text(1068, 571, "参考力 F_i^iso", 23, "teal", False, "middle")
    s.arrow([(901, 530), (977, 530)], "teal")
    s.arrow([(1160, 530), (1252, 530)], "teal")
    s.arrow([(1309, 355), (1309, 450), (1280, 450), (1280, 502)], "orange")
    product(s, *p["multiply"])
    s.text(1279, 589, "逐株相乘", 21, "muted", False, "middle")
    s.arrow([(1308, 530), (1360, 530)], "orange")
    s.node(p["out"], "Σ  总阻力", "F̂ = Σ c_i F_i^iso", "orange", 26)
    s.line(48, 635, 1552, 635, "border", 1.5)
    s.panel(55, 682, "b", "单个空间交互层", "两次残差连接；所有植株保持 256 维")
    mini_block(s, p["block"])
    s.line(1025, 668, 1025, 1035, "border", 1.5)
    s.panel(1050, 682, "c", "空间关系", "相对位置参与权重与消息")
    relative_pair(s, 1100, 782, 120)
    mask(s, 1365, 764, 25)
    s.text(1070, 930, "Q, K ← 2D RoPE", 23, "blue", True)
    s.text(1070, 968, "r_ij ← MLP(Δx, |Δy|, 距离)", 22, "muted")
    s.text(1070, 1006, "m_i = Σ a_ij (Ṽ_j + r̃_ij)", 23, "ink")
    legend(s, 1088)
    return s


def version_b():
    """B：物理、网络、重建三联分图，突出物理参照与可学习修正的分工。"""
    p = LAYOUTS["B"]
    s = Scene(*p["size"], "B｜三联分图")
    s.header("将单株力学与群体空间交互连接起来", "物理参照  →  空间关系学习  →  受力重建")
    for key in ("prior", "network", "fusion"):
        x, y, w, h = p[key]
        s.rect(x, y, w, h, "pale", None, 20)
    s.panel(70, 172, "a", "物理参照")
    s.text(70, 211, "U · θ_i · EI_i · 几何参数", 22, "teal")
    single_plant(s, 265, 380, 1.13)
    s.arrow([(443, 310), (369, 310)], "teal", 2.5)
    s.text(416, 293, "U", 25, "teal", True, "middle")
    s.text(265, 487, "刚性支撑 + 柔性叶片", 24, "teal", False, "middle")
    s.node((91, 523, 354, 90), "已发表的单株模型", "固定物理计算 · 无需网络学习", "teal", 26)
    s.arrow([(267, 620), (267, 647)], "teal")
    bars(s, 180, 651, 170, 55, "teal")
    s.text(267, 746, "每株参考力 F_i^iso", 25, "teal", True, "middle")
    s.panel(555, 172, "b", "空间交互网络")
    s.text(555, 211, "逐株属性 + 坐标 + 全局工况", 22, "muted")
    s.node((568, 245, 209, 80), "逐株编码", "3→128→256")
    s.node((807, 245, 207, 80), "全局编码", "U、共同朝向", "purple")
    s.arrow([(673, 331), (673, 363)], "blue")
    token_matrix(s, 594, 370, 154, 72, 4, 8)
    s.text(671, 475, "N×256", 21, "muted", False, "middle")
    s.arrow([(911, 331), (911, 481), (867, 481)], "purple", 2, True)
    s.text(924, 409, "FiLM", 21, "purple")
    network_stack(s, (651, 503, 258, 148))
    s.arrow([(671, 483), (671, 494)], "blue", head=7)
    s.label(568, 701, ["Q/K：2D RoPE", "Value：相对几何 + FiLM"], 22, "blue", gap=32)
    s.text(1024, 748, "hard：屏蔽下游来源", 20, "muted", False, "end")
    s.panel(1116, 172, "c", "群体受力重建")
    s.text(1116, 211, "正修正系数由总阻力监督学习", 21, "muted")
    plant_array(s, (1175, 240, 287, 205), title=False, coefficients=True)
    s.text(1322, 479, "c_i = exp[clip(z_i, −5, 5)]", 23, "orange", False, "middle")
    s.text(1322, 511, "系数头 256→128→1", 21, "muted", False, "middle")
    s.arrow([(1322, 528), (1322, 565)], "orange")
    product(s, 1322, 594, 24)
    s.text(1175, 603, "F_i^iso", 22, "teal")
    s.arrow([(1246, 594), (1293, 594)], "teal")
    s.arrow([(1322, 621), (1322, 653)], "orange")
    s.node((1134, 665, 378, 86), "F̂ = Σ c_i F_i^iso", "对所有有效植株求和", "orange", 30)
    # 跨面板连接分别进入系数与参考力入口，不将物理求解器误接入网络内部。
    s.arrow([(927, 565), (1071, 565), (1071, 292), (1164, 292)], "blue", 2.4)
    s.arrow([(488, 746), (510, 746), (510, 798), (1104, 798), (1104, 594), (1162, 594)], "teal", 2)
    s.panel(64, 844, "d", "每一层的共同结构")
    mini_block(s, p["block"], condensed=True)
    s.text(72, 1065, "FiLM 调制两处归一化、普通 Value 与相对 Value；FFN 使用 GELU；Dropout = 0.05。", 21, "muted")
    return s


def attention_detail(s, box):
    """以双通路展开注意力：Q/K 决定权重，V 与相对几何决定传递内容。"""
    x, y, w, h = box
    qx, vx, ax, ox = x+20, x+267, x+539, x+w-126
    s.node((qx, y+28, 180, 80), "Q · K", "线性投影 → RoPE", title_size=26)
    s.node((vx, y+28, 232, 80), "注意力权重", "hard mask → Softmax", title_size=25)
    s.arrow([(qx+186, y+68), (vx-10, y+68)], "blue")
    s.node((qx, y+179, 180, 80), "V + 相对 Value", "两路均由 g 调制", "purple", 22)
    s.node((vx, y+179, 232, 80), "相对几何编码", "Δx、|Δy|、距离", "blue", 24)
    s.arrow([(vx-7, y+219), (qx+190, y+219)], "blue")
    s.circle(ax+44, y+143, 29, "blue_light", "blue", 2)
    s.text(ax+44, y+153, "Σ", 38, "blue", True, "middle")
    s.arrow([(vx+242, y+68), (ax+44, y+68), (ax+44, y+108)], "blue")
    s.arrow([(qx+90, y+266), (qx+90, y+290), (ax+44, y+290), (ax+44, y+179)], "purple")
    s.arrow([(ax+80, y+143), (ox-16, y+143)], "blue")
    token_matrix(s, ox, y+105, 105, 75, 4, 6)
    s.text(ox+52, y+213, "投影输出", 22, "blue", False, "middle")
    s.text(x+20, y+h-1, "a_ij = Softmax(Q̃_i · K̃_j / √32 + mask)", 21, "muted")


def version_c():
    """C：上下双路径在乘法节点汇合，下半部分独立拆解注意力与层更新。"""
    p = LAYOUTS["C"]
    s = Scene(*p["size"], "C｜双路径融合")
    s.header("以单株力为参照，学习群体相互作用", "可学习修正支路与固定物理支路在输出端融合")
    s.panel(55, 149, "a", "双路径预测")
    plant_array(s, p["input"])
    s.text(180, 575, "位置 · 朝向 · EI · U", 24, "ink", False, "middle")
    s.node(p["enc"], "逐株表征", "角度 + 对数刚度")
    network_stack(s, p["stack"])
    s.node(p["coef"], "正修正系数 c_i", "系数头 → clip → exp", "orange", 25)
    s.arrow([(300, 353), (331, 353), (331, 230), (359, 230)], "blue")
    s.arrow([(300, 390), (580, 390), (580, 310), (625, 310)], "muted", 1.8, True)
    s.text(354, 376, "位置 p_i", 21, "muted")
    s.arrow([(564, 230), (621, 230)], "blue")
    s.arrow([(914, 230), (981, 230)], "blue")
    s.arrow([(1191, 244), (1292, 244), (1292, 368)], "orange")
    s.node((598, 377, 304, 67), "全局条件 g", "标准化 U · sinθ · cosθ", "purple", 24)
    s.arrow([(746, 370), (746, 338)], "purple", 2, True)
    s.text(927, 406, "FiLM → 每一层", 22, "purple")
    s.arrow([(300, 493), (355, 493), (355, 538), (399, 538)], "teal")
    s.node(p["phys"], "单株参考模型", "原始 U、θ_i、EI_i、几何参数", "teal", 26)
    s.arrow([(690, 539), (856, 539)], "teal")
    bars(s, 908, 484, 163, 66, "teal")
    s.text(992, 593, "参考力 F_i^iso", 24, "teal", False, "middle")
    s.arrow([(1103, 539), (1292, 539), (1292, 431)], "teal")
    product(s, *p["multiply"], radius=28)
    s.text(1253, 445, "逐株融合", 22, "muted", False, "end")
    s.arrow([(1328, 398), (1364, 398)], "orange")
    s.node(p["out"], "Σ  总阻力", "F̂ = Σ c_i F_i^iso", "orange", 26)
    s.text(416, 638, "物理支路固定；网络通过群体总阻力监督学习。", 23, "muted")
    s.line(48, 682, 1552, 682, "border", 1.5)
    s.panel(55, 726, "b", "空间注意力内部", "8 头并行；每头 32 维")
    attention_detail(s, p["attention"])
    s.line(1050, 711, 1050, 1077, "border", 1.5)
    s.panel(1081, 726, "c", "层内信息更新")
    # 纵向列出两条残差更新方程，比在窄栏中塞入整条框图更易阅读。
    s.node((1111, 782, 370, 65), "条件归一化 → Attention", "RoPE + 相对 Value + 方向屏蔽", title_size=23)
    s.arrow([(1296, 852), (1296, 879)], "blue")
    s.text(1296, 914, "h′ = h + Dropout(Attention)", 23, "ink", False, "middle", 420)
    s.node((1111, 950, 370, 65), "条件归一化 → FFN", "256→1024→256 · GELU", title_size=23)
    s.arrow([(1296, 1018), (1296, 1040)], "blue")
    s.text(1296, 1073, "h_out = h′ + FFN", 25, "ink", False, "middle")
    legend(s, 1110)
    return s


def version_d():
    """D：近黑白横版，将复杂度集中在下方机制插图，适合版面受限的论文。"""
    p = LAYOUTS["D"]
    s = Scene(*p["size"], "D｜极简横版", monochrome=True)
    s.header("物理引导的空间关系 Transformer", "逐株信息 → 条件空间交互 → 正系数修正 → 群体总阻力")
    plant_array(s, p["input"], title=False)
    s.text(190, 363, "p_i、θ_i、EI_i；U、θ", 23, "ink", False, "middle")
    s.node(p["enc"], "逐株编码", "3→128→256", title_size=26)
    network_stack(s, p["stack"], "空间交互")
    s.node(p["head"], "正系数 c_i", "MLP → clip → exp", "orange", 26)
    for left, right in ((325, 377), (589, 664), (954, 1030)):
        s.arrow([(left, 227), (right, 227)])
    product(s, 1367, 227, 25)
    s.arrow([(1267, 227), (1334, 227)])
    s.arrow([(1400, 227), (1463, 227)])
    s.node(p["out"], "F̂ = Σ c_i F_i^iso", "有效植株求和", "orange", 28)
    s.node(p["phys"], "单株参考力 F_i^iso", "固定物理模型", "teal", 24)
    s.arrow([(325, 320), (352, 320), (352, 389), (676, 389)], "teal")
    s.text(374, 423, "原始 U、θ_i、EI_i、几何参数", 21, "teal")
    s.arrow([(933, 389), (1367, 389), (1367, 260)], "teal")
    s.text(1110, 420, "物理参考支路", 22, "teal")
    s.text(690, 130, "g → FiLM（每层）", 20, "muted")
    s.arrow([(325, 299), (645, 299), (645, 285), (666, 285)], "muted", 1.8, True)
    s.text(505, 331, "位置 → 空间关系", 21, "muted")
    s.line(48, 467, 1752, 467, "border", 1.5)
    s.panel(55, 513, "a", "单层结构与残差连接")
    mini_block(s, p["block"])
    s.line(1206, 507, 1206, 775, "border", 1.5)
    s.panel(1242, 513, "b", "空间信息注入")
    relative_pair(s, 1288, 583, 119)
    mask(s, 1567, 552, 25)
    s.text(1247, 728, "Q/K：2D RoPE", 23, "ink", True)
    s.text(1247, 765, "V：FiLM(V) + FiLM(r_ij)", 23, "muted")
    s.text(55, 813, "d = 256  ·  4 层  ·  8 头  ·  FFN = 1024  ·  Dropout = 0.05", 22, "muted")
    return s


def make_contact(output, stems):
    """制作四版对照图；只是预览，正式交付依然为独立矢量文件。"""
    tile_w, tile_h = DEFAULT_CONTACT_WIDTH//2, 620
    image = Image.new("RGB", (tile_w*2, tile_h*2), "#EDF1F5")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(DEFAULT_FONT_ROOT / "msyhbd.ttc"), 29)
    subtitles = ["A  双层总览 · 信息最完整", "B  三联分图 · 物理与学习并列",
                 "C  双路径融合 · 机制最突出", "D  极简横版 · 版面最紧凑"]
    for i, stem in enumerate(stems):
        x, y = (i%2)*tile_w, (i//2)*tile_h
        draw.text((x+26, y+22), subtitles[i], font=font, fill="#182C40")
        img = Image.open(output / (stem+".png")).convert("RGB")
        img.thumbnail((tile_w-34, tile_h-87), Image.Resampling.LANCZOS)
        image.paste(img, (x+(tile_w-img.width)//2, y+78+(tile_h-87-img.height)//2))
    image.save(output / "四版总览.png")


def main():
    """命令行入口：可指定输出目录、PDF物理宽度和预览倍数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="矢量主图输出目录")
    parser.add_argument("--pdf-width-mm", type=float, default=DEFAULT_PDF_WIDTH_MM, help="PDF页面宽度，毫米")
    parser.add_argument("--preview-scale", type=float, default=DEFAULT_PREVIEW_SCALE, help="PNG相对逻辑画布的缩放倍数")
    args = parser.parse_args()
    stems = ["A_双层总览", "B_三联分图", "C_双路径融合", "D_极简横版"]
    results = []
    for create, stem in zip((version_a, version_b, version_c, version_d), stems):
        result = create().save(args.output, stem, args.pdf_width_mm, args.preview_scale)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    make_contact(args.output, stems)
    results.append({"missing_glyphs": sorted(FONTS.missing)})
    (args.output / "矢量检查.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
