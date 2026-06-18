# -*- coding: utf-8 -*-
"""
style_report.py — 期刊级中文图表统一样式（matplotlib）。

设计契约（所有图共享）：
- 中文字体：WenQuanYi Micro Hei（文泉驿微米黑，系统已装）；拉丁/数字回退 DejaVu Sans。
- 可编辑文本导出：svg.fonttype='none'，pdf.fonttype=42。
- 统一方法配色族（跨所有面板一致）：解析基线=中性冷色，学习型=信号暖色，
  rl_dr=主角(深红)，sac=失败(灰紫)。绿/红保留给"增益/退化"方向性语义。
- 去 chartjunk：去上/右脊，细脊线，浅网格，无边框图例。
- 矢量优先：每图导出 pdf + svg + 600dpi png。

用法：
    from style_report import apply_style, PALETTE, METHOD_LABELS, METHOD_ORDER, save_pub
    apply_style()
    ... 画图，用 METHOD_LABELS[m] 作图例、PALETTE[m] 作颜色 ...
    save_pub(fig, 'figures/xxx')
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

_WQY_CANDIDATES = [
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
]
_CJK_NAME = 'WenQuanYi Micro Hei'


def _register_cjk():
    """注册系统 WQY 字体并返回其族名；找不到则返回 None。"""
    name = None
    for path in _WQY_CANDIDATES:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                name = fm.FontProperties(fname=path).get_name()
            except Exception:
                pass
            if name:
                break
    return name


# 统一方法配色族（low-saturation，色盲友好；rl_dr 主角深红，sac 失败灰紫）
PALETTE = {
    'prior':    '#8c8c8c',   # 中性灰 — 解析基线(GJM 先验)
    'ff':       '#3b75af',   # 冷蓝 — 前馈
    'ff_lpf':   '#6fb0d6',   # 浅蓝 — 前馈+低通
    'rl_clean': '#4c9f70',   # 绿 — RL(无DR)
    'rl_dr':    '#c8423a',   # 深红 — RL(域随机) 主角
    'bc':       '#d98a3d',   # 暖橙 — 行为克隆
    'sac':      '#7d6ba8',   # 灰紫 — SAC(off-policy 失败)
}

# 方法中文显示名（图例/坐标轴用）
METHOD_LABELS = {
    'prior':    '先验 GJM',
    'ff':       '前馈',
    'ff_lpf':   '前馈+低通',
    'rl_clean': 'RL(无DR)',
    'rl_dr':    'RL(域随机)',
    'bc':       '行为克隆 BC',
    'sac':      'SAC(off-policy)',
}

METHOD_ORDER = ['prior', 'ff', 'ff_lpf', 'rl_clean', 'rl_dr', 'bc', 'sac']

# 工况中文名
COND_LABELS = {'clean': '完美 ω（无噪声）', 'noise': 'ω 噪声 frac=0.4'}

_APPLIED = {'done': False}


def apply_style():
    """设置期刊级 rcParams（含中文字体）。幂等。"""
    cjk = _register_cjk()
    sans = ([cjk] if cjk else []) + ['DejaVu Sans', 'sans-serif']
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': sans,
        'axes.unicode_minus': False,      # 关键：负号不渲染成方框
        'svg.fonttype': 'none',           # SVG 文本可编辑
        'pdf.fonttype': 42,               # PDF TrueType 可编辑
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'lines.linewidth': 1.8,
        'legend.frameon': False,
        'axes.grid': True,
        'grid.color': '#e6e6e6',
        'grid.linewidth': 0.6,
        'figure.dpi': 120,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
    })
    _APPLIED['done'] = True
    return cjk


def color(m):
    return PALETTE.get(m, '#bbbbbb')


def label(m):
    return METHOD_LABELS.get(m, m)


def save_pub(fig, path_noext, dpi=600):
    """导出 pdf + svg + png(600dpi)。path_noext 不含扩展名。"""
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    for ext in ('pdf', 'svg'):
        fig.savefig(f'{path_noext}.{ext}', bbox_inches='tight')
    fig.savefig(f'{path_noext}.png', dpi=dpi, bbox_inches='tight')
