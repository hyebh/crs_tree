# -*- coding: utf-8 -*-
"""
三维散点圣诞树（单文件版，带动态粒子效果）
==========================================

只依赖两个基础库：numpy 和 matplotlib。运行方式：

    python christmas_tree_3d.py

如果没有安装依赖，先执行：

    pip install numpy matplotlib

运行后会打开一个可拖拽旋转、缩放的三维窗口：
    - 按住鼠标左键拖动：旋转视角
    - 滚动滚轮：缩放
    - 按住鼠标右键拖动：平移

动态粒子效果包括：
    - 雪花从上向下飘落，到底部后回到顶部循环
    - 金色光点围绕树缓慢上升
    - 装饰球和树顶星一闪一闪
    - 螺旋灯带有轻微呼吸效果

作者注释中说明了每个部件的画法，方便你按自己喜好调整颜色、数量和尺寸。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import itertools


# ---------------------------------------------------------------------------
# 全局开关
# ---------------------------------------------------------------------------

# 是否自动旋转。默认 False：你可以自己拖动旋转；
# 改成 True 后程序会像 MATLAB 版本一样缓慢自动旋转。
AUTO_ROTATE = False

# 是否开启动态粒子效果。默认 True；如果只想看静态树，改成 False。
PARTICLE_EFFECTS = True

# 固定随机种子，让每次运行生成的树外形一致；改成 None 则每次随机。
RANDOM_SEED = 20251225


# ---------------------------------------------------------------------------
# 树的几何参数（可自由修改）
# ---------------------------------------------------------------------------

TREE_HEIGHT = 3.0      # 树冠高度
TREE_RADIUS = 1.05     # 树冠底部半径
TRUNK_HEIGHT = 0.55    # 树干高度
TRUNK_RADIUS = 0.18    # 树干半径


# ---------------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------------

BG_COLOR = "#0b1026"       # 深蓝色夜空背景
SNOW_COLOR = "#dbe9ff"     # 雪花：偏白的淡蓝
TRUNK_COLOR = "#8b5a2b"    # 树干：棕色
STAR_COLOR = "#ffd24d"     # 树顶星：金色
GARLAND_COLOR = "#ffb347"  # 螺旋灯带：橙色
ORNAMENT_COLORS = [        # 装饰球：红、金、蓝、橙、淡紫
    "#ff4d4d",
    "#ffd24d",
    "#4da6ff",
    "#ff8c42",
    "#e6c8ff",
]


def cone_surface_points(rng, n_rings=48, n_points_per_ring=80):
    """生成树冠圆锥表面上的散点。

    思路：按高度 z 从下到上分成若干圈，每圈半径随高度线性缩小，
    再给每个点加一点随机抖动，避免出现明显的“一圈一圈”网格感。
    """
    z = np.linspace(0.03, TREE_HEIGHT, n_rings)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points_per_ring, endpoint=False)

    Z, Theta = np.meshgrid(z, theta)
    radius = TREE_RADIUS * (1.0 - Z / TREE_HEIGHT)

    x = radius * np.cos(Theta)
    y = radius * np.sin(Theta)

    # 加一点随机抖动，让散点看起来更自然
    x = x + rng.normal(0.0, 0.018, size=x.shape)
    y = y + rng.normal(0.0, 0.018, size=y.shape)
    z = Z + rng.normal(0.0, 0.018, size=Z.shape)

    return x.ravel(), y.ravel(), z.ravel()


def cone_fill_points(rng, n_points=2600):
    """在圆锥内部随机填充散点，让树看起来更饱满。

    对半径取 sqrt(u) 可以让点在圆盘内均匀分布，
    而不是集中在圆心附近。
    """
    z = rng.uniform(0.0, TREE_HEIGHT, n_points)
    u = rng.uniform(0.0, 1.0, n_points)
    radius = TREE_RADIUS * (1.0 - z / TREE_HEIGHT) * np.sqrt(u)
    theta = rng.uniform(0.0, 2.0 * np.pi, n_points)

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)

    return x, y, z


def trunk_points(rng, n_rings=7, n_points_per_ring=40):
    """生成圆柱形树干散点。"""
    z = np.linspace(-TRUNK_HEIGHT, 0.0, n_rings)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points_per_ring, endpoint=False)

    Z, Theta = np.meshgrid(z, theta)
    x = TRUNK_RADIUS * np.cos(Theta) + rng.normal(0.0, 0.006, size=Z.shape)
    y = TRUNK_RADIUS * np.sin(Theta) + rng.normal(0.0, 0.006, size=Z.shape)

    return x.ravel(), y.ravel(), Z.ravel()


def ornament_points(rng, n_ornaments=90):
    """在树冠表面随机放置彩色装饰球。"""
    z = rng.uniform(0.25, TREE_HEIGHT - 0.12, n_ornaments)
    surface_radius = TREE_RADIUS * (1.0 - z / TREE_HEIGHT)
    radius = surface_radius * 1.02 + 0.025  # 稍微突出树面一点
    theta = rng.uniform(0.0, 2.0 * np.pi, n_ornaments)

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    colors = rng.choice(ORNAMENT_COLORS, size=n_ornaments)
    sizes = rng.uniform(14, 34, n_ornaments)

    return x, y, z, colors, sizes


def garland_points(n_turns=7, n_points=800):
    """生成一条沿树冠表面螺旋缠绕的灯带。"""
    t = np.linspace(0.0, n_turns * 2.0 * np.pi, n_points)
    z = TREE_HEIGHT * (t - t.min()) / (t.max() - t.min())
    radius = TREE_RADIUS * (1.0 - z / TREE_HEIGHT) * 1.025

    x = radius * np.cos(t)
    y = radius * np.sin(t)

    return x, y, z


def star_points(rng):
    """生成树顶的金色五角星。

    先构造二维五角星轮廓（外顶点 + 内顶点交替），
    再做两个略有高度差的副本，并填充一些内部散点，
    这样看起来是一个有厚度的立体星星。
    """
    n_arms = 5
    outer = 0.34
    inner = 0.14
    points_per_edge = 14

    # 交替存放外顶点和内顶点的 (角度, 半径)
    vertices = []
    for i in range(2 * n_arms):
        radius = outer if i % 2 == 0 else inner
        angle = -np.pi / 2.0 + i * np.pi / n_arms
        vertices.append((angle, radius))

    # 在相邻顶点之间插值，得到平滑的星形轮廓
    outline = []
    for i, (angle_a, radius_a) in enumerate(vertices):
        angle_b, radius_b = vertices[(i + 1) % len(vertices)]
        for f in np.linspace(0.0, 1.0, points_per_edge, endpoint=False):
            angle = angle_a + (angle_b - angle_a) * f
            radius = radius_a + (radius_b - radius_a) * f
            outline.append((radius * np.cos(angle), radius * np.sin(angle)))
    outline = np.asarray(outline)

    # 星体内部填充点
    n_fill = 180
    u = rng.uniform(0.0, 1.0, n_fill)
    angle = rng.uniform(0.0, 2.0 * np.pi, n_fill)
    fill_radius = outer * np.sqrt(u)
    fill_x = fill_radius * np.cos(angle)
    fill_y = fill_radius * np.sin(angle)

    star_z = TREE_HEIGHT + 0.12
    x = np.concatenate([outline[:, 0], outline[:, 0], fill_x])
    y = np.concatenate([outline[:, 1], outline[:, 1], fill_y])
    z = np.concatenate([
        np.full(len(outline), star_z),
        np.full(len(outline), star_z + 0.07),
        np.full(n_fill, star_z + 0.035),
    ])

    return x, y, z


def snow_points(rng, n_points=520):
    """在树周围的空间随机生成雪花。"""
    x = rng.uniform(-2.6, 2.6, n_points)
    y = rng.uniform(-2.6, 2.6, n_points)
    z = rng.uniform(-0.65, TREE_HEIGHT + 1.2, n_points)

    # 把落在树干和树冠内部、会被挡住的点剔除掉，
    # 让雪花只出现在树的周围和空中。
    tree_radius_at_z = TREE_RADIUS * np.maximum(1.0 - z / TREE_HEIGHT, 0.0)
    inside_cone = (z >= 0.0) & (z <= TREE_HEIGHT) & (np.hypot(x, y) < tree_radius_at_z * 1.05)
    inside_trunk = (z < 0.0) & (z > -TRUNK_HEIGHT) & (np.hypot(x, y) < TRUNK_RADIUS * 1.5)

    keep = ~(inside_cone | inside_trunk)
    x, y, z = x[keep], y[keep], z[keep]

    sizes = rng.uniform(2, 10, size=len(x))
    return x, y, z, sizes


def ground_points(rng, n_points=420):
    """生成树脚下的一层雪地散点。"""
    radius = rng.uniform(0.0, 2.5, n_points)
    theta = rng.uniform(0.0, 2.0 * np.pi, n_points)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = np.full(n_points, -TRUNK_HEIGHT - 0.02)
    return x, y, z


def floating_spark_points(rng, n_points=130):
    """生成围绕树缓慢上升的金色光点。

    每个光点返回初始坐标、上升速度、大小和相位，
    动画循环里会让它们像萤火虫一样盘旋上升。
    """
    x = rng.uniform(-1.9, 1.9, n_points)
    y = rng.uniform(-1.9, 1.9, n_points)
    z = rng.uniform(-0.6, TREE_HEIGHT + 0.2, n_points)
    speeds = rng.uniform(0.006, 0.024, n_points)
    sizes = rng.uniform(3, 10, n_points)
    phases = rng.uniform(0.0, 2.0 * np.pi, n_points)
    return x, y, z, speeds, sizes, phases


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    # 创建画布和三维坐标轴
    fig = plt.figure(figsize=(10, 9), facecolor=BG_COLOR, dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG_COLOR)

    # ---- 树冠（绿色散点）---------------------------------------------------
    sx, sy, sz = cone_surface_points(rng)
    fx, fy, fz = cone_fill_points(rng)
    tree_x = np.concatenate([sx, fx])
    tree_y = np.concatenate([sy, fy])
    tree_z = np.concatenate([sz, fz])

    # 用高度 z 给树冠上色：底部深绿，顶部亮绿
    tree_scatter = ax.scatter(
        tree_x, tree_y, tree_z,
        c=tree_z, cmap="Greens", vmin=0.0, vmax=TREE_HEIGHT,
        s=5, alpha=0.92, depthshade=True,
    )

    # ---- 树干 ----------------------------------------------------------------
    tx, ty, tz = trunk_points(rng)
    trunk_scatter = ax.scatter(tx, ty, tz, c=TRUNK_COLOR, s=10, alpha=1.0, depthshade=True)

    # ---- 装饰球 ----------------------------------------------------------------
    ox, oy, oz, ocolors, osizes = ornament_points(rng)
    ornament_sizes = np.asarray(osizes, dtype=float)
    ornament_phases = rng.uniform(0.0, 2.0 * np.pi, len(ornament_sizes))
    ornament_scatter = ax.scatter(ox, oy, oz, c=ocolors, s=ornament_sizes, alpha=1.0, depthshade=True)

    # ---- 螺旋灯带 ----------------------------------------------------------------
    gx, gy, gz = garland_points()
    garland_sizes = np.full(len(gx), 5.0)
    garland_scatter = ax.scatter(gx, gy, gz, c=GARLAND_COLOR, s=garland_sizes, alpha=0.95, depthshade=True)

    # ---- 树顶星 ----------------------------------------------------------------
    stx, sty, stz = star_points(rng)
    star_sizes = rng.uniform(8.0, 16.0, len(stx))
    star_scatter = ax.scatter(stx, sty, stz, c=STAR_COLOR, s=star_sizes, alpha=1.0, depthshade=True)

    # ---- 雪花 ------------------------------------------------------------------
    snow_x, snow_y, snow_z, snow_sizes = snow_points(rng)
    snow_speeds = rng.uniform(0.006, 0.028, len(snow_x))
    snow_phases = rng.uniform(0.0, 2.0 * np.pi, len(snow_x))
    snow_drift = rng.uniform(0.003, 0.009, len(snow_x))
    snow_scatter = ax.scatter(snow_x, snow_y, snow_z, c=SNOW_COLOR, s=snow_sizes, alpha=0.7, depthshade=False)

    # ---- 地面 ------------------------------------------------------------------
    grx, gry, grz = ground_points(rng)
    ground_scatter = ax.scatter(grx, gry, grz, c=SNOW_COLOR, s=4, alpha=0.55, depthshade=False)

    # ---- 上升的金色光点 ----------------------------------------------------------
    spark_x, spark_y, spark_z, spark_speeds, spark_sizes, spark_phases = floating_spark_points(rng)
    spark_scatter = ax.scatter(spark_x, spark_y, spark_z, c="#fff2a8", s=spark_sizes, alpha=0.85, depthshade=False)

    # ---- 窗口外观 ----------------------------------------------------------------
    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(-2.35, 2.35)
    ax.set_zlim(-0.95, 4.05)
    ax.set_axis_off()

    # 隐藏坐标平面背景，只保留纯色夜空
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.06, 0.08, 0.18, 1.0))

    # 尽量保持真实长宽高比例（不同 matplotlib 版本接口略有差异）
    try:
        ax.set_box_aspect((1.0, 1.0, 1.08))
    except Exception:
        pass

    # 初始视角：俯仰 22 度，方位 -62 度
    ax.view_init(elev=22, azim=-62)

    # 顶部文字
    fig.text(
        0.5, 0.94, "Merry Christmas",
        ha="center", va="center",
        color=STAR_COLOR, fontsize=26, fontweight="bold",
    )
    fig.text(
        0.5, 0.90, "3D Scatter Christmas Tree",
        ha="center", va="center",
        color="#9fb8ff", fontsize=12,
    )

    # ---- 动画循环 ----------------------------------------------------------------
    # 粒子效果和自动旋转共用同一个计时器。动画对象必须被持有，
    # 否则会被 Python 垃圾回收，窗口打开后粒子就不会动了。
    if PARTICLE_EFFECTS or AUTO_ROTATE:
        def update(frame):
            # 这几个数组会在循环里被重新赋值，需要声明为外层变量
            nonlocal snow_x, snow_y, snow_z, spark_x, spark_y, spark_z

            if PARTICLE_EFFECTS:
                # 1) 雪花下落：z 减小，x/y 轻微左右摇摆
                snow_z -= snow_speeds
                snow_x += snow_drift * np.sin(frame * 0.05 + snow_phases)
                snow_y += snow_drift * np.cos(frame * 0.05 + snow_phases)

                # 落到地面以下的雪花，从树顶上方重新出现
                fallen = snow_z < -0.75
                n_fall = int(fallen.sum())
                if n_fall:
                    snow_x[fallen] = rng.uniform(-2.4, 2.4, n_fall)
                    snow_y[fallen] = rng.uniform(-2.4, 2.4, n_fall)
                    snow_z[fallen] = rng.uniform(TREE_HEIGHT, TREE_HEIGHT + 0.8, n_fall)

                snow_scatter.set_offsets(np.column_stack((snow_x, snow_y)))
                snow_scatter.set_3d_properties(snow_z, "z")
                snow_scatter.set_alpha(0.55 + 0.20 * np.sin(frame * 0.06))

                # 2) 装饰球闪烁：每个球亮度、大小按自己的相位变化
                twinkle = 0.55 + 0.45 * np.sin(frame * 0.09 + ornament_phases)
                ornament_scatter.set_sizes(ornament_sizes * (0.7 + 0.6 * twinkle))
                ornament_scatter.set_alpha(0.75 + 0.25 * np.sin(frame * 0.09))

                # 3) 螺旋灯带呼吸
                garland_scatter.set_alpha(0.75 + 0.25 * np.sin(frame * 0.05))

                # 4) 树顶星脉冲
                pulse = 0.82 + 0.35 * np.sin(frame * 0.10)
                star_scatter.set_sizes(star_sizes * pulse)
                star_scatter.set_alpha(float(np.clip(pulse, 0.35, 1.0)))

                # 5) 金色光点盘旋上升，到顶部后回到地面
                spark_z += spark_speeds
                spark_x += 0.012 * np.sin(frame * 0.04 + spark_phases)
                spark_y += 0.012 * np.cos(frame * 0.04 + spark_phases)

                wrapped = spark_z > TREE_HEIGHT + 0.5
                n_wrap = int(wrapped.sum())
                if n_wrap:
                    spark_x[wrapped] = rng.uniform(-1.9, 1.9, n_wrap)
                    spark_y[wrapped] = rng.uniform(-1.9, 1.9, n_wrap)
                    spark_z[wrapped] = -0.6

                spark_scatter.set_offsets(np.column_stack((spark_x, spark_y)))
                spark_scatter.set_3d_properties(spark_z, "z")
                spark_scatter.set_alpha(0.55 + 0.30 * np.sin(frame * 0.07))

            if AUTO_ROTATE:
                ax.view_init(elev=22, azim=-62 + frame * 360.0 / 720.0)

            # blit=False 时返回值不是必须的，但保留便于以后调优
            return snow_scatter, spark_scatter, ornament_scatter, garland_scatter, star_scatter

        # itertools.count() 让动画一直运行，直到关闭窗口
        anim = FuncAnimation(fig, update, frames=itertools.count(), interval=40, blit=False)
        globals()["_christmas_tree_anim"] = anim

    plt.show()


if __name__ == "__main__":
    main()
