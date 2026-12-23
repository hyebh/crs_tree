"""
独立的 3D 散点圣诞树：粉色流光、上升灯环、粒子爱心与祝福文字。

运行：
    python standalone_christmas_tree.py

常用参数：
    python standalone_christmas_tree.py --speed 10 --fps 60
    python standalone_christmas_tree.py --points 60000 --save tree.png --no-show
    python standalone_christmas_tree.py --no-rotate

交互：
    左键拖动       平滑旋转视角（拖动时暂停自旋转）
    滚轮/右键拖动  平滑缩放
    空格           开启/暂停自旋转；暂停后保留粒子动画
    R              平滑回到初始视角
    +/-            调整自旋转速度
    右下退出按钮   关闭程序（也可按 Esc 退出）

依赖：
    python -m pip install numpy matplotlib

说明：使用 numpy 做三维透视投影、matplotlib 做轻量粒子绘制。
本文件不读取或导入同目录的任何其他文件。
"""

import argparse
import os
import time

try:
    import matplotlib

    # 统一后端：不依赖 Qt，避免打包后与源码窗口布局/工具栏行为不同。
    # 若外部显式指定了无界面后端（如测试用的 Agg），则尊重该设置。
    if os.environ.get("MPLBACKEND", "").lower() not in (
        "agg", "pdf", "svg", "ps", "cairo",
    ):
        matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    # 关闭 matplotlib 默认导航工具栏（Home/前进/保存那一条），它会让全屏画布变形。
    plt.rcParams["toolbar"] = "none"
    import numpy as np
    from matplotlib.animation import FuncAnimation
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.textpath import TextPath
    from matplotlib.widgets import Button
except ImportError as exc:
    raise SystemExit(
        "缺少绘图依赖，请先执行：python -m pip install numpy matplotlib"
    ) from exc


class SafeFuncAnimation(FuncAnimation):
    """在 canvas 尚不支持 blit（restore_region）时自动降级为非 blit 的动画。

    TkAgg 全屏切换瞬间 canvas 可能短暂退化为裸 FigureCanvasBase，
    此时 blit=True 会在首帧触发 AttributeError；本子类在每帧前检查
    canvas 是否具备 restore_region，不具备则临时按非 blit 方式绘制。
    """

    def _pre_draw(self, framedata, blit):
        canvas = getattr(self._fig, "canvas", None)
        if blit and (
            canvas is None or not hasattr(canvas, "restore_region")
        ):
            blit = False
        return super()._pre_draw(framedata, blit)


BACKGROUND = "#000000"
INITIAL_ELEV = 9.0
INITIAL_AZIM = -72.0
INITIAL_ZOOM = 1.00
LOOK_AT = np.array([0.0, 0.0, 5.15])
CAMERA_DISTANCE = 25.0

# ---------------------------------------------------------------------------
# 各粒子系统的数量参数，集中在此处调整。
#   QUALITY = 1.0  表示交互模式（默认，追求流畅）；
#   QUALITY > 1.0  表示动画展示模式（更高画面质量，粒子更密，帧率可略低）。
# ---------------------------------------------------------------------------
QUALITY = 1.0  # 由 --quality 参数覆盖；1.0=交互，2.0=高画质

FLOAT_COUNT = 400            # 漂浮辉点数量
FLOW_STREAMS = 20            # 溢彩流光束数
FLOW_TRAIL = 30              # 每束拖尾粒子数
BELT_TRACKS = 3              # 灯带螺旋条数
BELT_POINTS = 400            # 每条螺旋的粒子数
HEART_COUNT = 520            # 爱心粒子数
TEXT_COUNT = 2000            # 文字粒子数
INTERACTIVE_TREE_CAP = 30000  # 交互模式树冠粒子数上限

PALETTE = np.array(
    [
        [1.00, 0.88, 0.95],  # 淡粉白
        [1.00, 0.97, 1.00],  # 亮白
        [0.91, 0.88, 1.00],  # 淡紫白
        [1.00, 0.76, 0.86],  # 少量暖粉
    ],
    dtype=float,
)

# 向下流光统一为粉色，仅以深浅和冷暖变化保留层次感。
FLOW_PALETTE = np.array(
    [
        [1.00, 0.34, 0.58],  # 玫瑰粉
        [1.00, 0.48, 0.70],  # 亮粉
        [1.00, 0.60, 0.78],  # 浅粉
        [1.00, 0.40, 0.66],  # 桃粉
        [0.95, 0.52, 0.76],  # 紫调粉
        [1.00, 0.68, 0.82],  # 樱粉
    ],
    dtype=float,
)


def generate_tree(rng, point_count):
    """生成层叠、向外下垂的三维枝叶散点。"""
    tier_heights = np.array(
        [1.00, 1.78, 2.56, 3.34, 4.12, 4.90, 5.66, 6.40,
         7.12, 7.82, 8.48, 9.10, 9.66],
        dtype=float,
    )
    tier_radii = np.array(
        [3.78, 3.47, 3.17, 2.89, 2.61, 2.34, 2.07, 1.81,
         1.55, 1.29, 1.03, 0.76, 0.48],
        dtype=float,
    )
    tier_count = len(tier_heights)

    weights = tier_radii ** 1.35
    weights /= weights.sum()
    tiers = rng.choice(tier_count, size=point_count, p=weights)
    heights = tier_heights[tiers]
    radii = tier_radii[tiers]

    # t=0 靠近树干，t=1 位于枝条末端。
    t = rng.uniform(0.015, 1.0, point_count) ** 0.56
    cloud_angles = rng.uniform(0.0, 2.0 * np.pi, point_count)
    branch_count = 22
    branch_ids = rng.integers(0, branch_count, point_count)
    tier_phases = rng.uniform(0.0, 2.0 * np.pi, tier_count)
    branch_angles = (
        2.0 * np.pi * branch_ids / branch_count
        + tier_phases[tiers]
        + rng.normal(0.0, 0.045 + 0.045 * t, point_count)
    )
    on_branch = rng.random(point_count) < 0.48
    angles = np.where(on_branch, branch_angles, cloud_angles)

    # 不同方向的长度变化和噪声形成参差的杉树外缘。
    edge_wave = (
        1.0
        + 0.075 * np.sin(7.0 * angles + tier_phases[tiers])
        + 0.040 * np.sin(13.0 * angles - 0.7 * tier_phases[tiers])
    )
    radial_noise = rng.normal(0.0, 0.025 + 0.035 * t, point_count)
    r = np.maximum(radii * t * edge_wave + radial_noise, 0.0)
    branch_offsets = rng.normal(0.0, 0.14, (tier_count, branch_count))

    # 根部稍高、末端下垂；每根枝条具有不同的高低偏移。
    z = (
        heights
        + 0.43
        - 0.76 * t ** 1.38
        + branch_offsets[tiers, branch_ids] * t
        + 0.055 * np.sin(10.0 * t + 5.0 * angles) * t
        + rng.normal(0.0, 0.085 + 0.080 * t, point_count)
    )
    x = r * np.cos(angles)
    y = r * np.sin(angles)

    # 柔软的小尖顶。
    tip_count = max(350, point_count // 35)
    tip_z = rng.uniform(9.72, 10.55, tip_count)
    tip_r_max = 0.36 * (10.62 - tip_z) / (10.62 - 9.72)
    tip_r = tip_r_max * np.sqrt(rng.random(tip_count))
    tip_angle = rng.uniform(0.0, 2.0 * np.pi, tip_count)
    tip_x = tip_r * np.cos(tip_angle) + rng.normal(0.0, 0.018, tip_count)
    tip_y = tip_r * np.sin(tip_angle) + rng.normal(0.0, 0.018, tip_count)

    return np.column_stack(
        (
            np.concatenate([x, tip_x]),
            np.concatenate([y, tip_y]),
            np.concatenate([z, tip_z]),
        )
    )


def particle_style(rng, count):
    """生成有细微差异的粒子颜色和粒径。"""
    choices = rng.choice(4, size=count, p=[0.46, 0.34, 0.15, 0.05])
    brightness = rng.uniform(0.68, 1.0, (count, 1))
    colors = np.clip(PALETTE[choices] * brightness, 0.0, 1.0)
    sizes = np.clip(rng.lognormal(-0.25, 0.42, count), 0.25, 2.4)
    return choices, colors, sizes


def project_points(points, elev, azim, zoom):
    """将世界三维坐标投影到相机平面；返回 matplotlib 使用的二维坐标。"""
    az = np.deg2rad(azim)
    el = np.deg2rad(elev)
    view = np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    )
    forward = -view
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    relative = points - LOOK_AT
    depth = CAMERA_DISTANCE + relative @ forward
    perspective = zoom * CAMERA_DISTANCE / np.maximum(depth, 5.0)
    screen_x = (relative @ right) * perspective
    screen_y = (relative @ up) * perspective
    return screen_x, screen_y


def make_particle_text(rng, text, count):
    """把文字轮廓内部随机填充为粒子，不依赖外部图片或字体文件。"""
    path = TextPath(
        (0.0, 0.0), text, size=1.0,
        prop=FontProperties(family="DejaVu Sans", weight="bold"),
    )
    bounds = path.get_extents()
    accepted = []
    accepted_count = 0
    # 拒绝采样只保留字形内部点；批次处理比逐点判断更快。
    while accepted_count < count:
        candidates = np.column_stack(
            (
                rng.uniform(bounds.x0, bounds.x1, count),
                rng.uniform(bounds.y0, bounds.y1, count),
            )
        )
        inside = candidates[path.contains_points(candidates)]
        accepted.append(inside)
        accepted_count += len(inside)
    points = np.concatenate(accepted)[:count]

    # 文字放在底部空白区，保持屏幕正向，不随三维相机旋转。
    scale = 7.2 / bounds.width
    x = (points[:, 0] - (bounds.x0 + bounds.x1) * 0.5) * scale
    y = -6.15 + (points[:, 1] - bounds.y0) * scale
    return x, y


def make_point_layer(
    ax, color, size, alpha, glow_size=None, glow_alpha=0.04, animated=False
):
    """创建快速的点线图层；Line2D 比大量三维散点更适合逐帧绘制。"""
    common = {
        "linestyle": "None",
        "marker": ".",
        "markeredgecolor": color,
        "markeredgewidth": 0.0,
        "animated": animated,
    }
    glow = None
    if glow_size is not None:
        glow = Line2D(
            [], [], markerfacecolor=color, markersize=glow_size,
            alpha=glow_alpha, **common,
        )
        ax.add_line(glow)
    core = Line2D(
        [], [], markerfacecolor=color, markersize=size, alpha=alpha, **common
    )
    ax.add_line(core)
    return glow, core


def build_figure(point_count, seed, interactive=False):
    """建立三维场景数据及轻量图层。"""
    rng = np.random.default_rng(seed)
    tree_points = generate_tree(rng, point_count)
    choices, colors, sizes = particle_style(rng, len(tree_points))

    # 每种颜色再分成大小两组，兼顾视觉细节和绘制速度。
    large = sizes > np.median(sizes)
    tree_groups = choices * 2 + large.astype(int)

    # 背景微尘。
    dust_count = 240 if interactive else 520
    dust = np.column_stack(
        (
            rng.uniform(-4.7, 4.7, dust_count),
            rng.uniform(-4.7, 4.7, dust_count),
            rng.uniform(0.3, 11.0, dust_count),
        )
    )

    # 树下粉色光晕。
    ground_count = int(3400 * (0.55 if interactive else 1.0))
    ground_angles = rng.uniform(0.0, 2.0 * np.pi, ground_count)
    ground_radii = np.clip(rng.gamma(2.0, 0.47, ground_count), 0.0, 3.8)
    ground = np.column_stack(
        (
            ground_radii * np.cos(ground_angles),
            ground_radii * np.sin(ground_angles),
            rng.normal(0.16, 0.035, ground_count),
        )
    )

    # 树干底端的暖白光。
    base_count = int(800 * (0.55 if interactive else 1.0))
    base = np.column_stack(
        (
            rng.normal(0.0, 0.22, base_count),
            rng.normal(0.0, 0.22, base_count),
            np.abs(rng.normal(0.24, 0.16, base_count)),
        )
    )

    # 每项：三维坐标、颜色、核心粒径、透明度、光晕粒径、光晕透明度。
    layer_specs = [
        (dust, [0.83, 0.78, 0.92], 0.55, 0.25, None, 0.0),
        (ground, [1.0, 0.48, 0.66], 0.85, 0.30, 3.8, 0.035),
        (base, [1.0, 0.90, 0.82], 0.90, 0.40, 4.2, 0.040),
    ]
    for group in range(8):
        points = tree_points[tree_groups == group]
        color = PALETTE[group // 2] * 0.94
        is_large = group % 2
        layer_specs.append(
            (
                points,
                color,
                1.30 if is_large else 0.78,
                0.80,
                None,
                0.0,
            )
        )

    fig = plt.figure(
        figsize=(8.0, 10.0),
        dpi=90 if interactive else 120,
        facecolor=BACKGROUND,
    )
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-7.2, 7.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    # 兜底隐藏工具栏：防止打包后 matplotlibrc 不同导致底部多出工具栏挤压画布。
    for toolbar in (
        getattr(fig.canvas, "toolbar", None),
        getattr(fig.canvas.manager, "toolbar", None)
        if getattr(fig.canvas, "manager", None) is not None
        else None,
    ):
        if toolbar is not None:
            try:
                toolbar.setVisible(False)
            except Exception:
                pass

    all_points = []
    layers = []
    artists = []
    cursor = 0
    for points, color, size, alpha, glow_size, glow_alpha in layer_specs:
        count = len(points)
        all_points.append(points)
        glow, core = make_point_layer(
            ax, color, size, alpha, glow_size, glow_alpha, animated=interactive
        )
        layer = {
            "slice": slice(cursor, cursor + count),
            "glow": glow,
            "core": core,
        }
        layers.append(layer)
        if glow is not None:
            artists.append(glow)
        artists.append(core)
        cursor += count

    # 所有树冠共用一个光晕层，避免为八个颜色组重复绘制大面积光点。
    tree_data_start = len(dust) + len(ground) + len(base)
    global_glow = Line2D(
        [], [], linestyle="None", marker=".", markersize=2.8,
        markerfacecolor=[1.0, 0.90, 0.95], markeredgecolor=[1.0, 0.90, 0.95],
        markeredgewidth=0.0, alpha=0.040, animated=interactive,
    )
    ax.add_line(global_glow)
    artists.append(global_glow)

    scene = {
        "ax": ax,
        "points": np.concatenate(all_points),
        "layers": layers,
        "global_glow": global_glow,
        "tree_glow_slice": slice(tree_data_start, tree_data_start + len(tree_points)),
        "artists": artists,
        "tree_points": tree_points,
    }
    draw_static_layers(scene, INITIAL_ELEV, INITIAL_AZIM, INITIAL_ZOOM)
    return fig, scene


def draw_static_layers(scene, elev, azim, zoom):
    """一次投影全部静态粒子，再分组更新，避免重复计算相机矩阵。"""
    x, y = project_points(scene["points"], elev, azim, zoom)
    for layer in scene["layers"]:
        part = layer["slice"]
        layer["core"].set_data(x[part], y[part])
        if layer["glow"] is not None:
            layer["glow"].set_data(x[part], y[part])
    glow_part = scene["tree_glow_slice"]
    scene["global_glow"].set_data(x[glow_part], y[glow_part])


class TreeAnimator:
    """统一管理粒子、相机、自旋转和带阻尼的鼠标操作。"""

    def __init__(self, fig, scene, seed, speed=8.0, auto_rotate=True):
        self.fig = fig
        self.scene = scene
        self.ax = scene["ax"]
        self.speed = float(speed)
        self.auto_rotate = bool(auto_rotate)

        # 当前值用于绘制，目标值由鼠标/自旋转修改；二者之间做指数平滑。
        self.current_elev = INITIAL_ELEV
        self.current_azim = INITIAL_AZIM
        self.current_zoom = INITIAL_ZOOM
        self.target_elev = INITIAL_ELEV
        self.target_azim = INITIAL_AZIM
        self.target_zoom = INITIAL_ZOOM

        self.drag_button = None
        self.last_interaction = 0.0
        self.last_tick = time.perf_counter()
        self.start_time = self.last_tick

        self._create_particle_layers(scene["tree_points"], seed + 1)
        self.all_artists = self.scene["artists"] + list(self.dynamic_artists)
        self._connect_events()

    def _create_particle_layers(self, tree_points, seed):
        """只让少量辉点闪烁，主体粒子仅做低开销坐标投影。"""
        rng = np.random.default_rng(seed)

        # 1. 树冠上的闪烁高光。
        shimmer_count = min(420, len(tree_points))
        indices = rng.choice(len(tree_points), shimmer_count, replace=False)
        self.shimmer_points = tree_points[indices]
        self.shimmer = self.ax.scatter(
            np.zeros(shimmer_count), np.zeros(shimmer_count),
            s=np.ones(shimmer_count),
            c=np.tile(np.array([1.0, 0.94, 1.0]), (shimmer_count, 1)),
            alpha=0.90, edgecolors="none", animated=True,
        )
        self.shimmer_sizes = rng.uniform(0.8, 2.2, shimmer_count)
        self.shimmer_phase = rng.uniform(0.0, 2.0 * np.pi, shimmer_count)
        self.shimmer_rate = rng.uniform(1.4, 3.8, shimmer_count)

        # 2. 环绕树冠缓慢上升的漂浮辉点。
        count = int(FLOAT_COUNT * QUALITY)
        self.float_base_z = rng.uniform(0.0, 10.8, count)
        self.float_radius = rng.uniform(0.55, 1.12, count)
        self.float_angle = rng.uniform(0.0, 2.0 * np.pi, count)
        self.float_spin = rng.uniform(0.10, 0.32, count)
        self.float_rise = rng.uniform(0.10, 0.30, count)
        self.float_phase = rng.uniform(0.0, 2.0 * np.pi, count)
        self.float_rate = rng.uniform(1.0, 2.8, count)
        self.float_sizes = rng.uniform(0.8, 2.0, count)
        float_colors = np.tile(np.array([1.0, 0.82, 0.94]), (count, 1))

        self.float_glow = self.ax.scatter(
            np.zeros(count), np.zeros(count), s=np.ones(count),
            c=float_colors, alpha=0.055, edgecolors="none", animated=True,
        )
        self.float_core = self.ax.scatter(
            np.zeros(count), np.zeros(count), s=np.ones(count),
            c=float_colors, alpha=0.85, edgecolors="none", animated=True,
        )

        # 3. 沿树冠表面向下流动的粉色光带，每束由头亮尾淡的粒子拖尾组成。
        stream_count = int(FLOW_STREAMS * QUALITY)
        trail_count = int(FLOW_TRAIL * QUALITY)
        flow_count = stream_count * trail_count
        self.flow_stream = np.repeat(np.arange(stream_count), trail_count)
        self.flow_trail = np.tile(np.linspace(0.0, 1.0, trail_count), stream_count)
        self.flow_phase = rng.uniform(0.0, 1.0, stream_count)[self.flow_stream]
        self.flow_speed = rng.uniform(0.055, 0.085, stream_count)[self.flow_stream]
        stream_angles = (
            2.0 * np.pi * np.arange(stream_count) / stream_count
            + rng.uniform(-0.16, 0.16, stream_count)
        )
        self.flow_angle = stream_angles[self.flow_stream]
        self.flow_twist = rng.uniform(0.055, 0.105, stream_count)[self.flow_stream]
        self.flow_radius = rng.uniform(0.92, 1.06, stream_count)[self.flow_stream]
        self.flow_pulse_phase = rng.uniform(0.0, 2.0 * np.pi, stream_count)[self.flow_stream]
        flow_brightness = 0.72 + 0.28 * (1.0 - self.flow_trail)
        flow_colors = (
            FLOW_PALETTE[self.flow_stream % len(FLOW_PALETTE)]
            * flow_brightness[:, None]
        )
        self.flow_glow = self.ax.scatter(
            np.zeros(flow_count), np.zeros(flow_count), s=np.ones(flow_count),
            c=flow_colors, alpha=0.070, edgecolors="none", animated=True,
        )
        self.flow_core = self.ax.scatter(
            np.zeros(flow_count), np.zeros(flow_count), s=np.ones(flow_count),
            c=flow_colors, alpha=0.82, edgecolors="none", animated=True,
        )

        # 4. 相邻螺旋组成绕树灯带；灯带与爱心共用两个图层保证速度。
        tracks = int(BELT_TRACKS * QUALITY)
        points_per_track = int(BELT_POINTS * QUALITY)
        self.belt_count = tracks * points_per_track
        self.heart_count = int(HEART_COUNT * QUALITY)
        # 每条螺旋的径向/方位角偏移，与 belt_u 使用相同排列以正确广播。
        track_ids = np.arange(tracks)
        track_offsets = np.tile(track_ids - (tracks - 1) / 2.0, points_per_track)
        self.belt_u = np.tile(
            np.linspace(0.0, 1.0, points_per_track), tracks
        )
        belt_angle = (
            2.0 * np.pi * 6.5 * self.belt_u + track_offsets * 0.035
        )
        belt_z = 0.65 + 9.75 * self.belt_u
        belt_radius = (
            0.18 + 0.37 * (10.40 - belt_z)
            + track_offsets * 0.055
            + rng.normal(0.0, 0.010, self.belt_count)
        )
        self.belt_points = np.column_stack(
            (
                belt_radius * np.cos(belt_angle),
                belt_radius * np.sin(belt_angle),
                belt_z,
            )
        )
        self.belt_sizes = rng.uniform(0.9, 1.5, self.belt_count)

        heart_t = rng.uniform(0.0, 2.0 * np.pi, self.heart_count)
        heart_x = 16.0 * np.sin(heart_t) ** 3 / 18.0
        heart_y = (
            13.0 * np.cos(heart_t)
            - 5.0 * np.cos(2.0 * heart_t)
            - 2.0 * np.cos(3.0 * heart_t)
            - np.cos(4.0 * heart_t)
        ) / 18.0
        heart_fill = np.where(
            rng.random(self.heart_count) < 0.58,
            np.sqrt(rng.random(self.heart_count)),
            1.0,
        )
        self.heart_xy = np.column_stack((heart_x, heart_y)) * heart_fill[:, None]
        self.heart_sizes = rng.uniform(1.0, 2.4, self.heart_count)

        belt_colors = np.tile(
            np.array([1.0, 0.50, 0.70]), (self.belt_count, 1)
        )
        # 爱心直接采用树冠主体的同一组调色板。
        heart_choices = rng.choice(
            4, size=self.heart_count, p=[0.46, 0.34, 0.15, 0.05]
        )
        heart_colors = np.clip(
            PALETTE[heart_choices]
            * rng.uniform(0.72, 1.0, (self.heart_count, 1)),
            0.0, 1.0,
        )
        pulse_count = self.belt_count + self.heart_count
        pulse_colors = np.concatenate((belt_colors, heart_colors))
        self.pulse_glow = self.ax.scatter(
            np.zeros(pulse_count), np.zeros(pulse_count), s=np.zeros(pulse_count),
            c=pulse_colors, alpha=0.070, edgecolors="none", animated=True,
        )
        self.pulse_core = self.ax.scatter(
            np.zeros(pulse_count), np.zeros(pulse_count), s=np.zeros(pulse_count),
            c=pulse_colors, alpha=0.90, edgecolors="none", animated=True,
        )

        # 文字也是粒子层，初始隐藏，灯带充满后与爱心一起出现。
        text_x, text_y = make_particle_text(
            rng, "Merry Christmas Mum", int(TEXT_COUNT * QUALITY)
        )
        self.text_line = Line2D(
            text_x, text_y, linestyle="None", marker=".", markersize=1.25,
            color=[1.0, 0.62, 0.80], markeredgewidth=0.0,
            alpha=0.0, animated=True,
        )
        self.ax.add_line(self.text_line)
        # 下面的原始集合只用于在内存中计算各组粒子数据，不直接绘制。
        for layer in (
            self.float_glow, self.float_core,
            self.flow_glow, self.flow_core,
            self.pulse_glow, self.pulse_core,
            self.shimmer,
        ):
            layer.set_visible(False)
        core_colors = np.concatenate(
            (
                float_colors, flow_colors, pulse_colors,
                np.tile(np.array([1.0, 0.94, 1.0]), (shimmer_count, 1)),
            )
        )
        total_dynamic = len(core_colors)
        self.combined_glow = self.ax.scatter(
            np.zeros(total_dynamic), np.zeros(total_dynamic),
            s=np.zeros(total_dynamic), c=core_colors, alpha=0.065,
            edgecolors="none", animated=True,
        )
        self.combined_core = self.ax.scatter(
            np.zeros(total_dynamic), np.zeros(total_dynamic),
            s=np.zeros(total_dynamic), c=core_colors, alpha=0.88,
            edgecolors="none", animated=True,
        )
        self.dynamic_artists = (
            self.combined_glow, self.combined_core, self.text_line
        )

    def _connect_events(self):
        canvas = self.fig.canvas
        canvas.mpl_connect("button_press_event", self.on_press)
        canvas.mpl_connect("button_release_event", self.on_release)
        canvas.mpl_connect("motion_notify_event", self.on_motion)
        canvas.mpl_connect("scroll_event", self.on_scroll)
        canvas.mpl_connect("key_press_event", self.on_key)

    def on_press(self, event):
        if event.inaxes != self.ax or event.button not in (1, 2, 3):
            return
        self.drag_button = event.button
        self.drag_x = event.x
        self.drag_y = event.y
        self.drag_azim = self.target_azim
        self.drag_elev = self.target_elev
        self.drag_zoom = self.target_zoom
        self.last_interaction = time.perf_counter()

    def on_motion(self, event):
        if self.drag_button is None or event.x is None or event.y is None:
            return
        dx = event.x - self.drag_x
        dy = event.y - self.drag_y
        if self.drag_button == 1:
            self.target_azim = self.drag_azim - dx * 0.32
            self.target_elev = np.clip(self.drag_elev + dy * 0.24, -20.0, 70.0)
        else:
            self.target_zoom = np.clip(
                self.drag_zoom * np.exp(dy * 0.006), 0.65, 2.25
            )
        self.last_interaction = time.perf_counter()

    def on_release(self, event):
        if self.drag_button is not None:
            self.drag_button = None
            self.last_interaction = time.perf_counter()

    def on_scroll(self, event):
        if event.inaxes != self.ax:
            return
        self.target_zoom = np.clip(
            self.target_zoom * np.exp(0.13 * event.step), 0.65, 2.25
        )
        self.last_interaction = time.perf_counter()

    def on_key(self, event):
        if event.key in ("escape", "Esc"):
            plt.close(self.fig)
            return
        if event.key == " ":
            self.auto_rotate = not self.auto_rotate
            self.last_interaction = 0.0
            print("自旋转：" + ("开启" if self.auto_rotate else "暂停"))
        elif event.key in ("r", "R"):
            # 选择最短角度路径回到初始方位。
            delta = (INITIAL_AZIM - self.current_azim + 180.0) % 360.0 - 180.0
            self.target_azim = self.current_azim + delta
            self.target_elev = INITIAL_ELEV
            self.target_zoom = INITIAL_ZOOM
            self.last_interaction = time.perf_counter()
        elif event.key in ("+", "="):
            self.speed = min(30.0, self.speed + 1.0)
            print(f"自旋转速度：{self.speed:.1f} 度/秒")
        elif event.key in ("-", "_"):
            self.speed = max(1.0, self.speed - 1.0)
            print(f"自旋转速度：{self.speed:.1f} 度/秒")

    def _update_camera(self, now, dt):
        rotating = (
            self.auto_rotate
            and self.drag_button is None
            and now - self.last_interaction > 0.85
        )
        if rotating:
            # 按真实经过时间累加，帧率波动不会改变整体旋转速度。
            self.target_azim += self.speed * dt

        # 帧率无关的指数阻尼，让旋转和缩放平滑跟随目标值。
        blend = 1.0 - np.exp(-13.0 * dt)
        elev_delta = (self.target_elev - self.current_elev) * blend
        azim_delta = (self.target_azim - self.current_azim) * blend
        zoom_delta = (self.target_zoom - self.current_zoom) * blend
        self.current_elev += elev_delta
        self.current_azim += azim_delta
        self.current_zoom += zoom_delta

        camera_changed = (
            abs(elev_delta) + abs(azim_delta) + abs(zoom_delta) > 0.00001
        )
        if camera_changed:
            draw_static_layers(
                self.scene,
                self.current_elev,
                self.current_azim,
                self.current_zoom,
            )

    def _update_particles(self, elapsed):
        # 漂浮辉点沿螺旋缓慢上升，半径随高度收拢到树冠附近。
        z = 0.15 + (self.float_base_z + elapsed * self.float_rise) % 10.65
        angle = self.float_angle + elapsed * self.float_spin
        envelope = 0.38 + 0.34 * (10.8 - z)
        radius = self.float_radius * envelope
        floating = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
        x, y = project_points(
            floating, self.current_elev, self.current_azim, self.current_zoom
        )
        offsets = np.column_stack((x, y))
        self.float_core.set_offsets(offsets)
        self.float_glow.set_offsets(offsets)

        # 不同相位的正弦波让粒子自然明灭，而非整片同步闪烁。
        pulse = 0.5 + 0.5 * np.sin(elapsed * self.float_rate + self.float_phase)
        core_sizes = self.float_sizes * (0.45 + 3.0 * pulse ** 3)
        self.float_core.set_sizes(core_sizes)
        self.float_glow.set_sizes(3.0 + core_sizes * 5.0)

        # 溢彩流光：头部向下运动，后方拖尾位于更高处；两端淡出以隐藏循环接缝。
        flow_progress = (
            elapsed * self.flow_speed
            + self.flow_phase
            - self.flow_trail * 0.13
        ) % 1.0
        flow_z = 10.35 - 9.65 * flow_progress
        flow_angle = (
            self.flow_angle
            + self.flow_twist * (10.35 - flow_z)
            + 0.075 * np.sin(elapsed * 0.7 + self.flow_pulse_phase)
        )
        # 贴合树冠的上窄下宽轮廓，并随枝层产生轻微起伏。
        flow_radius = (
            (0.16 + 0.36 * (10.40 - flow_z)) * self.flow_radius
            + 0.045 * np.sin(flow_z * 7.5 + self.flow_angle)
        )
        flowing = np.column_stack(
            (
                flow_radius * np.cos(flow_angle),
                flow_radius * np.sin(flow_angle),
                flow_z,
            )
        )
        flow_x, flow_y = project_points(
            flowing, self.current_elev, self.current_azim, self.current_zoom
        )
        flow_offsets = np.column_stack((flow_x, flow_y))
        self.flow_core.set_offsets(flow_offsets)
        self.flow_glow.set_offsets(flow_offsets)

        trail_strength = (1.0 - self.flow_trail) ** 1.65
        end_fade = np.sin(np.pi * flow_progress) ** 0.45
        flow_pulse = 0.82 + 0.18 * np.sin(
            elapsed * 2.0 + self.flow_pulse_phase
        )
        flow_core_sizes = (
            (0.25 + 5.0 * trail_strength) * end_fade * flow_pulse
        )
        self.flow_core.set_sizes(flow_core_sizes)
        self.flow_glow.set_sizes((3.0 + flow_core_sizes * 5.5) * end_fade)

        # 一次性时序：4 秒充能，0.8 秒出现爱心和文字；此后永久保留。
        phase = elapsed
        if phase < 4.0:
            charge = phase / 4.0
            reveal = 0.0
            belt_master = min(1.0, phase / 0.30)
        elif phase < 4.8:
            transition = (phase - 4.0) / 0.8
            reveal = transition * transition * (3.0 - 2.0 * transition)
            charge = 1.0
            belt_master = 1.0
        else:
            charge = 1.0
            reveal = 1.0
            belt_master = 1.0

        # 已充亮区域保留在灯带上，充亮前沿有更亮的光头。
        lit = np.clip((charge - self.belt_u) * 45.0, 0.0, 1.0)
        head = np.exp(-((self.belt_u - charge) / 0.018) ** 2)
        head *= 0.0 if charge >= 1.0 else 1.0
        belt_wave = 0.5 + 0.5 * np.sin(
            self.belt_u * 70.0 - elapsed * 6.0
        )
        belt_core_sizes = self.belt_sizes * (
            0.12 + 1.55 * lit + 0.65 * lit * belt_wave + 1.2 * head
        ) * belt_master
        belt_x, belt_y = project_points(
            self.belt_points,
            self.current_elev, self.current_azim, self.current_zoom,
        )
        belt_offsets = np.column_stack((belt_x, belt_y))

        # 爱心始终面向屏幕，颜色与树冠主体一致，底部与树顶相接。
        tip_x, tip_y = project_points(
            np.array([[0.0, 0.0, 10.55]]),
            self.current_elev, self.current_azim, self.current_zoom,
        )
        heartbeat = 1.0 + 0.065 * np.sin(
            max(0.0, phase - 4.0) * 2.0 * np.pi * 1.25
        ) * reveal
        heart_scale = (
            0.56 * self.current_zoom * max(reveal, 0.0001) * heartbeat
        )
        heart_center = np.array(
            [tip_x[0], tip_y[0] + 0.50 * self.current_zoom]
        )
        heart_offsets = heart_center + self.heart_xy * heart_scale
        heart_core_sizes = (
            self.heart_sizes * 2.3 * reveal ** 0.65 * heartbeat
        )

        self.pulse_core.set_offsets(
            np.concatenate((belt_offsets, heart_offsets))
        )
        self.pulse_glow.set_offsets(
            np.concatenate((belt_offsets, heart_offsets))
        )
        pulse_sizes = np.concatenate((belt_core_sizes, heart_core_sizes))
        self.pulse_core.set_sizes(pulse_sizes)
        self.pulse_glow.set_sizes(pulse_sizes * 3.4)
        self.text_line.set_alpha(0.88 * reveal)

        shimmer_x, shimmer_y = project_points(
            self.shimmer_points,
            self.current_elev,
            self.current_azim,
            self.current_zoom,
        )
        self.shimmer.set_offsets(np.column_stack((shimmer_x, shimmer_y)))
        shimmer_pulse = 0.5 + 0.5 * np.sin(
            elapsed * self.shimmer_rate + self.shimmer_phase
        )
        self.shimmer.set_sizes(
            self.shimmer_sizes * (0.15 + 3.2 * shimmer_pulse ** 7)
        )

        # 汇总为两个真正参与绘制的散点层，显著减少每帧绘图调用。
        sources = (self.float_core, self.flow_core, self.pulse_core, self.shimmer)
        combined_offsets = np.concatenate([item.get_offsets() for item in sources])
        combined_sizes = np.concatenate([item.get_sizes() for item in sources])
        self.combined_core.set_offsets(combined_offsets)
        self.combined_core.set_sizes(combined_sizes)
        self.combined_glow.set_offsets(combined_offsets)
        self.combined_glow.set_sizes(combined_sizes * 4.0)

    def update(self, _frame):
        now = time.perf_counter()
        # 防止窗口最小化后恢复时，因超长 dt 导致相机突然跳动。
        dt = min(max(now - self.last_tick, 0.0), 0.10)
        self.last_tick = now
        self._update_camera(now, dt)
        self._update_particles(now - self.start_time)
        return self.all_artists


def parse_args():
    parser = argparse.ArgumentParser(
        description="独立的 matplotlib 3D 散点圣诞树：粒子动画与平滑自旋转"
    )
    parser.add_argument(
        "--points", type=int, default=42000,
        help="导出图片的树冠粒子数，默认 42000；交互模式自动限制为 10000",
    )
    parser.add_argument("--seed", type=int, default=2026, help="随机种子，默认 2026")
    parser.add_argument(
        "--speed", type=float, default=8.0,
        help="自旋转速度（度/秒），默认 8.0",
    )
    parser.add_argument(
        "--fps", type=int, default=60,
        help="动画目标帧率，默认 60；实际帧率受电脑性能影响",
    )
    parser.add_argument("--no-rotate", action="store_true", help="关闭自动旋转")
    parser.add_argument("--save", type=str, default=None, help="保存高粒子数静态图片")
    parser.add_argument(
        "--no-show", action="store_true",
        help="不打开窗口，通常与 --save 一起使用",
    )
    parser.add_argument(
        "--quality", type=float, default=1.0,
        help="粒子质量倍率（动画展示模式）：1.0 为交互默认，2.0 为高画质展示",
    )
    parser.add_argument(
        "--animate", action="store_true",
        help="动画展示模式：打开窗口自动播放，接受更高画质（可配合 --quality 2）",
    )
    args = parser.parse_args()
    if args.points < 1000:
        parser.error("--points 建议至少为 1000")
    if not 1 <= args.fps <= 120:
        parser.error("--fps 应在 1 到 120 之间")
    if not 0.0 <= args.speed <= 60.0:
        parser.error("--speed 应在 0 到 60 之间")
    if not 0.5 <= args.quality <= 6.0:
        parser.error("--quality 应在 0.5 到 6 之间")
    return args


def set_fullscreen(fig):
    """按当前 matplotlib 后端启用真正的全屏窗口，兼容常见 GUI 后端。"""
    manager = getattr(fig.canvas, "manager", None)
    window = getattr(manager, "window", None)
    if window is None:
        return False

    # Tkinter（Windows 默认 matplotlib 后端常用）。
    try:
        window.attributes("-fullscreen", True)
        return True
    except Exception:
        pass

    # PyQt / PySide。
    try:
        window.showFullScreen()
        return True
    except Exception:
        pass

    # wxPython 或部分自定义后端。
    try:
        window.ShowFullScreen(True)
        return True
    except Exception:
        return False


def add_exit_button(fig):
    """在右下角添加常驻退出按钮；按钮不随动画局部重绘消失。"""
    # 用固定的像素尺寸，避免全屏下归一化坐标随窗口比例漂移。
    fig.canvas.draw()
    try:
        width_px, height_px = fig.canvas.get_width_height()
    except Exception:
        width_px, height_px = 800, 1000
    button_w = 88.0
    button_h = 36.0
    margin = 28.0
    left = (width_px - button_w - margin) / width_px
    bottom = margin / height_px
    w = button_w / width_px
    h = button_h / height_px
    button_ax = fig.add_axes([left, bottom, w, h])
    button_ax.set_zorder(1000)
    button = Button(
        button_ax, "退出",
        color="#2d2028", hovercolor="#6b344c",
    )
    button.label.set_color("white")
    button.label.set_fontfamily("Microsoft YaHei")
    button.label.set_fontsize(12)
    button.on_clicked(lambda _event: plt.close(fig))
    # 防止 FuncAnimation 期间按钮对象被回收。
    fig._exit_button = button
    return button


def main():
    global QUALITY
    args = parse_args()
    QUALITY = args.quality

    # 动画展示模式：自动播放，用更高画质粒子，不进入全屏交互（便于连续观看）。
    if args.animate:
        show_points = min(int(args.points * args.quality), 60000)
        fig, scene = build_figure(show_points, args.seed, interactive=True)
        animator = TreeAnimator(
            fig, scene, args.seed, speed=args.speed,
            auto_rotate=not args.no_rotate,
        )
        animation = SafeFuncAnimation(
            fig, animator.update, interval=1000.0 / args.fps,
            blit=True, cache_frame_data=False, repeat=True,
        )
        fig._christmas_animation = animation
        add_exit_button(fig)
        fig.canvas.draw()
        print(
            f"动画展示模式：树冠 {show_points} 个主体粒子，画质倍率 {args.quality:.1f}，"
            f"目标 {args.fps} FPS。\n"
            "点击右下角【退出】或按 Esc 退出。"
        )
        plt.show()
        plt.close(fig)
        return

    # 导出始终使用完整粒子数，不受交互模式的性能优化影响。
    if args.save:
        static_fig, _ = build_figure(args.points, args.seed, interactive=False)
        static_fig.savefig(
            args.save,
            dpi=220,
            facecolor=static_fig.get_facecolor(),
            edgecolor="none",
            pad_inches=0,
        )
        plt.close(static_fig)
        print(f"高清图片已保存：{args.save}")

    if args.no_show:
        return

    # 交互模式限制主体粒子数，把性能预算留给相机和动态辉点。
    interactive_points = min(args.points, INTERACTIVE_TREE_CAP)
    fig, scene = build_figure(interactive_points, args.seed, interactive=True)
    animator = TreeAnimator(
        fig, scene, args.seed, speed=args.speed, auto_rotate=not args.no_rotate
    )
    add_exit_button(fig)

    # 关键：先完成一次完整绘制，让 canvas 建立 blit 所需的背景缓冲与
    # restore_region 方法，避免动画第一帧在全屏/首次绘制前触发 AttributeError。
    fig.canvas.draw()

    # 所有粒子位置都在变化时使用 blit，只重绘点层而不重复绘制坐标轴。
    animation = SafeFuncAnimation(
        fig,
        animator.update,
        interval=1000.0 / args.fps,
        blit=True,
        cache_frame_data=False,
        repeat=True,
    )
    fig._christmas_animation = animation

    # 先非阻塞显示让窗口真正创建，再设置全屏，确保全屏在窗口出现后生效，
    # 避免打包后窗口尺寸或工具栏差异导致的错位。
    plt.show(block=False)
    plt.pause(0.05)
    fullscreen_enabled = set_fullscreen(fig)
    plt.pause(0.05)
    print(
        f"交互模式：{interactive_points} 个主体粒子，目标 {args.fps} FPS，"
        f"全屏={'开启' if fullscreen_enabled else '由当前后端决定'}。\n"
        "左键旋转，滚轮/右键缩放，空格暂停自旋转，R 复位，+/- 调速。\n"
        "点击右下角【退出】、按 Esc 或 Alt+F4 均可退出。"
    )
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
