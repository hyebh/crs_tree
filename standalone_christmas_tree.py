"""
独立的 3D 散点圣诞树：分层树形、向下溢彩流光、漂浮闪光与平滑自旋转。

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

依赖：
    python -m pip install numpy matplotlib

说明：使用 numpy 做三维透视投影、matplotlib 做轻量粒子绘制。
本文件不读取或导入同目录的任何其他文件。
"""

import argparse
import time

try:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D
except ImportError as exc:
    raise SystemExit(
        "缺少绘图依赖，请先执行：python -m pip install numpy matplotlib"
    ) from exc


BACKGROUND = "#000000"
INITIAL_ELEV = 9.0
INITIAL_AZIM = -72.0
INITIAL_ZOOM = 1.08
LOOK_AT = np.array([0.0, 0.0, 5.15])
CAMERA_DISTANCE = 25.0

PALETTE = np.array(
    [
        [1.00, 0.88, 0.95],  # 淡粉白
        [1.00, 0.97, 1.00],  # 亮白
        [0.91, 0.88, 1.00],  # 淡紫白
        [1.00, 0.76, 0.86],  # 少量暖粉
    ],
    dtype=float,
)

# 向下流光使用低饱和彩色，避免盖住树冠本身的粉白微光。
FLOW_PALETTE = np.array(
    [
        [1.00, 0.45, 0.70],  # 玫瑰粉
        [0.55, 0.82, 1.00],  # 冰蓝
        [0.80, 0.62, 1.00],  # 淡紫
        [1.00, 0.78, 0.40],  # 暖金
        [0.48, 1.00, 0.82],  # 薄荷青
        [1.00, 0.60, 0.88],  # 樱粉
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
                4.0 if is_large else 2.8,
                0.045,
            )
        )

    fig = plt.figure(
        figsize=(8.0, 10.0),
        dpi=95 if interactive else 120,
        facecolor=BACKGROUND,
    )
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-6.6, 6.6)
    ax.set_aspect("equal")
    ax.set_axis_off()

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

    scene = {
        "ax": ax,
        "points": np.concatenate(all_points),
        "layers": layers,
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
        count = 240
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

        # 3. 沿树冠表面向下流动的彩色光带，每束由头亮尾淡的粒子拖尾组成。
        stream_count = 12
        trail_count = 30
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
        self.dynamic_artists = (
            self.float_glow, self.float_core,
            self.flow_glow, self.flow_core,
            self.shimmer,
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
        self.flow_glow.set_sizes(3.0 + flow_core_sizes * 5.5)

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
        help="导出图片的树冠粒子数，默认 42000；交互模式自动限制为 18000",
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
    args = parser.parse_args()
    if args.points < 1000:
        parser.error("--points 建议至少为 1000")
    if not 1 <= args.fps <= 120:
        parser.error("--fps 应在 1 到 120 之间")
    if not 0.0 <= args.speed <= 60.0:
        parser.error("--speed 应在 0 到 60 之间")
    return args


def main():
    args = parse_args()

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
    interactive_points = min(args.points, 18000)
    fig, scene = build_figure(interactive_points, args.seed, interactive=True)
    animator = TreeAnimator(
        fig, scene, args.seed, speed=args.speed, auto_rotate=not args.no_rotate
    )
    # 所有粒子位置都在变化时使用 blit，只重绘点层而不重复绘制坐标轴。
    animation = FuncAnimation(
        fig,
        animator.update,
        interval=1000.0 / args.fps,
        blit=True,
        cache_frame_data=False,
        repeat=True,
    )
    fig._christmas_animation = animation

    print(
        f"交互模式：{interactive_points} 个主体粒子，目标 {args.fps} FPS。\n"
        "左键旋转，滚轮/右键缩放，空格暂停自旋转，R 复位，+/- 调速。"
    )
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
