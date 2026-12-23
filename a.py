# -*- coding: utf-8 -*-
"""圣诞树展示程序（图形界面版）

功能：
- 飘落动画雪花
- 树上闪烁彩灯 + 彩色装饰球
- 树顶星星、月亮与星空背景
- 可暂停/继续雪花、开关彩灯、调节雪速、重新飘雪

运行：
    python christmas_tree.py
"""

import math
import random
import tkinter as tk

CANVAS_W = 900
CANVAS_H = 740
TREE_CX = CANVAS_W // 2


class ChristmasTreeApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("圣诞树展示")
        root.resizable(False, False)

        self.canvas = tk.Canvas(
            root, width=CANVAS_W, height=CANVAS_H,
            bg="#0a1a38", highlightthickness=0,
        )
        self.canvas.pack()

        self.snow_on = True
        self.lights_on = True
        self.speed = 2

        self.snowflakes = []
        self.light_items = []
        self.light_colors = []

        self._build_controls()
        self._draw_sky()
        self._draw_tree()
        self._draw_text()
        self._make_snow(170)

        self.root.after(40, self._tick)

    # ---------- 控件 ----------
    def _build_controls(self):
        bar = tk.Frame(self.root, bg="#1b2a4a")
        bar.pack(fill="x")

        self.snow_btn = tk.Button(
            bar, text="暂停雪花", width=10,
            command=self._toggle_snow, bg="#2e4a7a", fg="white",
            activebackground="#3b5d98", activeforeground="white", relief="flat",
        )
        self.snow_btn.pack(side="left", padx=8, pady=6)

        self.light_btn = tk.Button(
            bar, text="关灯", width=10,
            command=self._toggle_lights, bg="#2e4a7a", fg="white",
            activebackground="#3b5d98", activeforeground="white", relief="flat",
        )
        self.light_btn.pack(side="left", padx=8, pady=6)

        tk.Label(bar, text="雪速", bg="#1b2a4a", fg="white").pack(side="left", padx=(16, 2))
        self.speed_var = tk.IntVar(value=self.speed)
        self.canvas_scale = tk.Scale(
            bar, from_=1, to=6, orient="horizontal", length=120,
            variable=self.speed_var, showvalue=False, bg="#1b2a4a", fg="white",
            troughcolor="#0a1a38", highlightthickness=0,
            command=self._set_speed,
        )
        self.canvas_scale.pack(side="left", pady=4)

        self.again_btn = tk.Button(
            bar, text="重新飘雪", width=10,
            command=self._reset_snow, bg="#2e4a7a", fg="white",
            activebackground="#3b5d98", activeforeground="white", relief="flat",
        )
        self.again_btn.pack(side="left", padx=8, pady=6)

    def _toggle_snow(self):
        self.snow_on = not self.snow_on
        self.snow_btn.config(text="继续雪花" if not self.snow_on else "暂停雪花")

    def _toggle_lights(self):
        self.lights_on = not self.lights_on
        self.light_btn.config(text="开灯" if not self.lights_on else "关灯")
        if self.lights_on:
            self._paint_lights(shuffle=True)
        else:
            for item in self.light_items:
                self.canvas.itemconfigure(item, fill="#0f3b28")

    def _set_speed(self, _value):
        self.speed = int(self.speed_var.get())

    def _reset_snow(self):
        for item, *_rest in self.snowflakes:
            self.canvas.delete(item)
        self.snowflakes.clear()
        self._make_snow(170)

    # ---------- 场景 ----------
    def _draw_sky(self):
        self.canvas.create_oval(720, 55, 790, 125, fill="#f7f3d8", outline="")
        self.canvas.create_oval(740, 45, 775, 80, fill="#0a1a38", outline="")
        for _ in range(70):
            x = random.randint(0, CANVAS_W)
            y = random.randint(0, 420)
            r = random.choice([1, 1, 1, 2])
            self.canvas.create_oval(x, y, x + r, y + r, fill="#e8f1ff", outline="")

    def _draw_tree(self):
        layers = [
            (100, 205, 90),
            (170, 305, 140),
            (245, 410, 190),
            (325, 515, 240),
            (410, 635, 290),
        ]
        greens = ["#0d6b3b", "#128348", "#159b54", "#18b062", "#1dc26e"]
        for i, (top_y, bottom_y, half) in enumerate(layers):
            pts = [
                TREE_CX, top_y,
                TREE_CX - half, bottom_y,
                TREE_CX + half, bottom_y,
            ]
            self.canvas.create_polygon(pts, fill=greens[i], outline="#062e1d", width=2)

        self.canvas.create_rectangle(
            TREE_CX - 34, 635, TREE_CX + 34, 700,
            fill="#6b4327", outline="#3f2713", width=2,
        )

        self.star_item = self._draw_star(TREE_CX, 72, 28, "#ffd54a")
        self._add_ornaments(layers)

    def _draw_star(self, cx, cy, r, color):
        points = []
        for i in range(10):
            rad = r if i % 2 == 0 else r * 0.45
            ang = -math.pi / 2 + i * math.pi / 5
            points.extend([cx + rad * math.cos(ang), cy + rad * math.sin(ang)])
        return self.canvas.create_polygon(points, fill=color, outline="#b8860b", width=2)

    def _add_ornaments(self, layers):
        ornament_colors = ["#ff4d4d", "#ffd54a", "#4da6ff", "#ff8ac2", "#ff9f43"]
        light_colors = ["#ff4d4d", "#ffd54a", "#4da6ff", "#ff8ac2", "#7cfc00"]

        for _ in range(46):
            top_y, bottom_y, half = random.choice(layers)
            y = top_y + (bottom_y - top_y) * random.uniform(0.55, 1.0)
            local_half = half * (y - top_y) / (bottom_y - top_y)
            x = TREE_CX + random.uniform(-local_half * 0.85, local_half * 0.85)
            r = random.randint(6, 10)
            color = random.choice(ornament_colors)
            self.canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill=color, outline="#ffffff", width=1,
            )

        for _ in range(60):
            top_y, bottom_y, half = random.choice(layers)
            y = top_y + (bottom_y - top_y) * random.uniform(0.25, 1.0)
            local_half = half * (y - top_y) / (bottom_y - top_y)
            x = TREE_CX + random.uniform(-local_half * 0.95, local_half * 0.95)
            r = 4
            color = random.choice(light_colors)
            item = self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="")
            self.light_items.append(item)
            self.light_colors.append(color)

    def _draw_text(self):
        self.canvas.create_text(
            TREE_CX, 715, text="圣诞快乐 · Merry Christmas",
            fill="#ffd54a", font=("Microsoft YaHei", 20, "bold"),
        )

    # ---------- 雪花 ----------
    def _make_snow(self, count):
        for _ in range(count):
            x = random.uniform(0, CANVAS_W)
            y = random.uniform(0, CANVAS_H)
            size = random.uniform(1.5, 3.5)
            speed = random.uniform(0.6, 1.8)
            drift = random.uniform(-0.8, 0.8)
            phase = random.uniform(0, 2 * math.pi)
            item = self.canvas.create_oval(x, y, x + size, y + size, fill="white", outline="")
            self.snowflakes.append([item, x, y, speed, drift, size, phase])

    def _update_snow(self):
        for flake in self.snowflakes:
            item, x, y, speed, drift, size, phase = flake
            y += speed * self.speed * 0.7
            x += drift + 0.5 * math.sin(phase)
            phase += 0.03
            if y > CANVAS_H:
                y = -5
                x = random.uniform(0, CANVAS_W)
            flake[1], flake[2], flake[6] = x, y, phase
            self.canvas.coords(item, x, y, x + size, y + size)

    def _paint_lights(self, shuffle=False):
        for i, item in enumerate(self.light_items):
            if not shuffle or random.random() < 0.65:
                self.canvas.itemconfigure(item, fill=self.light_colors[i])
            else:
                self.canvas.itemconfigure(item, fill="#0f3b28")

    # ---------- 动画 ----------
    def _tick(self):
        if self.snow_on:
            self._update_snow()
        if self.lights_on:
            self._paint_lights(shuffle=True)
        self.canvas.itemconfigure(
            self.star_item,
            fill="#fff2a8" if random.random() < 0.08 else "#ffd54a",
        )
        self.root.after(40, self._tick)


def main():
    root = tk.Tk()
    ChristmasTreeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()