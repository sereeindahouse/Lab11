"""Streamlit демо — зураглал сонгож A* зам, VI үйлдэл сонголт, роботын явцыг харах.

XII долоо хоног: A* прототип (зам, нээсэн орой)
XIII долоо хоног: Value Iteration таб нэмэгдсэн (policy, V, нэг оролдлого алхам алхмаар)
XIV долоо хоног: зураглал үүсгэгч (a/b/c), олон оролдлогын таб (9 × 100 = 900),
                 «Ажиллуулах» товч — хайлт/робот алхам алхмаар анимациар харагдана

Ажиллуулах:  python -m streamlit run app.py
"""
from __future__ import annotations

import io
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from warehouse import generate
from warehouse.astar import astar, bfs
from warehouse.env import GridWorld
from warehouse.experiment import evaluate_map, plot_episodes
from warehouse.maps import MAIN_MAPS, load, load_all
from warehouse.vi import run_episode, value_iteration
from warehouse.viz import draw

st.set_page_config(page_title="Агуулахын робот", layout="wide")

st.markdown("""
<style>
:root { --accent: #1f6f5c; --line: #e3e6eb; --muted: #6b7380; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
[data-testid="stAppDeployButton"] { display: none; }

/* Толгой хэсэг */
.hero { padding: 0 0 1.1rem 0; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); }
.hero h1 { font-size: 1.75rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: -0.01em; }
.hero p { color: var(--muted); margin: .3rem 0 0 0; font-size: .95rem; }

/* Зураглалын мэдээллийн шошго */
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin: 0 0 1rem 0; }
.chip { background: #fff; border: 1px solid var(--line); border-radius: 999px;
        padding: .28rem .8rem; font-size: .85rem; color: var(--muted); }
.chip b { color: #1d2430; font-weight: 600; margin-left: .25rem; }
.chip.s b { color: #2171b5; } .chip.g b { color: #238b45; }

/* Табууд */
.stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: .55rem 1rem; border-radius: 8px 8px 0 0; font-weight: 500; }
.stTabs [aria-selected="true"] { background: #fff; color: var(--accent); }

/* Хэмжүүрийн карт */
[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 12px;
                           padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .82rem; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 650; }

/* Зураг */
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line); background: #fff; }

/* Товч */
.stButton button, .stDownloadButton button { border-radius: 8px; font-weight: 550; width: 100%; }

/* Хажуугийн цэс */
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.side-h { font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
          color: var(--muted); margin: .6rem 0 .3rem 0; }
.panel-h { font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
           color: var(--muted); margin: 0 0 .5rem 0; }
</style>
<div class="hero">
  <h1>Агуулахын хүргэлтийн робот</h1>
  <p>A* хайлт ба Value Iteration — зураглал дээр замыг төлөвлөж, роботын явцыг харах</p>
</div>
""", unsafe_allow_html=True)


def side_header(text: str) -> None:
    st.markdown(f'<div class="side-h">{text}</div>', unsafe_allow_html=True)


def panel_header(text: str) -> None:
    st.markdown(f'<div class="panel-h">{text}</div>', unsafe_allow_html=True)


KINDS = {"a": "a · тавиурын эгнээ", "b": "b · могой хэлбэр", "c": "c · санамсаргүй"}


def md_table(rows: list[dict]) -> str:
    """st.dataframe нь pyarrow шаарддаг; зарим Windows-д (Smart App Control) түүний DLL
    хаагддаг тул энгийн markdown хүснэгт ашиглана."""
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("—" if r[c] is None else str(r[c]) for c in cols) + " |"
            for r in rows]
    return "\n".join(out)


def place_goal(env: GridWorld, gx: int, gy: int) -> GridWorld:
    """Хуучин G-г '.' болгож, (gx, gy) чөлөөт нүдэнд шинэ G тавина."""
    rows = [r.replace("G", ".") for r in env.grid]
    rows[gy] = rows[gy][:gx] + "G" + rows[gy][gx + 1:]
    return GridWorld(rows, name=f"{env.name}_G{gx},{gy}")


def randomize(kind: str) -> None:
    """«Санамсаргүй үүсгэх» товчны callback: виджетүүд зурагдахаас өмнө session_state-ийг өөрчилнө."""
    rng = random.Random()
    ss = st.session_state
    if kind == "a":
        ss.gen_n = rng.randint(7, 20)
        ss.a_width = rng.randint(1, 4)
        ss.a_length = rng.randint(2, max(2, ss.gen_n - 3))
    elif kind == "b":
        ss.gen_n = rng.randint(7, 20)
        ss.b_corridor = rng.randint(1, 3)
    else:
        ss.c_seed = rng.randrange(1_000_000)


with st.sidebar:
    side_header("Зураглал")
    source = st.radio("Зураглал", ["Бэлэн (9 + no_path)", "Шинээр үүсгэх"], horizontal=True,
                      label_visibility="collapsed")
    if source.startswith("Бэлэн"):
        name = st.selectbox("Нэр", MAIN_MAPS + ["no_path"])
        env = load(name)
    else:
        kind = st.radio("Төрөл", list(KINDS), format_func=KINDS.get, horizontal=False)
        ss = st.session_state
        for k, v in {"gen_n": 10, "a_width": 2, "b_corridor": 2, "c_density": 0.25,
                     "c_seed": 42}.items():
            ss.setdefault(k, v)
        st.button("Санамсаргүй үүсгэх", on_click=randomize, args=(kind,))
        n = st.slider("Хэмжээ (n × n)", 5, 25, key="gen_n")
        if kind == "a":
            w = st.slider("Тавиурын өргөн (багана)", 1, 4, key="a_width")
            ss.setdefault("a_length", n // 2 - 1)
            ss.a_length = max(1, min(ss.a_length, n - 2))
            L = st.slider("Тавиурын урт (мөр)", 1, n - 2, key="a_length")
            grid = generate.shelves(n, shelf_width=w, shelf_length=L)
            label = f"gen_a_n{n}_w{w}_l{L}"
        elif kind == "b":
            c = st.slider("Коридорын өргөн", 1, 4, key="b_corridor")
            grid = generate.serpentine(n, corridor=c)
            label = f"gen_b_n{n}_c{c}"
        else:
            d = st.slider("Саадын нягт", 0.0, 0.40, step=0.05, key="c_density")
            s = st.number_input("Зураглалын seed", 0, 999_999, key="c_seed")
            try:
                grid = generate.random_map(n, density=d, seed=int(s))
            except RuntimeError as e:
                st.error(str(e))
                st.stop()
            label = f"gen_c_n{n}_d{d:.2f}_s{s}"
        env = GridWorld(["".join(r) for r in grid], name=label)
        with st.expander("Зураглалын текст (maps/*.txt формат)"):
            st.code(generate.to_text(grid), language=None)
    st.divider()
    # ---- Зорилгыг (G) хүссэн чөлөөт нүд рүү зөөх ----
    side_header("Зорилго (G)")
    move_goal = st.toggle("G-г өөр газар байрлуулах", key="move_goal")
    if move_goal:
        gkey = f"{env.name}_{hash(tuple(env.grid))}"   # зураглал солигдвол анхны G-ээс эхэлнэ
        cx, cy = st.columns(2)
        gx = cx.number_input("G багана (x)", 0, env.width - 1, env.goal[0], key=f"gx_{gkey}")
        gy = cy.number_input("G мөр (y)", 0, env.height - 1, env.goal[1], key=f"gy_{gkey}")
        cell = env.grid[int(gy)][int(gx)]
        if cell == "#":
            st.warning(f"({gx}, {gy}) нь саад (#) — G-г чөлөөт нүдэнд байрлуулна уу.")
        elif cell == "S":
            st.warning(f"({gx}, {gy}) нь эхлэл (S) — өөр нүд сонгоно уу.")
        elif (gx, gy) != env.goal:
            env = place_goal(env, int(gx), int(gy))
        st.caption("Зураг дээрх тэнхлэгийн тоо = x (дээд), y (зүүн).")
    st.divider()
    side_header("Параметр")
    p = st.select_slider("p (сонгосон чиглэлд явах магадлал)", options=[1.0, 0.9, 0.8, 0.7], value=0.8)
    gamma = st.slider("γ (ирээдүйн шагналын жин)", 0.80, 0.99, 0.95, 0.01)
    seed = st.number_input("Оролдлогын seed", value=42, step=1)

st.markdown(
    '<div class="chips">'
    f'<span class="chip">Зураглал<b>{env.name}</b></span>'
    f'<span class="chip">Хэмжээ<b>{env.width}×{env.height}</b></span>'
    f'<span class="chip">Чөлөөт нүд<b>{len(env.states())}</b></span>'
    f'<span class="chip s">Эхлэл S<b>{env.start}</b></span>'
    f'<span class="chip g">Зорилго G<b>{env.goal}</b></span>'
    '</div>', unsafe_allow_html=True)

tab_a, tab_v, tab_e = st.tabs(["A* хайлт (p=1)", "Value Iteration", "Олон оролдлого (900)"])

SPEED = {"Удаан": 0.15, "Дунд": 0.05, "Хурдан": 0.0}


def frame_ids(n: int, max_frames: int) -> list[int]:
    """0..n-ийг хамгийн ихдээ max_frames кадрт хуваана (сүүлийнх нь заавал n)."""
    if n <= 0:
        return [0]
    k = min(n, max_frames)
    return sorted({round(i * n / k) for i in range(1, k + 1)})


BOARD_PX = 640          # самбарын дэлгэц дээрх өргөн
FRAME_DPI = 170         # анимацийн кадрын нягтрал (retina дэлгэцэнд ч тод)


def show(slot, frame: bool = False, **kw) -> None:
    """Нэг кадр зурна (placeholder-ийг солино). SVG (вектор) тул хэдий ч томруулсан тод."""
    fig, ax = plt.subplots(figsize=(6, 6))
    draw(env, ax, coords=move_goal, **kw)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    slot.image(buf.getvalue(), width=BOARD_PX)


class Animator:
    """Хурдан анимаци (matplotlib blitting): суурь зургийг (V, сум, саад) нэг удаа зурж,
    кадр бүрт зөвхөн хөдөлж буй хэсгийг (нээсэн нүд, зам, робот) дахин зурна."""

    def __init__(self, **base_kw):
        W = env.width
        self.fig, ax = plt.subplots(figsize=(6, 6), dpi=FRAME_DPI)
        draw(env, ax, coords=move_goal, **base_kw)
        self.ax = ax
        self.exp = ax.scatter([], [], s=(220 / W) ** 2, marker="s", color="#9ecae1",
                              alpha=.55, lw=0, animated=True)
        self.path, = ax.plot([], [], color="#d7301f", lw=max(1.2, 6 - W / 5),
                             solid_capstyle="round", animated=True)
        self.trail, = ax.plot([], [], color="#6a51a3", lw=1.5, alpha=.8, animated=True)
        self.robot, = ax.plot([], [], ls="", marker="o", ms=max(5, 18 - W / 2),
                              color="#ff7f00", mec="black", animated=True)
        self.fig.tight_layout()
        self.fig.canvas.draw()
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def frame(self, slot, expanded=None, path=None, trail=None, robot=None) -> None:
        c = self.fig.canvas
        c.restore_region(self.bg)
        self.exp.set_offsets(np.array(expanded, dtype=float) if expanded else np.empty((0, 2)))
        for line, pts in ((self.path, path), (self.trail, trail)):
            line.set_data(*(zip(*pts) if pts else ([], [])))
        self.robot.set_data(*(([robot[0]], [robot[1]]) if robot else ([], [])))
        for art in (self.exp, self.path, self.trail, self.robot):
            self.ax.draw_artist(art)
        slot.image(np.asarray(c.buffer_rgba()).copy(), width=BOARD_PX)

    def close(self) -> None:
        plt.close(self.fig)


# Тооцоог зураглал + параметрээр кэшлэнэ: слайдер хөдлөх бүрт VI дахин бодогдохгүй.
@st.cache_data(max_entries=32, show_spinner="Value Iteration бодож байна…")
def cached_vi(grid: tuple[str, ...], name: str, p: float, gamma: float):
    return value_iteration(GridWorld(list(grid), name), p=p, gamma=gamma, keep_history=True)


@st.cache_data(max_entries=32, show_spinner="Оролдлого явуулж байна…")
def cached_eval(grid: tuple[str, ...], name: str, p: float, gamma: float, episodes: int,
                seed: int, max_steps: int):
    return evaluate_map(GridWorld(list(grid), name), p=p, gamma=gamma, episodes=episodes,
                        seed=seed, max_steps=max_steps)


def run_state(tab: str, key) -> bool:
    """Энэ табыг одоогийн тохиргоогоор ажиллуулсан эсэх. Тохиргоо өөрчлөгдвөл дахин эхэлнэ."""
    return st.session_state.get(f"ran_{tab}") == key


with tab_a:
    key_a = (tuple(env.grid),)
    a, b = astar(env), bfs(env)
    c1, c2 = st.columns([3, 2], gap="large")
    with c2:
        with st.container(border=True):
            panel_header("Удирдлага")
            # Багана хоёр болгоход товчны нэр тасардаг тул доош нь давхарлана
            go = st.button("A* ажиллуулах", type="primary", key="go_a")
            if st.button("Эхлэл рүү", key="reset_a"):
                st.session_state.pop("ran_a", None)
            speed_a = st.select_slider("Хурд", list(SPEED), "Дунд", key="speed_a")
        info_a = st.empty()
    with c1:
        slot = st.empty()
        if go:
            st.session_state.pop("ran_a", None)
            order = a.expanded_order
            anim = Animator()
            for i in frame_ids(len(order), 60):          # 1) нээсэн нүд тархана
                anim.frame(slot, expanded=order[:i], robot=order[i - 1])
                info_a.markdown(f"Нээсэн нүд: **{i}** / {len(order)}  \n"
                                f"Одоо нээж буй: `{order[i - 1]}`")
                time.sleep(SPEED[speed_a])
            if a.path:                                     # 2) олсон зам зурагдана
                for i in frame_ids(len(a.path), 30):
                    anim.frame(slot, expanded=order, path=a.path[:i], robot=a.path[i - 1])
                    time.sleep(SPEED[speed_a])
            anim.close()
            st.session_state.ran_a = key_a
        if run_state("a", key_a):
            show_exp = st.checkbox("Нээсэн оройг харуулах", value=True)
            show(slot, path=a.path, expanded=a.expanded_order if show_exp else None)
        else:
            show(slot)
            info_a.info("**A* ажиллуулах** товчийг дарж хайлтыг эхлүүлнэ.")
    with c2:
        if run_state("a", key_a):
            info_a.empty()
            if a.path is None:
                st.error("Зам олдсонгүй — зорилго хаалттай.")
            else:
                st.success(f"Зам олдлоо: {a.cost} алхам, {a.expanded} нүд нээсэн.")
            panel_header("A* ба BFS харьцуулалт")
            m1, m2 = st.columns(2)
            m1.metric("Замын өртөг · A*", a.cost if a.cost is not None else "—")
            m2.metric("Замын өртөг · BFS", b.cost if b.cost is not None else "—")
            m1.metric("Нээсэн орой · A*", a.expanded,
                      f"{b.expanded - a.expanded} нь BFS-ээс цөөн" if b.expanded > a.expanded else None,
                      delta_color="normal")
            m2.metric("Нээсэн орой · BFS", b.expanded)
            m1.metric("Хугацаа · A* (мс)", f"{a.time_ms:.3f}")
            m2.metric("Хугацаа · BFS (мс)", f"{b.time_ms:.3f}")

with tab_v:
    key_v = (tuple(env.grid), p, gamma, int(seed))
    if a.path is None:
        st.warning("Энэ зураглалд зорилго хүрэх боломжгүй.")
    r = cached_vi(tuple(env.grid), env.name, p, gamma)
    ep = run_episode(env, r.policy, p, random.Random(int(seed)))
    c1, c2 = st.columns([3, 2], gap="large")
    with c2:
        with st.container(border=True):
            panel_header("Удирдлага")
            go_v = st.button("VI ажиллуулах", type="primary", key="go_v")
            if st.button("Эхлэл рүү", key="reset_v"):
                st.session_state.pop("ran_v", None)
            speed_v = st.select_slider("Хурд", list(SPEED), "Дунд", key="speed_v")
        info_v = st.empty()
    with c1:
        slot = st.empty()
        if go_v:
            st.session_state.pop("ran_v", None)
            for k in frame_ids(r.iterations, 15):          # 1) G-ийн утга тархана
                show(slot, True, values=r.history[k - 1])
                info_v.markdown(f"**1. Утга тооцоолж байна** — давталт k = {k} / {r.iterations}  \n"
                                f"max|ΔV| = {r.deltas[k - 1]:.2e}")
                time.sleep(SPEED[speed_v])
            info_v.markdown("**2. Нүд бүрт хамгийн сайн үйлдэл (сум)**")
            show(slot, values=r.V, policy=r.policy)
            time.sleep(max(0.6, SPEED[speed_v] * 6))
            trail = ep["trail"]                            # 3) робот явна (гулсалттай)
            anim = Animator(values=r.V, policy=r.policy)
            for i in frame_ids(len(trail), 80):
                anim.frame(slot, trail=trail[:i], robot=trail[i - 1])
                info_v.markdown(f"**3. Робот явж байна** — алхам {i - 1} / {len(trail) - 1}")
                time.sleep(SPEED[speed_v])
            anim.close()
            st.session_state.ran_v = key_v
        if run_state("v", key_v):
            step = st.slider("Оролдлогын алхам", 0, len(ep["trail"]) - 1, len(ep["trail"]) - 1)
            show(slot, policy=r.policy, values=r.V, trail=ep["trail"][:step + 1],
                 robot=ep["trail"][step])
        else:
            show(slot)
            info_v.info("**VI ажиллуулах** товчийг дарна: эхлээд утга G-ээс тархаж, "
                        "дараа нь сум гарч, эцэст нь робот явна.")
    with c2:
        if run_state("v", key_v):
            info_v.empty()
            if ep["success"]:
                st.success(f"Оролдлого амжилттай: {ep['steps']} алхам, нийт шагнал {ep['return']:.0f}")
            else:
                st.error(f"Оролдлого бүтэлгүй: {ep['steps']} алхамд G-д хүрсэнгүй.")
            panel_header("Үр дүн")
            m1, m2, m3 = st.columns(3)
            m1.metric("Давталт", r.iterations)
            m2.metric("V(S)", f"{r.V[env.start]:.2f}")
            m3.metric("Хугацаа (мс)", f"{r.plan_ms:.0f}")
            panel_header("Нийлэлт")
            fig2, ax2 = plt.subplots(figsize=(4.6, 2.4))
            ax2.semilogy(range(1, len(r.deltas) + 1), [max(d, 1e-12) for d in r.deltas],
                         color="#1f6f5c", lw=1.8)
            ax2.axhline(1e-6, color="#c2410c", ls="--", lw=1, label="θ = 1e-6")
            ax2.set_xlabel("давталт", fontsize=8)
            ax2.set_ylabel("max|ΔV|", fontsize=8)
            ax2.tick_params(labelsize=7, colors="#6b7380")
            for side in ("top", "right"):
                ax2.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax2.spines[side].set_color("#cfd4dc")
            ax2.grid(axis="y", color="#eceef2", lw=.6)
            ax2.legend(fontsize=7, frameon=False)
            fig2.tight_layout()
            st.pyplot(fig2, clear_figure=True)
            plt.close(fig2)


@st.cache_data(show_spinner="900 оролдлого явуулж байна…")
def run_all(p: float, gamma: float, episodes: int, seed: int, max_steps: int):
    out = [evaluate_map(e, p=p, gamma=gamma, episodes=episodes, seed=seed, max_steps=max_steps)
           for e in load_all()]
    return [s for s, _ in out], [row for _, rows in out for row in rows]


with tab_e:
    st.caption("p = 1 үед VI-ийн policy A*-ийн хамгийн богино замаар явж буйг шалгаад, "
               "сонгосон p-д оролдлого бүрийг seed + i санамсаргүй урсгалаар явуулна.")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        n_ep = c1.number_input("Зураглал бүрт оролдлого", 10, 500, 100, step=10)
        max_steps = c2.number_input("Алхмын хязгаар", 50, 1000, 200, step=50)
        scope = c3.radio("Хамрах хүрээ", ["Энэ зураглал", "Бүх 9 зураглал"], horizontal=True)

    if scope == "Энэ зураглал":
        s, rows = cached_eval(tuple(env.grid), env.name, p, gamma, int(n_ep), int(seed),
                               int(max_steps))
        m = st.columns(4)
        m[0].metric("Амжилт", f"{s['success_rate']:.0%}", f"{s['timeouts']} хязгаарт хүрсэн",
                    delta_color="off")
        m[1].metric("A* (p=1)", s["astar_cost"] if s["astar_cost"] is not None else "—",
                    f"VI p=1: {s['vi_p1_steps']}", delta_color="off")
        m[2].metric("Дундаж алхам", s["mean_steps"] or "—",
                    f"{s['steps_over_astar']}× A*" if s["steps_over_astar"] else None,
                    delta_color="off")
        m[3].metric("Дундаж шагнал", s["mean_return"], f"σ = {s['std_return']}",
                    delta_color="off")
        steps = [x["steps"] for x in rows if x["success"]]
        if steps:
            fig, ax = plt.subplots(figsize=(9, 2.8))
            ax.hist(steps, bins=range(min(steps), max(steps) + 2), color="#1f6f5c",
                    edgecolor="white", lw=.6)
            if s["astar_cost"] is not None:
                ax.axvline(s["astar_cost"], color="#c2410c", lw=2, ls="--", label="A* хамгийн богино")
            ax.set_xlabel("алхам", fontsize=9)
            ax.set_ylabel("оролдлогын тоо", fontsize=9)
            ax.tick_params(labelsize=8, colors="#6b7380")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#cfd4dc")
            ax.grid(axis="y", color="#eceef2", lw=.6)
            ax.set_axisbelow(True)
            ax.legend(fontsize=8, frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
    else:
        summaries, rows = run_all(p, gamma, int(n_ep), int(seed), int(max_steps))
        ok = sum(x["success"] for x in rows)
        match = sum(x["p1_match"] for x in summaries)
        st.success(f"Нийт {len(rows)} оролдлого: {ok} амжилттай ({ok / len(rows):.1%}). "
                   f"p = 1 харьцуулалт (VI = A*): {match}/{len(summaries)} таарсан.")
        fig = plot_episodes(summaries, rows, int(max_steps), p)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        keep = ["map", "astar_cost", "vi_p1_steps", "success_rate", "timeouts", "mean_steps",
                "median_steps", "p90_steps", "steps_over_astar", "mean_return", "std_return"]
        st.markdown(md_table([{k: x[k] for k in keep} for x in summaries]))
        csv = "\n".join([",".join(rows[0])] +
                        [",".join(str(v) for v in x.values()) for x in rows])
        st.download_button("Оролдлого бүрийн CSV татах", csv, "episodes.csv", "text/csv")
