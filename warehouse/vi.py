"""MDP — утгын давталт (Value Iteration) ба үйлдэл сонголт (policy).

XIII долоо хоног (11.13–11.19) · Хариуцагч: Ариунбилэг

Bellman шинэчлэлт (бүх s-д, нэг "шүүрдэлт"):
    V_{k+1}(s) = max_a  Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · V_k(s') ]
    V(G) = 0  (төгсгөлийн төлөв — цааш шагнал байхгүй)
Зогсох шалгуур: max_s |V_{k+1}(s) − V_k(s)| < θ  (θ = 1e-6)
Үйлдэл сонголт: π(s) = argmax_a Q(s,a). Q утгууд TIE_TOL-оос бага зөрүүтэй бол
                тэнцүү гэж үзээд U, D, L, R дарааллаар эхнийхийг авна. Ингэснээр
                10⁻¹⁵ хэмжээний бутархай тооны алдаанаас сонголт хамаарахгүй.

Нэмэлт (XIV):
  in_place=True         — Гаусс–Зейдель: шинэ утгыг тэр давталт дотроо шууд ашиглана.
  prune_unreachable=True — G-д хэзээ ч хүрэхгүй (хаалттай) нүдийг тооцоолохоос хасна.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .env import ACTIONS, GridWorld, State, check_p

TIE_TOL = 1e-9


@dataclass
class VIResult:
    V: dict[State, float]
    policy: dict[State, str]
    iterations: int
    converged: bool
    deltas: list[float] = field(default_factory=list)   # давталт бүрийн max|ΔV|
    plan_ms: float = 0.0
    updates: int = 0                                     # нийт V(s) шинэчлэлтийн тоо
    history: list[dict[State, float]] = field(default_factory=list)  # V_1..V_k (keep_history үед)


def q_value(env: GridWorld, V: dict[State, float], s: State, a: str,
            p: float, gamma: float) -> float:
    """Q(s,a) = Σ P(s'|s,a)·[R(s,a,s') + γ·V(s')]."""
    return sum(pr * (env.reward(s, a, s2) + gamma * V[s2])
               for pr, s2 in env.transitions(s, a, p))


def best_action(env: GridWorld, V: dict[State, float], s: State,
                p: float, gamma: float, tol: float = TIE_TOL) -> str:
    """Q хамгийн их үйлдэл. tol-оос бага зөрүүтэй Q-г тэнцүү гэж үзээд
    ACTIONS (U, D, L, R) дарааллаар эхнийхийг буцаана — компьютер бүр дээр ижил сум."""
    qs = [(a, q_value(env, V, s, a, p, gamma)) for a in ACTIONS]
    q_max = max(q for _, q in qs)
    return next(a for a, q in qs if q >= q_max - tol)


def greedy_policy(env: GridWorld, V: dict[State, float], p: float,
                  gamma: float) -> dict[State, str]:
    """V-ээс π(s) = argmax_a Q(s,a) бодлогыг гаргана (V-д байгаа, төгсгөлийн биш нүдэнд)."""
    return {s: best_action(env, V, s, p, gamma)
            for s in V if not env.is_terminal(s)}


def value_iteration(env: GridWorld, p: float = 1.0, gamma: float = 0.95,
                    theta: float = 1e-6, max_iter: int = 10_000,
                    in_place: bool = False,
                    prune_unreachable: bool = False,
                    keep_history: bool = False) -> VIResult:
    """Value Iteration. Синхрон (анхдагч) эсвэл in-place хэлбэрээр V-г θ хүртэл нийлүүлж,
    greedy policy-г буцаана. prune_unreachable=True бол G-д хүрэхгүй нүдийг хасна.
    keep_history=True үед давталт бүрийн V-г хадгална (демогийн анимацид)."""
    check_p(p)
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"γ нь (0, 1] завсарт байх ёстой, өгсөн: {gamma}")
    t0 = time.perf_counter()
    states = env.reachable_states() if prune_unreachable else env.states()
    V = {s: 0.0 for s in states}
    # Шилжилт ба шагналыг нэг удаа урьдчилан бодно (давталт бүрт env.transitions-ийг
    # дахин дуудахгүй) — тоон үр дүн q_value-тэй яг ижил, зөвхөн хурдан.
    table = {s: [[(pr, s2, env.reward(s, a, s2)) for pr, s2 in env.transitions(s, a, p)]
                 for a in ACTIONS]
             for s in states if not env.is_terminal(s)}
    deltas: list[float] = []
    history: list[dict[State, float]] = []
    updates = 0
    converged = False
    for _ in range(max_iter):
        delta = 0.0
        if in_place:
            for s in states:
                if env.is_terminal(s):
                    continue
                v = max(sum(pr * (r + gamma * V[s2]) for pr, s2, r in tr) for tr in table[s])
                delta = max(delta, abs(v - V[s]))
                V[s] = v
                updates += 1
        else:
            V_new = {}
            for s in states:
                if env.is_terminal(s):
                    V_new[s] = 0.0
                    continue
                V_new[s] = max(sum(pr * (r + gamma * V[s2]) for pr, s2, r in tr)
                               for tr in table[s])
                updates += 1
            delta = max(abs(V_new[s] - V[s]) for s in states)
            V = V_new                  # синхрон (бүх s-ийг хуучин V_k-аар) шинэчилнэ
        deltas.append(delta)
        if keep_history:
            history.append(dict(V))
        if delta < theta:
            converged = True
            break
    policy = greedy_policy(env, V, p, gamma)
    return VIResult(V, policy, len(deltas), converged, deltas,
                    (time.perf_counter() - t0) * 1000, updates, history)


def run_episode(env: GridWorld, policy: dict[State, str], p: float,
                rng: random.Random, max_steps: int = 200,
                gamma: float = 0.95) -> dict:
    """Policy-г дагаж нэг оролдлого (эпизод) явуулна.

    Буцаах: success, steps, return (хөнгөлөлтгүй нийлбэр),
            discounted_return (Σ γ^t·r_t — V(S)-тэй харьцуулах утга),
            trail, choose_us_per_step (үйлдэл сонгох дундаж хугацаа, мкс).
    Эхлэл = зорилго бол 0 алхамтай амжилт (11.17-нд олдсон алдаа)."""
    check_p(p)
    s = env.start
    total, disc, trail = 0.0, 0.0, [s]
    if env.is_terminal(s):
        return {"success": True, "steps": 0, "return": 0.0, "discounted_return": 0.0,
                "trail": trail, "choose_us_per_step": 0.0}
    choose_ns = 0
    for step in range(1, max_steps + 1):
        t = time.perf_counter_ns()
        a = policy[s]                  # хүснэгтээс уншина -> маш хурдан
        choose_ns += time.perf_counter_ns() - t
        s2 = env.sample_step(s, a, p, rng)
        r = env.reward(s, a, s2)
        total += r
        disc += gamma ** (step - 1) * r
        trail.append(s2)
        s = s2
        if env.is_terminal(s):
            return {"success": True, "steps": step, "return": total,
                    "discounted_return": disc, "trail": trail,
                    "choose_us_per_step": choose_ns / step / 1000}
    return {"success": False, "steps": max_steps, "return": total,
            "discounted_return": disc, "trail": trail,
            "choose_us_per_step": choose_ns / max_steps / 1000}
