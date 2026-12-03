"""Агуулахын нүдэн орчин (Gridworld).

X долоо хоног (10.23–10.29) · Хариуцагч: Ариунбилэг

Төлөв  : роботын байрлал (x, y); x = багана (зүүнээс баруун), y = мөр (дээрээс доош).
Үйлдэл : 'U' дээш, 'D' доош, 'L' зүүн, 'R' баруун.
Дүрэм  : саад (#) эсвэл хил рүү чиглэсэн хөдөлгөөнд робот байрандаа үлдэнэ.
Шилжилт: p = 1   -> сонгосон чиглэл 100%.
         p = 0.8 -> сонгосон чиглэл 80%, хоёр хажуу чиглэл тус бүр 10%.
Шагнал : зорилгод (G) орох алхам +50, бусад алхам −1. G нь төгсгөлийн төлөв.

Зураглалын тэмдэгт: '.' чөлөөт нүд, '#' тавиур/саад, 'S' эхлэл, 'G' хүргэлтийн цэг.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from collections import deque

ACTIONS = ("U", "D", "L", "R")
DELTA = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
# Сонгосон чиглэлийн хоёр хажуу (90° эргэсэн) чиглэл
SIDES = {"U": ("L", "R"), "D": ("L", "R"), "L": ("U", "D"), "R": ("U", "D")}
ARROW = {"U": "↑", "D": "↓", "L": "←", "R": "→"}

GOAL_REWARD = 50.0
STEP_REWARD = -1.0

State = tuple[int, int]


def check_p(p: float) -> None:
    """Гулсалтын магадлал p нь [0, 1] завсарт байхыг шалгана, үгүй бол ValueError.
    (11.17-ны кодын шалгалт: p = 1.2 өгөхөд магадлалын нийлбэр 1.2 болдог байсан.)"""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p нь 0-ээс 1-ийн хооронд байх ёстой, өгсөн: {p}")


@dataclass
class GridWorld:
    grid: list[str]
    name: str = "map"

    def __post_init__(self) -> None:
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        if any(len(row) != self.width for row in self.grid):
            raise ValueError("Бүх мөр ижил урттай байх ёстой")
        self.start = self._find("S")
        self.goal = self._find("G")

    # ---------- ачаалах ----------
    @classmethod
    def from_string(cls, text: str, name: str = "map") -> "GridWorld":
        """Олон мөрт текстээс зураглал үүсгэнэ (хоосон мөр, захын зайг хаяна)."""
        rows = [r.strip() for r in text.strip().splitlines() if r.strip()]
        return cls(rows, name)

    @classmethod
    def from_file(cls, path: str | Path) -> "GridWorld":
        """maps/*.txt файлаас зураглал ачаална; нэр нь файлын нэр (жишээ нь m10_b)."""
        path = Path(path)
        return cls.from_string(path.read_text(encoding="utf-8"), path.stem)

    def _find(self, ch: str) -> State:
        """Зураглалаас ch тэмдэгтийн анхны байрлалыг (x, y) олно."""
        for y, row in enumerate(self.grid):
            x = row.find(ch)
            if x >= 0:
                return (x, y)
        raise ValueError(f"Зураглалд '{ch}' алга")

    # ---------- үндсэн дүрэм ----------
    def in_bounds(self, s: State) -> bool:
        """s нүд зураглалын хүрээн дотор эсэх."""
        x, y = s
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, s: State) -> bool:
        """s нүд хүрээн дотор бөгөөд саад биш эсэх."""
        return self.in_bounds(s) and self.grid[s[1]][s[0]] != "#"

    def states(self) -> list[State]:
        """Саад биш бүх нүд."""
        return [(x, y) for y in range(self.height) for x in range(self.width)
                if self.grid[y][x] != "#"]

    def is_terminal(self, s: State) -> bool:
        """Зорилго (G) бол төгсгөлийн төлөв."""
        return s == self.goal

    def move(self, s: State, a: str) -> State:
        """Тодорхой (p=1) хөдөлгөөн: саад/хил бол байрандаа үлдэнэ."""
        dx, dy = DELTA[a]
        nxt = (s[0] + dx, s[1] + dy)
        return nxt if self.is_free(nxt) else s

    def reward(self, s: State, a: str, s_next: State) -> float:
        """R(s, a, s'): G-д орвол +50, бусад алхам −1."""
        return GOAL_REWARD if s_next == self.goal else STEP_REWARD

    def transitions(self, s: State, a: str, p: float = 1.0) -> list[tuple[float, State]]:
        """P(s' | s, a)-г (магадлал, s') жагсаалтаар буцаана.
        Нэг s' рүү хоёр чиглэл хүргэвэл магадлалыг нь нэмнэ (жишээ нь хоёр тал хана)."""
        check_p(p)
        if self.is_terminal(s):
            return [(1.0, s)]
        side = (1.0 - p) / 2.0
        out: dict[State, float] = {}
        for direction, prob in ((a, p), (SIDES[a][0], side), (SIDES[a][1], side)):
            if prob <= 0:
                continue
            nxt = self.move(s, direction)
            out[nxt] = out.get(nxt, 0.0) + prob
        return [(pr, st) for st, pr in out.items()]

    def sample_step(self, s: State, a: str, p: float, rng: random.Random) -> State:
        """Магадлалт орчинд нэг алхмыг санамсаргүйгээр гүйцэтгэнэ."""
        check_p(p)
        u = rng.random()
        if u < p:
            direction = a
        elif u < p + (1 - p) / 2:
            direction = SIDES[a][0]
        else:
            direction = SIDES[a][1]
        return self.move(s, direction)

    def neighbors(self, s: State) -> list[State]:
        """Хайлтад (A*, BFS) хэрэглэх: байрандаа үлдэх хөдөлгөөнийг тооцохгүй."""
        out = []
        for a in ACTIONS:
            nxt = self.move(s, a)
            if nxt != s:
                out.append(nxt)
        return out

    def reachable_states(self) -> list[State]:
        """G-д хүрч чадах чөлөөт нүднүүд (G-ээс BFS).
        Хөдөлгөөн тэгш хэмтэй (хөрш рүү явж чадвал буцаж чадна) тул G-ээс хүрэх нүд
        нь G-д хүрч чадах нүдтэй ижил. Хаалттай нүдийг VI-аас хасахад ашиглана."""
        seen = {self.goal}
        q = deque([self.goal])
        while q:
            s = q.popleft()
            for nxt in self.neighbors(s):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return [s for s in self.states() if s in seen]

    def render(self, path: list[State] | None = None,
               policy: dict[State, str] | None = None) -> str:
        """ASCII зураг: зам '*' эсвэл policy-ийн сум."""
        rows = [list(r) for r in self.grid]
        if policy:
            for (x, y), a in policy.items():
                if rows[y][x] == ".":
                    rows[y][x] = ARROW[a]
        if path:
            for (x, y) in path:
                if rows[y][x] == ".":
                    rows[y][x] = "*"
        return "\n".join("".join(r) for r in rows)
