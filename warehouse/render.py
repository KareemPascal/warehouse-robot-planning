"""Pygame drawing of a Fleet: shapes only, no image assets."""
from __future__ import annotations

import pygame

from .fleet import Fleet

FLOOR, SHELF, GRIDLINE = (244, 243, 239), (62, 66, 75), (230, 228, 222)
STATION, PERSON, TEXT = (40, 120, 80), (125, 60, 160), (30, 30, 30)
ROBOT, ROBOT_EDGE = (45, 95, 200), (20, 45, 110)
# priority 1 (low) -> 5 (urgent): one hue, light -> dark
PRIO = {1: (253, 208, 162), 2: (253, 174, 107), 3: (241, 105, 19), 4: (204, 76, 2), 5: (140, 45, 4)}


def draw(surface: pygame.Surface, fleet: Fleet, cell: int, font: pygame.font.Font, hud: bool = True) -> None:
    g = fleet.grid
    surface.fill(FLOOR)
    for r in range(g.rows):
        for c in range(g.cols):
            rect = (c * cell, r * cell, cell, cell)
            if g.occ[r, c]:
                pygame.draw.rect(surface, SHELF, rect)
            else:
                pygame.draw.rect(surface, GRIDLINE, rect, 1)
    sr, sc = fleet.station
    pygame.draw.rect(surface, STATION, (sc * cell, sr * cell, cell, cell))
    pygame.draw.rect(surface, STATION, (sc * cell - 2, sr * cell - 2, cell + 4, cell + 4), 2)

    for o in fleet.orders:
        r, c = o.pos
        pygame.draw.rect(surface, PRIO[o.prio], (c * cell + 2, r * cell + 2, cell - 4, cell - 4))

    for robot in fleet.robots:                       # planned routes, thin
        if len(robot.path) > 1:
            pts = [(c * cell + cell // 2, r * cell + cell // 2) for r, c in robot.path]
            pygame.draw.lines(surface, (120, 150, 220), False, pts, 2)

    for r, c in fleet.people:
        pygame.draw.circle(surface, PERSON, (c * cell + cell // 2, r * cell + cell // 2), cell // 2)

    for robot in fleet.robots:
        r, c = robot.pos
        rect = pygame.Rect(c * cell + 1, r * cell + 1, cell - 2, cell - 2)
        pygame.draw.rect(surface, ROBOT, rect, border_radius=3)
        pygame.draw.rect(surface, ROBOT_EDGE, rect, 1, border_radius=3)
        if robot.state == "to_drop":                 # carrying: show the parcel
            pygame.draw.rect(surface, PRIO[robot.order.prio], rect.inflate(-cell // 2, -cell // 2))

    if hud:
        s = fleet.stats
        text = f"t={fleet.t}  delivered={s.delivered}  open orders={len(fleet.orders)}  replans={s.replans}"
        y0 = g.rows * cell
        pygame.draw.rect(surface, FLOOR, (0, y0, surface.get_width(), surface.get_height() - y0))
        surface.blit(font.render(text, True, TEXT, FLOOR), (6, y0 + 4))
        x, y = 6, y0 + 22                            # legend: icon + label
        for kind, label in (("robot", "robot"), ("person", "person"), ("order", "order (darker = more urgent)"),
                            ("station", "packing station")):
            box = pygame.Rect(x, y + 1, 11, 11)
            if kind == "robot":
                pygame.draw.rect(surface, ROBOT, box, border_radius=3)
            elif kind == "person":
                pygame.draw.circle(surface, PERSON, box.center, 6)
            elif kind == "order":
                for i, p in enumerate((1, 3, 5)):
                    pygame.draw.rect(surface, PRIO[p], (x + i * 12, y + 2, 10, 10))
                box.width = 34
            else:
                pygame.draw.rect(surface, STATION, box)
            img = font.render(label, True, TEXT, FLOOR)
            surface.blit(img, (box.right + 5, y))
            x = box.right + 5 + img.get_width() + 16
