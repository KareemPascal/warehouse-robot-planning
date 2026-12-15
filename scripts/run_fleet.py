"""Watch the fleet, or record it.

    python scripts/run_fleet.py                     # interactive window
    python scripts/run_fleet.py --gif assets/fleet.gif --ticks 300

Window controls: left-click a free cell to place an order (priority = last
number key 1-5 pressed), SPACE pause, +/- speed, ESC quit.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from warehouse.fleet import Fleet, Order  # noqa: E402
from warehouse.grid import Grid  # noqa: E402

CELL, HUD = 14, 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=5)
    ap.add_argument("--people", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gif", type=str, default=None)
    ap.add_argument("--ticks", type=int, default=300)
    args = ap.parse_args()
    if args.gif:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    from warehouse.render import draw

    pygame.init()
    fleet = Fleet(Grid.load(), n_robots=args.robots, n_people=args.people, seed=args.seed)
    size = (fleet.grid.cols * CELL, fleet.grid.rows * CELL + HUD)
    font = pygame.font.Font(None, 20)

    if args.gif:
        from PIL import Image
        surface = pygame.Surface(size)
        frames = []
        for _ in range(args.ticks):
            fleet.step()
            draw(surface, fleet, CELL, font)
            frames.append(Image.frombytes("RGB", size, pygame.image.tobytes(surface, "RGB"))
                          .convert("P", palette=Image.ADAPTIVE, colors=32))
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
        print(f"wrote {args.gif} ({len(frames)} frames)", fleet.summary())
        return

    screen = pygame.display.set_mode(size)
    pygame.display.set_caption("Warehouse fleet: A* + task allocation")
    clock, paused, fps, prio = pygame.time.Clock(), False, 8, 3
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                print(fleet.summary())
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.unicode in "12345" and e.unicode:
                    prio = int(e.unicode)
                elif e.unicode in "+=":
                    fps = min(60, fps + 4)
                elif e.unicode == "-":
                    fps = max(2, fps - 4)
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                cell = (e.pos[1] // CELL, e.pos[0] // CELL)
                if fleet.grid.is_free(cell) and all(o.pos != cell for o in fleet.orders):
                    fleet.orders.append(Order(cell, prio, fleet.t))
        if not paused:
            fleet.step()
        draw(screen, fleet, CELL, font)
        pygame.display.flip()
        clock.tick(fps)


if __name__ == "__main__":
    main()
