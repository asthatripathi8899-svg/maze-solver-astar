"""
Project 1: Maze Solver using A* Search
--------------------------------------
- Maze/grid with start, goal and walls, modelled as nodes (row, col)
- A* search with a selectable heuristic (Manhattan or Euclidean)
- Returns the shortest path and handles unreachable cases
- Visualizes the search and final path (console, plus optional matplotlib plot)

Usage:
    python maze_solver.py                       # built-in demo maze
    python maze_solver.py --heuristic euclidean
    python maze_solver.py --random 20 40        # random 20x40 maze
    python maze_solver.py --unreachable         # demo of an unsolvable maze
    python maze_solver.py --plot                # also show a matplotlib plot
"""

import argparse
import heapq
import math
import random
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 1. Maze representation
# ---------------------------------------------------------------------------

WALL, OPEN = "#", "."


class Maze:
    """A grid maze. Every open cell is a node; neighbours are the open cells
    reachable by one step up, down, left or right (each edge costs 1)."""

    def __init__(self, rows):
        self.grid = [list(r) for r in rows]
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        self.start = self._find("S")
        self.goal = self._find("G")
        if self.start is None or self.goal is None:
            raise ValueError("Maze must contain both 'S' (start) and 'G' (goal).")

    def _find(self, symbol):
        for r, row in enumerate(self.grid):
            for c, ch in enumerate(row):
                if ch == symbol:
                    return (r, c)
        return None

    def is_open(self, node):
        r, c = node
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r][c] != WALL

    def neighbors(self, node):
        r, c = node
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if self.is_open(nxt):
                yield nxt

    @classmethod
    def random(cls, height, width, wall_prob=0.28, seed=None):
        """Random maze; start is top-left, goal is bottom-right."""
        rng = random.Random(seed)
        rows = [
            [WALL if rng.random() < wall_prob else OPEN for _ in range(width)]
            for _ in range(height)
        ]
        rows[0][0] = "S"
        rows[-1][-1] = "G"
        return cls(["".join(r) for r in rows])


# ---------------------------------------------------------------------------
# 2. Heuristics (both admissible for 4-directional movement with cost 1)
# ---------------------------------------------------------------------------

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


HEURISTICS = {"manhattan": manhattan, "euclidean": euclidean}


# ---------------------------------------------------------------------------
# 3. A* search
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    path: list = field(default_factory=list)       # start -> goal (empty if none)
    explored: list = field(default_factory=list)   # nodes in the order expanded
    found: bool = False

    @property
    def cost(self):
        return len(self.path) - 1 if self.found else None


def astar(maze, heuristic=manhattan):
    start, goal = maze.start, maze.goal

    counter = 0  # tie-breaker so the heap never compares nodes
    open_heap = [(heuristic(start, goal), counter, start)]
    g_score = {start: 0}
    came_from = {}
    closed = set()
    explored = []

    while open_heap:
        _, _, current = heapq.heappop(open_heap)

        if current in closed:          # stale heap entry
            continue
        closed.add(current)
        explored.append(current)

        if current == goal:
            return SearchResult(_reconstruct(came_from, current), explored, True)

        for nxt in maze.neighbors(current):
            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                counter += 1
                f = tentative_g + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f, counter, nxt))

    # Open set exhausted without reaching the goal: unreachable.
    return SearchResult([], explored, False)


def _reconstruct(came_from, node):
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    return path[::-1]


# ---------------------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------------------

def render_console(maze, result):
    """'*' = final path, 'o' = explored but not on the path."""
    path = set(result.path)
    explored = set(result.explored)
    lines = []
    for r in range(maze.height):
        row = []
        for c in range(maze.width):
            node, ch = (r, c), maze.grid[r][c]
            if ch in ("S", "G", WALL):
                row.append(ch)
            elif node in path:
                row.append("*")
            elif node in explored:
                row.append("o")
            else:
                row.append(" ")
        lines.append("".join(row))
    return "\n".join(lines)


def plot_matplotlib(maze, result, title):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("(matplotlib not installed; run `pip install matplotlib` for the plot)")
        return

    # 0 open, 1 wall, 2 explored, 3 path
    data = [[1 if maze.grid[r][c] == WALL else 0 for c in range(maze.width)]
            for r in range(maze.height)]
    for r, c in result.explored:
        data[r][c] = 2
    for r, c in result.path:
        data[r][c] = 3

    cmap = ListedColormap(["white", "black", "#bcd7ff", "#ff9f1c"])
    fig, ax = plt.subplots(figsize=(8, 8 * maze.height / maze.width + 0.5))
    ax.imshow(data, cmap=cmap, vmin=0, vmax=3)
    ax.scatter(maze.start[1], maze.start[0], c="green", s=120, marker="o", label="Start")
    ax.scatter(maze.goal[1], maze.goal[0], c="red", s=120, marker="X", label="Goal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 5. Demo mazes + CLI
# ---------------------------------------------------------------------------

DEMO = [
    "S.#.......",
    ".##.####..",
    "....#..#..",
    ".####.##.#",
    "......#...",
    "####.##.#.",
    "...#....#.",
    ".#.####.#.",
    ".#......#G",
]

UNREACHABLE = [
    "S..#....",
    "...#....",
    "####....",
    "....###.",
    "....#..G",
]


def run(maze, heuristic_name, plot):
    result = astar(maze, HEURISTICS[heuristic_name])

    print(render_console(maze, result))
    print("-" * maze.width)
    print(f"Heuristic      : {heuristic_name}")
    print(f"Nodes expanded : {len(result.explored)}")
    if result.found:
        print(f"Path length    : {result.cost} steps")
        print(f"Path           : {' -> '.join(map(str, result.path))}")
        title = f"A* ({heuristic_name}): {result.cost} steps, {len(result.explored)} expanded"
    else:
        print("No path exists: the goal is unreachable from the start.")
        title = f"A* ({heuristic_name}): goal unreachable"
    print("Legend: S start, G goal, # wall, * path, o explored")

    if plot:
        plot_matplotlib(maze, result, title)


def main():
    p = argparse.ArgumentParser(description="Maze solver using A* search")
    p.add_argument("--heuristic", choices=HEURISTICS, default="manhattan")
    p.add_argument("--random", nargs=2, type=int, metavar=("ROWS", "COLS"),
                   help="solve a random maze of this size")
    p.add_argument("--seed", type=int, default=None, help="seed for --random")
    p.add_argument("--unreachable", action="store_true",
                   help="run the unsolvable demo maze")
    p.add_argument("--plot", action="store_true", help="show a matplotlib plot")
    args = p.parse_args()

    if args.random:
        maze = Maze.random(*args.random, seed=args.seed)
    elif args.unreachable:
        maze = Maze(UNREACHABLE)
    else:
        maze = Maze(DEMO)

    run(maze, args.heuristic, args.plot)


if __name__ == "__main__":
    main()
