"""
A* Maze Solver with pyamaze (graphical Python Maze World)

Shows:
  - blue cells   : every cell A* explored (the search)
  - yellow cells : the route A* discovered back from the goal
  - red/orange   : the final shortest path walked from start to goal
  - labels       : final path length and search length

Install:  pip install pyamaze
Run:      python astar_pyamaze.py
"""

from pyamaze import maze, agent, COLOR, textLabel
from queue import PriorityQueue


def h(cell1, cell2):
    """Manhattan distance heuristic."""
    x1, y1 = cell1
    x2, y2 = cell2
    return abs(x1 - x2) + abs(y1 - y2)


def aStar(m, goal=(1, 1)):
    start = (m.rows, m.cols)          # pyamaze agents start bottom-right

    g_score = {cell: float("inf") for cell in m.grid}
    g_score[start] = 0
    f_score = {cell: float("inf") for cell in m.grid}
    f_score[start] = h(start, goal)

    open_set = PriorityQueue()
    open_set.put((h(start, goal), h(start, goal), start))

    aPath = {}                        # child -> parent (what the yellow trail shows)
    searchPath = [start]              # every cell expanded (blue)

    while not open_set.empty():
        currCell = open_set.get()[2]
        searchPath.append(currCell)

        if currCell == goal:
            break

        for d in "ESNW":
            if m.maze_map[currCell][d] == True:
                if d == "E":
                    childCell = (currCell[0], currCell[1] + 1)
                elif d == "W":
                    childCell = (currCell[0], currCell[1] - 1)
                elif d == "N":
                    childCell = (currCell[0] - 1, currCell[1])
                else:  # "S"
                    childCell = (currCell[0] + 1, currCell[1])

                temp_g = g_score[currCell] + 1
                temp_f = temp_g + h(childCell, goal)

                if temp_f < f_score[childCell]:
                    g_score[childCell] = temp_g
                    f_score[childCell] = temp_f
                    open_set.put((temp_f, h(childCell, goal), childCell))
                    aPath[childCell] = currCell

    # Rebuild the final path in forward order (start -> goal)
    fwdPath = {}
    cell = goal
    while cell != start:
        fwdPath[aPath[cell]] = cell
        cell = aPath[cell]

    return searchPath, aPath, fwdPath


if __name__ == "__main__":
    m = maze(20, 30)                  # rows, cols
    m.CreateMaze(loopPercent=30)      # loops create multiple routes

    searchPath, aPath, fwdPath = aStar(m)

    # Blue: the search (explored cells)
    a = agent(m, footprints=True, color=COLOR.blue, filled=True)
    # Yellow: the route A* found, drawn from the goal side
    b = agent(m, 1, 1, footprints=True, color=COLOR.yellow, filled=True,
              goal=(m.rows, m.cols))
    # Red: the final shortest path from start to goal
    c = agent(m, footprints=True, color=COLOR.red, goal=(1, 1))

    m.tracePath({a: searchPath}, delay=200)
    m.tracePath({b: aPath}, delay=200)
    m.tracePath({c: fwdPath}, delay=200)

    textLabel(m, "A Star Path Length", len(fwdPath) + 1)
    textLabel(m, "A Star Search Length", len(searchPath))

    m.run()
