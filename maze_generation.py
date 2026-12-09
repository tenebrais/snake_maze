"""Deterministic orthogonal corridor graphs for the contact-aware snake."""

from collections import deque
from random import Random
from string import ascii_uppercase

from locomotion_v1 import Maze, CORRIDOR_R


# Columns, rows, and maximum extra corridors after carving the spanning tree.
MAZE_SIZES = {
    'compact': (4, 3, 1),
    'standard': (5, 4, 2),
    'large': (6, 5, 3),
}
GRID_SPACING = 3.0


def _distances(neighbors, start):
    distances = {start: 0}
    remaining = deque([start])
    while remaining:
        cell = remaining.popleft()
        for neighbor in neighbors[cell]:
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                remaining.append(neighbor)
    return distances


def generate_maze(seed: int, size: str, corridor_width=2*CORRIDOR_R) -> Maze:
    """Carve connected corridors on a grid, with an east-facing entrance."""
    if size not in MAZE_SIZES:
        raise ValueError(f'Unknown maze size: {size}')

    columns, rows, max_extra_corridors = MAZE_SIZES[size]
    rng = Random(seed)
    start = (0, 0)
    grid = [(x, y) for y in range(rows) for x in range(columns)]
    possible_corridors = []
    candidates = {cell: [] for cell in grid}
    for x, y in grid:
        cell = (x, y)
        for neighbor in ((x + 1, y), (x, y + 1)):
            if neighbor not in candidates or (cell == start and neighbor[0] == 0):
                continue
            possible_corridors.append((cell, neighbor))
            candidates[cell].append(neighbor)
            candidates[neighbor].append(cell)

    included = {start}
    frontier = [(start, neighbor) for neighbor in candidates[start]]
    corridors = []
    neighbors = {cell: [] for cell in grid}
    while frontier:
        cell, neighbor = frontier.pop(rng.randrange(len(frontier)))
        if neighbor in included:
            continue
        included.add(neighbor)
        corridors.append((cell, neighbor))
        neighbors[cell].append(neighbor)
        neighbors[neighbor].append(cell)
        frontier.extend((neighbor, other) for other in candidates[neighbor] if other not in included)

    extra_corridors = rng.randint(0, max_extra_corridors)
    rng.shuffle(possible_corridors)
    for cell, neighbor in possible_corridors:
        if extra_corridors == 0:
            break
        # Prefer loops that go beyond a single grid square.
        if _distances(neighbors, cell)[neighbor] < 5:
            continue
        corridors.append((cell, neighbor))
        neighbors[cell].append(neighbor)
        neighbors[neighbor].append(cell)
        extra_corridors -= 1

    distances = _distances(neighbors, start)
    leaves = [cell for cell in grid if cell != start and len(neighbors[cell]) == 1]
    goal = max(leaves or distances, key=distances.get)
    labels = [letter for letter in ascii_uppercase if letter not in {'S', 'G'}]
    labels.extend(first + last for first in ascii_uppercase for last in ascii_uppercase)
    names = {start: 'S', goal: 'G'}
    names.update(zip((cell for cell in grid if cell not in (start, goal)), labels))
    nodes = {names[cell]: (cell[0] * GRID_SPACING, cell[1] * GRID_SPACING) for cell in grid}
    edges = [(names[cell], names[neighbor]) for cell, neighbor in corridors]
    return Maze(nodes, edges, corridor_width=corridor_width)
