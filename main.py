#!/usr/bin/env python3
"""Sliding-tile (3x3 / 4x4): any legal blank-move sequence solves it.

W is kept at 2: at W=1 (plain A*) expansions grow sharply on hard
boards; at W=3 solutions get ragged without a big time gain.

Weighted A* (f = g + W * Manhattan) with a best-g table; the goal
does not need to be optimal, so W=2 trades a few extra moves for far
fewer expansions. State is a bytes object; heuristic uses a
precomputed tile->position Manhattan table. Stdlib only.
"""
import heapq
import os
import sys

W = 2


def solve_board(board, n):
    goal = bytes(range(1, n * n)) + b'\x00'
    if board == goal:
        return ''
    # manhattan[tile][pos] (tile 0 unused)
    manh = [[0] * (n * n) for _ in range(n * n)]
    for tile in range(1, n * n):
        gr, gc = divmod(tile - 1, n)
        for pos in range(n * n):
            r, c = divmod(pos, n)
            manh[tile][pos] = abs(r - gr) + abs(c - gc)

    def h(state):
        s = 0
        for pos, tile in enumerate(state):
            if tile:
                s += manh[tile][pos]
        # linear conflict: +2 per pair of tiles in their goal row/col
        # but in reversed order
        for r in range(n):
            seq = []
            for c in range(n):
                tile = state[r * n + c]
                if tile and (tile - 1) // n == r:
                    seq.append((tile - 1) % n)
            for i in range(len(seq)):
                for j in range(i + 1, len(seq)):
                    if seq[i] > seq[j]:
                        s += 2
        for c in range(n):
            seq = []
            for r in range(n):
                tile = state[r * n + c]
                if tile and (tile - 1) % n == c:
                    seq.append((tile - 1) // n)
            for i in range(len(seq)):
                for j in range(i + 1, len(seq)):
                    if seq[i] > seq[j]:
                        s += 2
        return s

    start_blank = board.index(0)
    best = {board: 0}
    # heap entries: (f, h, counter, state, blank, moves)
    heap = [(W * h(board), h(board), 0, board, start_blank, '')]
    counter = 0
    while heap:
        _, _, _, state, blank, moves = heapq.heappop(heap)
        g = len(moves)
        if state == goal:
            return moves
        if g > best.get(state, g + 1):
            continue
        r, c = divmod(blank, n)
        for dr, dc, mv in ((-1, 0, 'U'), (1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R')):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                nb = nr * n + nc
                lst = bytearray(state)
                lst[blank], lst[nb] = lst[nb], 0
                ns = bytes(lst)
                ng = g + 1
                if ng < best.get(ns, 1 << 30):
                    best[ns] = ng
                    nh = h(ns)
                    counter += 1
                    heapq.heappush(heap, (ng + W * nh, nh, counter, ns, nb,
                                          moves + mv))
    return ''  # unreachable for solvable boards


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    if os.path.isdir(in_dir):
        for name in sorted(x for x in os.listdir(in_dir) if x.endswith('.in')):
            with open(os.path.join(in_dir, name), 'rb') as fh:
                toks = fh.read().split()
            n = int(toks[0])
            board = bytes(int(x) for x in toks[1:1 + n * n])
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
                fh.write(solve_board(board, n) + '\n')
        return
    toks = sys.stdin.buffer.read().split()
    if not toks:
        return
    n = int(toks[0])
    board = bytes(int(x) for x in toks[1:1 + n * n])
    sys.stdout.write(solve_board(board, n) + '\n')


if __name__ == '__main__':
    main()
