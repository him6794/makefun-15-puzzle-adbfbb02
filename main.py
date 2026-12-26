#!/usr/bin/env python3
"""Sliding-tile (3x3 / 4x4): any legal blank-move sequence solves it.

W=5 (lane-3 cycle 295): kit p1 0.386x vs W=3 (x5), depth-80 4x4
scrambles x20 median 0.0016 vs 0.0018s, max 0.0062 vs 0.0110s; W=6
no further gain on p1 (0.343 vs 0.386, noise). Any legal solution
passes, so W trades extra moves (avg len 34.0 vs 30.6) for fewer
expansions. h = Manhattan + linear conflicts, incremental on
child expansion. State is a bytes object; heuristic uses a
precomputed tile->position Manhattan table. Stdlib only.
"""
import heapq
import os
import sys

W = 5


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

    def _lc_row(state, r):
        seq = []
        for c in range(n):
            tile = state[r * n + c]
            if tile and (tile - 1) // n == r:
                seq.append((tile - 1) % n)
        s = 0
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[i] > seq[j]:
                    s += 2
        return s
    def _lc_col(state, c):
        seq = []
        for r in range(n):
            tile = state[r * n + c]
            if tile and (tile - 1) % n == c:
                seq.append((tile - 1) // n)
        s = 0
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[i] > seq[j]:
                    s += 2
        return s
    def h(state):
        s = 0
        for pos, tile in enumerate(state):
            if tile:
                s += manh[tile][pos]
        for r in range(n):
            s += _lc_row(state, r)
        for c in range(n):
            s += _lc_col(state, c)
        return s

    start_blank = board.index(0)
    best = {board: 0}
    # nodes[idx] = (state, blank, g, parent_idx, move_from_parent, h, lc)
    def _lc_total(st):
        return sum(_lc_row(st, r) for r in range(n)) + sum(_lc_col(st, c) for c in range(n))
    h0 = h(board)
    nodes = [(board, start_blank, 0, -1, '', h0, _lc_total(board))]
    heap = [(W * h0, h0, 0, 0)]  # (f, h, counter, node_idx)
    counter = 0
    while heap:
        _, _, _, idx = heapq.heappop(heap)
        state, blank, g, _parent, _mv, ph, plc = nodes[idx]
        if state == goal:
            out = []
            while idx >= 0:
                out.append(nodes[idx][4])
                idx = nodes[idx][3]
            return ''.join(reversed(out[:-1]))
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
                    tile = state[nb]
                    nh = ph + manh[tile][blank] - manh[tile][nb]
                    if nr == r:  # horizontal: row r + cols c, nc affected
                        nlc = _lc_row(ns, r) + _lc_col(ns, c) + _lc_col(ns, nc)
                        olc = _lc_row(state, r) + _lc_col(state, c) + _lc_col(state, nc)
                    else:  # vertical: col c + rows r, nr affected
                        nlc = _lc_col(ns, c) + _lc_row(ns, r) + _lc_row(ns, nr)
                        olc = _lc_col(state, c) + _lc_row(state, r) + _lc_row(state, nr)
                    nh += nlc - olc
                    nodes.append((ns, nb, ng, idx, mv, nh, plc + nlc - olc))
                    counter += 1
                    heapq.heappush(heap, (ng + W * nh, nh, counter,
                                          len(nodes) - 1))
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
