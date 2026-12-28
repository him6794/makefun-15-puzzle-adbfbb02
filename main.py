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

W = 8  # cycle529: hard-walk depth100/150 x20 x2 seeds total 0.936 vs W=6 1.039s


def solve_board(board, n):
    goal = bytes(range(1, n * n)) + b'\x00'
    if board == goal:
        return ''
    # Parity gate: unsolvable boards return '' in O(n^2) instead of draining the heap.
    _inv = 0
    for _i, _t in enumerate(board):
        if _t:
            _inv += sum(1 for _u in board[_i + 1:] if _u and _u < _t)
    if n % 2:
        if _inv % 2:
            return ''
    elif (_inv + (n - board.index(0) // n)) % 2 == 0:
        return ''
    # manhattan[tile][pos] (tile 0 unused)
    manh = [[0] * (n * n) for _ in range(n * n)]
    for tile in range(1, n * n):
        gr, gc = divmod(tile - 1, n)
        for pos in range(n * n):
            r, c = divmod(pos, n)
            manh[tile][pos] = abs(r - gr) + abs(c - gc)

    _NB = []
    for _b in range(n * n):
        _r, _c = divmod(_b, n)
        _lst = []
        for _dr, _dc, _mv in ((-1, 0, 'U'), (1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R')):
            _nr, _nc = _r + _dr, _c + _dc
            if 0 <= _nr < n and 0 <= _nc < n:
                _lst.append((_nr * n + _nc, _mv))
        _NB.append(_lst)

    def _row_lc(st, r):
        seq = [st[r * n + c] for c in range(n) if st[r * n + c] and (st[r * n + c] - 1) // n == r]
        bad = 0
        for i in range(len(seq)):
            gi = (seq[i] - 1) % n
            for j in range(i + 1, len(seq)):
                if (seq[j] - 1) % n < gi: bad += 1
        return 2 * bad
    def _col_lc(st, c):
        seq = [st[r * n + c] for r in range(n) if st[r * n + c] and (st[r * n + c] - 1) % n == c]
        bad = 0
        for i in range(len(seq)):
            gi = (seq[i] - 1) // n
            for j in range(i + 1, len(seq)):
                if (seq[j] - 1) // n < gi: bad += 1
        return 2 * bad

    def _tile_col_contrib(st, c, r_tile):
        # Linear-conflict pairs involving only the tile at (r_tile, c)
        # in column c (goal-column tiles only).
        t = st[r_tile * n + c]
        if not t or (t - 1) % n != c:
            return 0
        gr_t = (t - 1) // n
        bad = 0
        for r in range(n):
            if r == r_tile:
                continue
            t2 = st[r * n + c]
            if t2 and (t2 - 1) % n == c:
                gr2 = (t2 - 1) // n
                if (r < r_tile and gr2 > gr_t) or (r > r_tile and gr2 < gr_t):
                    bad += 1
        return 2 * bad
    def _tile_row_contrib(st, r, c_tile):
        t = st[r * n + c_tile]
        if not t or (t - 1) // n != r:
            return 0
        gc_t = (t - 1) % n
        bad = 0
        for c in range(n):
            if c == c_tile:
                continue
            t2 = st[r * n + c]
            if t2 and (t2 - 1) // n == r:
                gc2 = (t2 - 1) % n
                if (c < c_tile and gc2 > gc_t) or (c > c_tile and gc2 < gc_t):
                    bad += 1
        return 2 * bad
    def _lc_full(st):
        return sum(_row_lc(st, r) for r in range(n)) + sum(_col_lc(st, c) for c in range(n))
    start_blank = board.index(0)
    best = {board: 0}
    # nodes[idx] = (state, blank, g, parent_idx, move_from_parent, h, lc)
    _lc0 = _lc_full(board)
    h0 = sum(manh[t][p] for p, t in enumerate(board) if t) + _lc0
    nodes = [(board, start_blank, 0, -1, '', h0, _lc0)]
    heap = [(W * h0, h0, 0, 0)]  # (f, h, counter, node_idx)
    counter = 0
    _push = heapq.heappush; _pop = heapq.heappop; _best_get = best.get; _NB_local = _NB
    _tcc = _tile_col_contrib; _trc = _tile_row_contrib
    while heap:
        _, _, _, idx = _pop(heap)
        state, blank, g, _parent, _mv, ph, plc = nodes[idx]
        if state == goal:
            out = []
            while idx >= 0:
                out.append(nodes[idx][4])
                idx = nodes[idx][3]
            return ''.join(reversed(out[:-1]))
        if g > _best_get(state, g + 1):
            continue
        _pb = nodes[_parent][1] if _parent >= 0 else -1
        _br, _bc = divmod(blank, n)
        for nb, mv in _NB_local[blank]:
            if nb == _pb:
                continue
            lst = bytearray(state)
            lst[blank], lst[nb] = lst[nb], 0
            ns = bytes(lst)
            ng = g + 1
            if ng < _best_get(ns, 1 << 30):
                best[ns] = ng
                tile = state[nb]
                nr, nc = divmod(nb, n)
                if _br == nr:
                    # Horizontal: only the moved tile's column contributions change.
                    nlc = plc - _tcc(state, nc, nr) + _tcc(ns, _bc, nr)
                else:
                    # Vertical: only the moved tile's row contributions change.
                    nlc = plc - _trc(state, nr, nc) + _trc(ns, _br, nc)
                nh = ph + manh[tile][blank] - manh[tile][nb] + nlc - plc
                nodes.append((ns, nb, ng, idx, mv, nh, nlc))
                counter += 1
                _push(heap, (ng + W * nh, nh, counter,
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
