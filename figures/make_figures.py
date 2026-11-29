"""Draws the home-page figures as stand-alone SVG files.

Run:  python3 make_figures.py        (needs numpy only)
Every figure is one function near the bottom; change the numbers and re-run.
Colours are the CSS variables in STYLE, with a dark-mode variant.
"""
import math
from itertools import combinations
import numpy as np

W = 420  # width of every drawing, in SVG units

STYLE = """<style>
  :root { --ink:#0e1116; --muted:#3b434e; --rule:#d5dae2; --accent:#7a1f2b; --bg:#f8f9fb; }
  @media (prefers-color-scheme: dark) {
    :root { --ink:#e7eaee; --muted:#c3cad4; --rule:#2b313a; --accent:#e08a94; --bg:#12151a; }
  }
  text { font-family: Georgia, "Times New Roman", serif; font-size: 13px; fill: var(--muted); }
  .ink  { fill: var(--ink); }      .acc  { fill: var(--accent); }    .bg { fill: var(--bg); }
  .line { stroke: var(--ink); stroke-width: 1.2; fill: none; stroke-linecap: round; stroke-linejoin: round; }
  .thin { stroke: var(--ink); stroke-width: 0.9; fill: none; }
  .aline{ stroke: var(--accent); stroke-width: 2.2; fill: none; stroke-linecap: round; stroke-linejoin: round; }
  .axis { stroke: var(--rule); stroke-width: 1; fill: none; }
  .tri  { fill: var(--accent); fill-opacity: 0.16; }
  .open { fill: var(--bg); stroke: var(--ink); stroke-width: 1.2; }
  .mid  { text-anchor: middle; }   .end { text-anchor: end; }   .strong { fill: var(--ink); }
  .atext{ fill: var(--accent); }
</style>"""


def n(v):
    """Short number for SVG output."""
    return ('%.1f' % v).rstrip('0').rstrip('.')


def pts(points):
    return ' '.join('%s,%s' % (n(x), n(y)) for x, y in points)


def save(name, height, body, label):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" role="img" aria-label="%s">\n%s\n%s\n</svg>\n'
           % (W, height, label, STYLE, '\n'.join(body)))
    open(name + '.svg', 'w', encoding='utf-8').write(svg)
    print('%-16s %6.1f KB' % (name + '.svg', len(svg) / 1024))


# ---------------------------------------------------------------- torus in 3D
def torus3d(name='torus3d', R=1.0, r=0.47, tilt=57, spin=20, k=7, scale=128, height=290):
    """The Shrikhande graph: the 4 x 4 triangulation of the torus, drawn on the surface.
    This one uses fixed colours (a light, shaded surface), so it looks the same in dark mode."""
    paper, accent, ink = (248, 249, 251), (122, 31, 43), (14, 17, 22)
    mix = lambda a, b, t: '#%02x%02x%02x' % tuple(round(a[c] + (b[c] - a[c]) * t) for c in range(3))
    cx, cy = W / 2, height / 2 + 4
    th, ph = math.radians(tilt), math.radians(spin)

    def point(u, v):       # position and outward normal on the torus, then rotated to the camera
        p = np.array([(R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)])
        m = np.array([math.cos(v) * math.cos(u), math.cos(v) * math.sin(u), math.sin(v)])
        out = []
        for q in (p, m):
            x, y, z = q[0] * math.cos(ph) - q[1] * math.sin(ph), q[0] * math.sin(ph) + q[1] * math.cos(ph), q[2]
            out.append(np.array([x, y * math.cos(th) - z * math.sin(th), y * math.sin(th) + z * math.cos(th)]))
        return out

    def uv(i, j):          # lattice point (i, j) on the 4 x 4 grid
        return 2 * math.pi * (i + 0.5) / 4, 2 * math.pi * j / 4      # j = 1 is the ring along the top

    def screen(p):
        return cx + scale * p[0], cy - scale * p[1]

    light = np.array([-0.45, 0.55, 0.70]); light /= np.linalg.norm(light)
    facets = []            # (depth, kind, three screen points, darkness, three 3-d points)
    for i in range(4):
        for j in range(4):
            for kind, tri in (('u', [(i, j), (i + 1, j), (i, j + 1)]), ('d', [(i + 1, j), (i + 1, j + 1), (i, j + 1)])):
                A, B, C = [np.array(uv(*t)) for t in tri]
                for a in range(k):
                    for b in range(k - a):
                        small = [[(a, b), (a + 1, b), (a, b + 1)]]
                        if a + b < k - 1:
                            small.append([(a + 1, b), (a + 1, b + 1), (a, b + 1)])
                        for s in small:
                            P = [point(*(A + (B - A) * x / k + (C - A) * y / k)) for x, y in s]
                            normal = sum(q[1] for q in P) / 3
                            if normal[2] <= -0.12:    # faces away from the camera
                                continue
                            dark = 1 - (0.25 + 0.75 * max(0.0, float(normal @ light)))
                            facets.append((sum(q[0][2] for q in P) / 3, kind, [screen(q[0]) for q in P], dark, [q[0] for q in P]))
    facets.sort(key=lambda f: f[0])

    # depth buffer, used to hide the parts of edges and the vertices that lie behind the surface
    S = 2
    zbuf = np.full((height * S, W * S), -9.0)
    for depth, kind, sp, dark, p3 in facets:
        xs = [q[0] * S for q in sp]; ys = [q[1] * S for q in sp]
        x0, x1 = max(int(min(xs)), 0), min(int(max(xs)) + 1, W * S - 1)
        y0, y1 = max(int(min(ys)), 0), min(int(max(ys)) + 1, height * S - 1)
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9 or x1 < x0 or y1 < y0:
            continue
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        z = l0 * p3[0][2] + l1 * p3[1][2] + l2 * p3[2][2]
        block = zbuf[y0:y1 + 1, x0:x1 + 1]
        np.maximum(block, np.where(inside, z, -9.0), out=block)

    def visible(p, m):
        if m[2] <= 0.03:
            return False
        x, y = screen(p)
        return p[2] >= zbuf[min(int(y * S), height * S - 1), min(int(x * S), W * S - 1)] - 0.04

    body = []
    for depth, kind, sp, dark, p3 in facets:
        colour = mix(paper, accent, 0.18 + 0.50 * dark) if kind == 'u' else mix(paper, ink, 0.02 + 0.24 * dark)
        body.append('<polygon fill="%s" stroke="%s" stroke-width="0.8" stroke-linejoin="round" points="%s"/>' % (colour, colour, pts(sp)))
    edges = []
    for i in range(4):
        for j in range(4):
            edges += [((i, j), (i + 1, j)), ((i, j), (i, j + 1)), ((i + 1, j), (i, j + 1))]
    for a, b in edges:
        A, B = np.array(uv(*a)), np.array(uv(*b))
        run = []
        for t in np.linspace(0, 1, 41):
            p, m = point(*(A + (B - A) * t))
            if visible(p, m):
                run.append(screen(p))
            else:
                if len(run) > 1:
                    body.append('<polyline class="line" stroke="#0e1116" style="stroke:#0e1116" points="%s"/>' % pts(run))
                run = []
        if len(run) > 1:
            body.append('<polyline class="line" style="stroke:#0e1116" points="%s"/>' % pts(run))
    # one cycle that goes once around the hole (the ring along the top); no set of triangles bounds it
    ring = []
    for i in range(4):
        A, B = np.array(uv(i, 1)), np.array(uv(i + 1, 1))
        ring += [screen(point(*(A + (B - A) * t))[0]) for t in np.linspace(0, 1, 41)[:-1]]
    body.append('<polygon fill="none" stroke="#f8f9fb" stroke-width="7" stroke-linejoin="round" points="%s"/>' % pts(ring))
    body.append('<polygon fill="none" stroke="#7a1f2b" stroke-width="3.4" stroke-linejoin="round" points="%s"/>' % pts(ring))
    for i in range(4):
        for j in range(4):
            p, m = point(*uv(i, j))
            if visible(p, m):
                x, y = screen(p)
                body.append('<circle fill="#0e1116" cx="%s" cy="%s" r="3.6"/>' % (n(x), n(y)))
    save(name, height, body, 'The Shrikhande graph drawn on a torus, with its triangles shaded')


# ------------------------------------------------------------ flat torus grid
def torus_flat(a=62.0, height=262):
    h = a * math.sqrt(3) / 2
    x0, y0 = (W - 6 * a) / 2, height - 22
    P = lambda i, j: (x0 + a * i + a / 2 * j, y0 - h * j)
    body = []
    for i in range(4):
        for j in range(4):
            body.append('<polygon class="tri" points="%s"/>' % pts([P(i, j), P(i + 1, j), P(i, j + 1)]))
    for j in range(5):
        for i in range(4):
            body.append('<polyline class="line" points="%s"/>' % pts([P(i, j), P(i + 1, j)]))
    for i in range(5):
        for j in range(4):
            body.append('<polyline class="line" points="%s"/>' % pts([P(i, j), P(i, j + 1)]))
    for i in range(4):
        for j in range(4):
            body.append('<polyline class="line" points="%s"/>' % pts([P(i + 1, j), P(i, j + 1)]))
    # the same cycle as in the 3-d drawing: one row, which closes up because the two sides are identified
    body.append('<polyline class="aline" style="stroke-width:3.4" points="%s"/>' % pts([P(i, 1) for i in range(5)]))
    for i in range(5):
        for j in range(5):
            x, y = P(i, j)
            body.append('<circle class="%s" cx="%s" cy="%s" r="4"/>' % ('ink' if i < 4 and j < 4 else 'open', n(x), n(y)))
    save('torus-flat', height, body, 'The Shrikhande graph as a 4 by 4 triangulated torus, opposite sides identified')


# ------------------------------------------------------------------ Paley 13
def paley13(radius=120, height=290):
    cx, cy = W / 2, height / 2
    V = [(cx + radius * math.sin(2 * math.pi * k / 13), cy - radius * math.cos(2 * math.pi * k / 13)) for k in range(13)]
    adj = lambda a, b: (a - b) % 13 in (1, 3, 4, 9, 10, 12)
    body = []
    # the graph itself stays grey, so that the red cycle is the only colour in the picture
    for t in combinations(range(13), 3):
        if all(adj(a, b) for a, b in combinations(t, 2)):
            body.append('<polygon class="ink" fill-opacity="0.055" points="%s"/>' % pts([V[i] for i in t]))
    for a, b in combinations(range(13), 2):
        if adj(a, b):
            body.append('<polyline class="thin" style="stroke:var(--muted);stroke-width:0.8;stroke-opacity:0.75" points="%s"/>' % pts([V[a], V[b]]))
    # the outer cycle 0, 1, ..., 12: it is not a sum of triangle boundaries
    body.append('<polygon class="aline" style="stroke-width:5.5" points="%s"/>' % pts(V))
    for x, y in V:
        body.append('<circle class="ink" stroke="var(--bg)" stroke-width="1.6" cx="%s" cy="%s" r="5.4"/>' % (n(x), n(y)))
    save('paley13', height, body, 'The Paley graph on 13 vertices with its 26 triangles shaded and its outer cycle marked')


# ------------------------------------------------- all triangles on n points
def complete(m=6, radius=120, height=290):
    cx, cy = W / 2, height / 2
    V = [(cx + radius * math.sin(2 * math.pi * k / m), cy - radius * math.cos(2 * math.pi * k / m)) for k in range(m)]
    body = ['<polygon class="acc" fill-opacity="0.07" points="%s"/>' % pts([V[i] for i in t]) for t in combinations(range(m), 3)]
    body += ['<polyline class="thin" points="%s"/>' % pts([V[a], V[b]]) for a, b in combinations(range(m), 2)]
    body += ['<circle class="ink" cx="%s" cy="%s" r="4.4"/>' % (n(x), n(y)) for x, y in V]
    save('complete%d' % m, height, body, 'All %d triangles on %d points' % (math.comb(m, 3), m))


# ------------------------------------------------------- triangular graph T5
def t5(R=128, r=58, height=290):
    cx, cy = W / 2, height / 2 + 8
    ang = lambda k: math.radians(90 + 72 * k)
    V = {}
    for k in range(5):
        V[frozenset({k, (k + 1) % 5})] = (cx + R * math.cos(ang(k) + math.radians(36)), cy - R * math.sin(ang(k) + math.radians(36)))
        V[frozenset({(k - 1) % 5, (k + 1) % 5})] = (cx + r * math.cos(ang(k)), cy - r * math.sin(ang(k)))
    body = []
    for a, b in combinations(V, 2):
        if len(a & b) == 1:
            body.append('<polyline class="thin" points="%s"/>' % pts([V[a], V[b]]))
    for x, y in V.values():
        body.append('<circle class="ink" cx="%s" cy="%s" r="4.4"/>' % (n(x), n(y)))
    save('t5', height, body, 'The triangular graph T5, the line graph of K5')


# ----------------------------------------------- spectra of T_n, one row each
def spectrum_tn(rows=range(4, 11), height=292):
    left, right, top, step = 64, W - 22, 26, 34
    X = lambda e: left + e * (right - left) / 12
    body = []
    for e in range(0, 13, 2):
        body.append('<text class="mid" x="%s" y="%d">%d</text>' % (n(X(e)), height - 6, e))
    for row, m in enumerate(rows):
        y = top + step * row
        body.append('<line class="axis" x1="%s" y1="%d" x2="%s" y2="%d"/>' % (n(X(0)), y, n(X(12)), y))
        body.append('<text class="end" x="%d" y="%d"><tspan font-style="italic">n</tspan> = %d</text>' % (left - 22, y + 4, m))
        spectrum = [(0, math.comb(m, 2) - 1), (2, math.comb(m - 1, 2)), (m - 1, m * (m - 2) * (m - 4) // 3),
                    (m, math.comb(m - 1, 2)), (m + 2, math.comb(m - 1, 3))]
        for e, mult in spectrum:
            if mult:
                body.append('<circle class="%s" fill-opacity="0.85" cx="%s" cy="%d" r="%s"/>'
                            % ('acc' if e == 0 else 'ink', n(X(e)), y, n(1.25 * math.sqrt(mult))))
    save('spectrum-tn', height, body, 'Spectra of the edge up-Laplacian of the triangular graphs T4 to T10; disc area is multiplicity')


# ------------------------------------------------- single stem plot, n = 7
def stems(m=7, height=210):
    left, right, base, top = 36, W - 36, height - 34, 34
    spectrum = [(0, math.comb(m, 2) - 1), (2, math.comb(m - 1, 2)), (m - 1, m * (m - 2) * (m - 4) // 3),
                (m, math.comb(m - 1, 2)), (m + 2, math.comb(m - 1, 3))]
    big = max(mult for e, mult in spectrum)
    X = lambda e: left + e * (right - left) / (m + 2)
    body = ['<line class="axis" x1="16" y1="%d" x2="%d" y2="%d"/>' % (base, W - 16, base)]
    for e, mult in spectrum:
        y = base - (base - top) * mult / big
        c = 'accent' if e == 0 else 'ink'
        body.append('<line x1="%s" y1="%d" x2="%s" y2="%s" stroke="var(--%s)" stroke-width="2"/>' % (n(X(e)), base, n(X(e)), n(y), c))
        body.append('<circle cx="%s" cy="%s" r="4.4" fill="var(--%s)"/>' % (n(X(e)), n(y), c))
        body.append('<text class="mid %s" x="%s" y="%s">%d</text>' % ('atext' if e == 0 else 'strong', n(X(e)), n(y - 11), mult))
        body.append('<text class="mid" x="%s" y="%d">%d</text>' % (n(X(e)), base + 20, e))
    save('stems', height, body, 'Stem plot of the eigenvalues of the edge up-Laplacian of T7 with multiplicities')


# ------------------------------------- Lambda(t) and what is known about phi
def staircase(nmax=10, height=280):
    """Lambda(t) = max of phi(s) over s <= t is the staircase: Lambda(t) = n for C(n,3) <= t < C(n+1,3).
    phi(t) equals Lambda(t) at t = C(n,3) and is at most Lambda(t) - 1 strictly in between (n >= 5)."""
    left, right, base, top = 44, W - 18, height - 40, 22
    t0, tmax, vmax = 6, math.comb(nmax, 3) + 6, nmax + 0.6
    X = lambda t: left + (t - t0) * (right - left) / (tmax - t0)
    Y = lambda v: base - (v - 3) * (base - top) / (vmax - 3)
    body = ['<polyline class="axis" points="%s"/>' % pts([(left, top - 8), (left, base), (right, base)])]
    for v in range(4, nmax + 1):
        body.append('<text class="end" x="%d" y="%s">%d</text>' % (left - 8, n(Y(v) + 4), v))
    for m in range(5, nmax + 1):
        body.append('<text class="mid" x="%s" y="%d">%d</text>' % (n(X(math.comb(m, 3))), base + 18, math.comb(m, 3)))
    for m in range(5, nmax):              # phi(t) <= m - 1 strictly between C(m,3) and C(m+1,3)
        a, b = math.comb(m, 3) + 1, math.comb(m + 1, 3) - 1
        body.append('<polygon class="ink" fill-opacity="0.07" points="%s"/>'
                    % pts([(X(a), Y(m - 1)), (X(b), Y(m - 1)), (X(b), base), (X(a), base)]))
        body.append('<polyline class="line" style="stroke-width:1.6" points="%s"/>' % pts([(X(a), Y(m - 1)), (X(b), Y(m - 1))]))
    steps = [(X(t0), Y(4))]               # the staircase Lambda(t)
    for m in range(5, nmax + 1):
        steps += [(X(math.comb(m, 3)), Y(m - 1)), (X(math.comb(m, 3)), Y(m))]
    steps.append((X(tmax), Y(nmax)))
    body.append('<polyline class="aline" style="stroke-width:2.6" points="%s"/>' % pts(steps))
    for m in range(5, nmax + 1):          # phi = Lambda = m exactly at t = C(m,3)
        body.append('<circle class="acc" stroke="var(--bg)" stroke-width="1.4" cx="%s" cy="%s" r="5"/>' % (n(X(math.comb(m, 3))), n(Y(m))))
    it = '<tspan font-style="italic">%s</tspan>'
    body.append('<text class="end atext" x="%s" y="%s">Λ(%s)</text>' % (n(X(82)), n(Y(8) - 9), it % 't'))
    body.append('<text class="mid strong" x="%s" y="%s">%s(%s) ≤ Λ(%s) − 1</text>' % (n(X(102)), n(Y(8) + 18), it % 'φ', it % 't', it % 't'))
    body.append('<text class="end" x="%d" y="%d">%s</text>' % (right, base + 36, it % 't'))
    save('staircase', height, body, 'The staircase Lambda(t), with the known values and upper bounds of phi(t)')


# ------------------------------------------------ a filled cycle and a hole
def filled_hole(height=220):
    body = []
    cx, cy, R = 118, height / 2, 82
    rim = [(cx + R * math.cos(math.radians(90 + 60 * k)), cy - R * math.sin(math.radians(90 + 60 * k))) for k in range(6)]
    for k in range(6):
        body.append('<polygon class="tri" points="%s"/>' % pts([(cx, cy), rim[k], rim[(k + 1) % 6]]))
        body.append('<polyline class="thin" points="%s"/>' % pts([(cx, cy), rim[k]]))
    body.append('<polygon class="aline" points="%s"/>' % pts(rim))
    for x, y in rim + [(cx, cy)]:
        body.append('<circle class="ink" cx="%s" cy="%s" r="4.2"/>' % (n(x), n(y)))
    cx = W - 118
    pent = [(cx + R * math.cos(math.radians(90 + 72 * k)), cy + 4 - R * math.sin(math.radians(90 + 72 * k))) for k in range(5)]
    body.append('<polygon class="aline" points="%s"/>' % pts(pent))
    for x, y in pent:
        body.append('<circle class="ink" cx="%s" cy="%s" r="4.2"/>' % (n(x), n(y)))
    save('filled-hole', height, body, 'A cycle filled by triangles, and a five-cycle with no triangles')


# ------------------------------------- eigenvalues of a random cubic graph
def random_cubic(vertices=400, bins=40, height=230):
    rng = np.random.default_rng(1)
    bound = 2 * math.sqrt(2)
    while True:                             # random 3-regular graph by pairing half-edges
        stubs = rng.permutation(np.repeat(np.arange(vertices), 3))
        A = np.zeros((vertices, vertices))
        ok = True
        for a, b in stubs.reshape(-1, 2):
            if a == b or A[a, b]:
                ok = False; break
            A[a, b] = A[b, a] = 1
        if not ok:
            continue
        ev = np.sort(np.linalg.eigvalsh(A))
        if ev[-1] - ev[-2] > 1e-6 and max(abs(ev[0]), ev[-2]) <= bound:   # connected, and Ramanujan
            break
    print('   random cubic graph: second eigenvalue %.4f, smallest %.4f, bound %.4f' % (ev[-2], ev[0], bound))
    left, right, base = 26, W - 26, height - 34
    X = lambda x: left + (x + 3) / 6 * (right - left)
    density = lambda x: 3 * math.sqrt(max(8 - x * x, 0)) / (2 * math.pi * (9 - x * x))
    scale = (base - 24) / (1.15 * max(density(x) for x in np.linspace(-bound, bound, 400)))
    counts, edges = np.histogram(ev[:-1], bins=np.linspace(-3, 3, bins + 1))
    body = ['<line class="axis" x1="12" y1="%d" x2="%d" y2="%d"/>' % (base, W - 12, base)]
    for c, e in zip(counts, edges):
        if c:
            hgt = c / ((vertices - 1) * 6 / bins) * scale
            body.append('<rect class="ink" fill-opacity="0.26" x="%s" y="%s" width="%s" height="%s"/>'
                        % (n(X(e) + 0.7), n(base - hgt), n((right - left) / bins - 1.4), n(hgt)))
    body.append('<polyline class="aline" stroke-width="1.8" points="%s"/>'
                % pts([(X(x), base - density(x) * scale) for x in np.linspace(-bound, bound, 141)]))
    body.append('<line x1="%s" y1="%d" x2="%s" y2="%d" stroke="var(--accent)" stroke-width="2"/>' % (n(X(3)), base, n(X(3)), base - 46))
    body.append('<circle class="acc" cx="%s" cy="%d" r="4.4"/>' % (n(X(3)), base - 46))
    body.append('<text class="mid atext" x="%s" y="%d">3</text>' % (n(X(3)), base - 58))
    for value, label in ((-bound, '−2√2'), (0, '0'), (bound, '2√2')):
        body.append('<text class="mid" x="%s" y="%d">%s</text>' % (n(X(value)), base + 20, label))
    save('random', height, body, 'Eigenvalue histogram of a random 3-regular graph on 400 vertices with the Kesten-McKay density')


if __name__ == '__main__':
    # the two figures on the home page
    paley13()
    staircase()
    # the others are kept above in case you want them back:
    # torus3d(); torus3d(name='torus3d-top', tilt=34, spin=8, scale=112, height=300); torus_flat()
    # complete(6); spectrum_tn(); filled_hole(); stems(); t5(); random_cubic()
