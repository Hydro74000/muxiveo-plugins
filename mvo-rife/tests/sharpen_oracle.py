"""Oracle de la netteté du moteur (``--sharpen k``), écrit indépendamment des shaders (numpy / scipy, sans hasard).

y' = clamp(y + k · w(y) · d(y), min 3×3, max 3×3), puis garde HDR sur le maxRGB en code PQ 16 bits, reconstruit comme
``FrameStatsWriter::measure``, et arrondi floor(v + 0,5). Le poids w est calculé par cellules de 2 × 2 px ; `force_map`
donne la force par zone de la netteté adaptative (``--sharpen-max``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate1d, maximum_filter, minimum_filter

SIGMA_A = 1.0          # bande d = y − G(y, σ 1,0), aussi pré-lissage du tenseur
SIGMA_T = 0.968        # intégration du tenseur, en cellules de 2 px (2,0 px avec leur moyenne)
GAIN = 0.33            # hausse relative du détail par unité de force
COH = (0.20, 0.55)
CTR = (2.5, 6.0)
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


@dataclass(frozen=True)
class Fmt:
    width: int
    height: int
    depth: int = 10
    full_range: bool = False
    siting: str = "topleft"        # topleft | left | center
    kr: float = 0.2627
    kb: float = 0.0593

    @property
    def y_range(self) -> int:
        return (1 << self.depth) - 1 if self.full_range else 219 << (self.depth - 8)

    @property
    def s(self) -> float:
        """Échelle des seuils absolus (codes 10 bits à plage limitée : 1)."""
        return self.y_range / 876.0


def _kernel(sigma: float) -> np.ndarray:
    r = max(1, int(4.0 * sigma + 0.5))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / np.float32(sigma)) ** 2).astype(np.float32)
    return (k / k.sum()).astype(np.float32)


def _mirror_index(i: np.ndarray, n: int) -> np.ndarray:
    """Miroir sans répétition du bord, réfléchi autant de fois que nécessaire (n = 1 → 0)."""
    if n == 1:
        return np.zeros_like(i)
    p = 2 * (n - 1)
    i = np.mod(i, p)
    return np.where(i >= n, p - i, i)


def _conv1d(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    n = a.shape[axis]
    r = len(k) // 2
    if n > r:
        return correlate1d(a, k, axis=axis, mode="mirror").astype(np.float32)
    idx = _mirror_index(np.arange(-r, n + r), n)
    ext = np.take(a, idx, axis=axis)
    out = correlate1d(ext, k, axis=axis, mode="constant")
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(r, r + n)
    return out[tuple(sl)].astype(np.float32)


def gauss(y: np.ndarray, sigma: float) -> np.ndarray:
    k = _kernel(sigma)
    return _conv1d(_conv1d(y, k, 1), k, 0)


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(a)) / np.float32(b - a), 0, 1).astype(np.float32)
    return t * t * (np.float32(3) - np.float32(2) * t)


def noise_sigma(q: np.ndarray, s: float) -> float:
    """σn par histogramme : médiane basse de |Immerkær| sur les pixels intérieurs."""
    h, w = q.shape
    if h < 3 or w < 3:
        return 0.5 * s
    y = q.astype(np.float32)
    step = 2 if w >= 1280 else 1    # un pixel intérieur sur quatre, de coordonnées paires
    a = np.abs(
        y[:-2, :-2] - 2 * y[:-2, 1:-1] + y[:-2, 2:]
        - 2 * y[1:-1, :-2] + 4 * y[1:-1, 1:-1] - 2 * y[1:-1, 2:]
        + y[2:, :-2] - 2 * y[2:, 1:-1] + y[2:, 2:]
    )[step - 1::step, step - 1::step]
    width = s / 8.0
    bins = np.minimum((a / np.float32(width)).astype(np.int64), 511)
    hist = np.bincount(bins.ravel(), minlength=512)
    n = a.size
    if n == 0:
        return 0.5 * s
    k = -(-n // 2)
    cum = np.cumsum(hist)
    b = int(np.searchsorted(cum, k))
    before = int(cum[b - 1]) if b > 0 else 0
    m = b * width + width * (k - before) / int(hist[b])
    return max(m / 0.6745 / 6.0, 0.5 * s)


def weight(y: np.ndarray, s: float, sn: float, top: int) -> tuple[np.ndarray, np.ndarray]:
    """Poids w par cellule de 2 × 2 px et G(y, 1,0), arrondi à 16 bits (réutilisé pour la bande)."""
    g1 = (np.floor(np.clip(gauss(y, SIGMA_A) * (65535 / top) + 0.5, 0, 65535)) * (top / 65535)).astype(np.float32)
    k, r = _kernel(SIGMA_T), len(_kernel(SIGMA_T)) // 2
    even = np.pad(g1, ((0, g1.shape[0] % 2), (0, g1.shape[1] % 2)), mode="edge")   # dimension impaire : bord prolongé
    p = np.pad(even, ((1, 1), (2 * r + 1, 2 * r + 1)), mode="edge")   # sur les côtés : cellules sur G prolongé
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) / np.float32(2)
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) / np.float32(2)

    def cells(a: np.ndarray) -> np.ndarray:
        h, w = a.shape
        c = np.pad(a.reshape(h // 2, 2, w // 2, 2).mean((1, 3)), ((r, r), (0, 0)), mode="symmetric")
        return correlate1d(correlate1d(c, k, axis=1), k, axis=0)[r:-r, r:-r].astype(np.float32)

    jxx, jyy, jxy = cells(gx * gx), cells(gy * gy), cells(gx * gy)
    tr = jxx + jyy
    dl = np.sqrt(((jxx - jyy) / np.float32(2)) ** 2 + jxy ** 2)
    coh = np.float32(2) * dl / (tr + np.float32(1e-6 * s * s))
    ctr = np.sqrt(np.maximum(tr / np.float32(2) + dl, 0))
    w = smoothstep(*COH, coh) * smoothstep(*CTR, ctr / np.float32(sn))
    return w.astype(np.float32), g1


def upsample(a: np.ndarray, n: int, h: int, w: int) -> np.ndarray:
    """Carte à maille de n px, interpolée entre les centres des mailles."""
    def axis(size: int, count: int):
        c = np.clip((np.arange(size) + 0.5) / n - 0.5, 0, count - 1)
        i = c.astype(np.int64)
        return i, np.minimum(i + 1, count - 1), (c - i).astype(np.float32)

    ya, yb, fy = axis(h, a.shape[0])
    xa, xb, fx = axis(w, a.shape[1])
    rows = a[ya] + (a[yb] - a[ya]) * fy[:, None]
    return (rows[:, xa] + (rows[:, xb] - rows[:, xa]) * fx).astype(np.float32)


@dataclass
class Detail:
    """Relevé d'une trame par bloc de 16 px : énergie w · d² (un pixel sur quatre) et luma lissée réduite par 4."""
    sn: float
    energy: np.ndarray
    luma: np.ndarray


def detail(fmt: Fmt, y: np.ndarray) -> Detail:
    yf = y.astype(np.float32)
    sn = noise_sigma(yf, fmt.s)
    w, g1 = weight(yf, fmt.s, sn, (1 << fmt.depth) - 1)
    bh, bw = -(-w.shape[0] // 8), -(-w.shape[1] // 8)
    full = lambda a: np.pad(a, ((0, bh * 8 - a.shape[0]), (0, bw * 8 - a.shape[1])), mode="edge")  # noqa: E731
    g = g1[::2, ::2]
    energy = full(w * (yf[::2, ::2] - g) ** 2).reshape(bh, 8, bw, 8).mean((1, 3))
    return Detail(sn, energy, full(g).reshape(bh * 4, 2, bw * 4, 2).mean((1, 3)))


def force_map(fmt: Fmt, before: np.ndarray, after: np.ndarray, y: np.ndarray, t: float, base: float, top: float) -> np.ndarray:
    """Force par pixel d'une image interpolée y : détail moyen de ses deux trames d'origine accentuées à la base."""
    a, b, o = detail(fmt, before), detail(fmt, after), detail(fmt, y)
    x = np.arange(-12, 13)
    k = np.exp(-0.5 * (x / 4) ** 2)
    k /= k.sum()
    smooth = lambda e: correlate1d(correlate1d(e, k, axis=1, mode="nearest"), k, axis=0, mode="nearest")  # noqa: E731
    eps = 1e-4 * fmt.s ** 2
    ratio = np.sqrt((smooth(a.energy + (b.energy - a.energy) * t) + eps) / (smooth(o.energy) + eps))
    wanted = np.clip((ratio * (1 + GAIN * base) - 1) / GAIN, base, top)
    bh, bw = o.energy.shape
    move = np.abs(a.luma - b.luma).reshape(bh, 4, bw, 4).mean((1, 3)) / ((a.sn + b.sn) / 2)
    return upsample((base + smoothstep(0.8, 2.0, move) * (wanted - base)).astype(np.float32), 16, *y.shape)


def _taps(luma: int, chroma: int, sub: int, cosited: bool):
    x = np.arange(luma, dtype=np.float64)
    pos = x if sub == 1 else (x / 2.0 if cosited else (x - 0.5) / 2.0)
    a = np.minimum(np.floor(np.maximum(pos, 0)).astype(np.int64), chroma - 1)
    b = np.minimum(a + 1, chroma - 1)
    wgt = (pos - np.floor(pos)).astype(np.float32)
    neg = pos <= 0
    a[neg] = 0
    b[neg] = 0
    wgt[neg] = 0
    return a, b, wgt


class MaxRGB:
    """M(q) par pixel pour des plans U et V fixés : code PQ 16 bits de max(R', G', B'), comme `frame_stats.cpp`."""

    def __init__(self, fmt: Fmt, u: np.ndarray, v: np.ndarray):
        depth = fmt.depth
        if fmt.full_range:
            maxv = np.float32((1 << depth) - 1)
            self.y_off, self.y_scale = np.float32(0), np.float32(1) / maxv
            c_off, c_scale = np.float32(1 << (depth - 1)), np.float32(1) / maxv
        else:
            sc = np.float32(1 << (depth - 8))
            self.y_off, self.y_scale = np.float32(16) * sc, np.float32(1) / (np.float32(219) * sc)
            c_off, c_scale = np.float32(128) * sc, np.float32(1) / (np.float32(224) * sc)
        h, w = fmt.height, fmt.width
        ch, cw = u.shape
        sub_y, sub_x = -(-h // ch), -(-w // cw)
        tya, tyb, tyw = _taps(h, ch, sub_y, fmt.siting == "topleft")
        txa, txb, txw = _taps(w, cw, sub_x, fmt.siting != "center")

        def up(c: np.ndarray) -> np.ndarray:
            c = c.astype(np.float32)
            ca, cb = c[tya], c[tyb]
            row = ca + (cb - ca) * tyw[:, None]
            ra, rb = row[:, txa], row[:, txb]
            return ra + (rb - ra) * txw[None, :]

        self.cb = (up(u) - c_off) * c_scale
        self.cr = (up(v) - c_off) * c_scale
        self.kr, self.kb = np.float32(fmt.kr), np.float32(fmt.kb)
        self.kg = np.float32(1) - self.kr - self.kb
        self.cr_r = np.float32(2) * (np.float32(1) - self.kr)
        self.cb_b = np.float32(2) * (np.float32(1) - self.kb)

    @staticmethod
    def _code(x: np.ndarray) -> np.ndarray:
        return (np.clip(x, 0, 1) * np.float32(65535) + np.float32(0.5)).astype(np.uint32)

    def of(self, q: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
        """M pour des codes Y q et les chromas cb, cr correspondantes (même forme), ordre des opérations du CPU."""
        yy = (q.astype(np.float32) - self.y_off) * self.y_scale
        r = yy + self.cr_r * cr
        b = yy + self.cb_b * cb
        g = (yy - self.kr * r - self.kb * b) / self.kg
        return np.maximum(self._code(r), np.maximum(self._code(g), self._code(b)))

    def __call__(self, q: np.ndarray) -> np.ndarray:
        return self.of(q, self.cb, self.cr)


def guard(qc: np.ndarray, q_e: np.ndarray, bound: np.ndarray, m: MaxRGB) -> np.ndarray:
    """Plus grand q ≤ qc tel que M(q) ≤ borne pour toute hausse au-dessus de q_e ; aucun → q_e. Baisses libres."""
    out = qc.copy()
    idx = np.flatnonzero(qc.ravel() > q_e.ravel())
    if idx.size == 0:
        return out
    cb, cr = m.cb.ravel()[idx], m.cr.ravel()[idx]
    lo, hi, b = q_e.ravel()[idx].astype(np.int64), qc.ravel()[idx].astype(np.int64), bound.ravel()[idx]
    ok = m.of(hi, cb, cr) <= b
    res = np.where(ok, hi, lo)
    t = ~ok
    lo_t, hi_t, cb_t, cr_t, b_t = lo[t], hi[t], cb[t], cr[t], b[t]
    # lo_t : admis ou valeur gardée q_e ; hi_t : refusé. M croît avec q à chroma fixe : dichotomie.
    while True:
        open_ = hi_t - lo_t > 1
        if not open_.any():
            break
        mid = (lo_t + hi_t) // 2
        good = m.of(mid, cb_t, cr_t) <= b_t
        lo_t = np.where(open_ & good, mid, lo_t)
        hi_t = np.where(open_ & ~good, mid, hi_t)
    res[t] = lo_t
    out.ravel()[idx] = res
    return out


@dataclass
class Prepared:
    """Ce qui ne dépend pas de k pour une trame : q_e, w·d, bornage 3×3, borne de la garde."""
    q_e: np.ndarray
    wd: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    bound: np.ndarray
    m: MaxRGB
    sn: float
    peak0: int


def prepare(fmt: Fmt, y: np.ndarray, u: np.ndarray, v: np.ndarray, q0: np.ndarray | None = None) -> Prepared:
    """y : codes Y de la trame émise sans Netteté (q_e) ; q0 : codes sans D9 ni Netteté (défaut : q_e)."""
    q_e = y.astype(np.int64)
    yf = y.astype(np.float32)
    sn = noise_sigma(yf, fmt.s)
    w, g1 = weight(yf, fmt.s, sn, (1 << fmt.depth) - 1)
    wd = upsample(w, 2, *yf.shape) * (yf - g1)
    lo = minimum_filter(yf, size=3, mode="nearest")
    hi = maximum_filter(yf, size=3, mode="nearest")
    m = MaxRGB(fmt, u, v)
    m0 = m(q_e if q0 is None else q0.astype(np.int64))
    bound = maximum_filter(m0, size=3, mode="nearest").astype(np.int64) - 1
    return Prepared(q_e, wd.astype(np.float32), lo, hi, bound, m, sn, int(m0.max()))


def apply(p: Prepared, k: float | np.ndarray, depth: int = 10) -> np.ndarray:
    """Codes Y de la trame avec la Netteté k, constante ou par pixel (garde comprise)."""
    if np.max(k) <= 0:
        return p.q_e.copy()
    ys = np.clip(p.q_e.astype(np.float32) + np.float32(k) * p.wd, p.lo, p.hi)
    qc = np.clip(np.floor(ys + np.float32(0.5)), 0, (1 << depth) - 1).astype(np.int64)
    return guard(qc, p.q_e, p.bound, p.m)


def peak(p: Prepared, q: np.ndarray) -> int:
    return int(p.m(q).max())
