"""Alt-piksel kenar konumu: ESF (kenar yayılım fonksiyonu) uydurma ve eğrilik düzeltmesi (CVA 1.0 ölçüm çekirdeği).

Kamera görüntüsünde keskin bir sınır, optik bulanıklık (PSF) yüzünden yumuşak bir geçiş olarak görünür.
Gauss PSF varsayımıyla düz bir kenarın profili

    I(s) = a + b · Φ((s − s₀) / σ)          (Φ: standart normal birikimli dağılım)

biçimindedir. ``fit_esf`` bu modeli ışın/kesit profiline Levenberg–Marquardt ile uydurur ve

* ``s0``    — kenar konumu (alt-piksel),
* ``sigma`` — kenar bulanıklığı (px; odak göstergesi),
* ``u_s0``  — kenar konumunun uydurma belirsizliği,

verir. Önceki yöntem (global ön plan / arka plan seviyesine göre %50 eşik geçişi + doğrusal ara değerleme)
ile farkı: seviyeleri **yerel** olarak uydurur, bu yüzden aydınlatma eğimi veya yanlış tahmin edilmiş
arka plan seviyesi kenarı kaydırmaz; ayrıca eşik yönteminin aksine kenar bölgesindeki tüm örnekleri kullanır.

Eğrilik düzeltmesi: Gauss bulanıklığı uygulanmış **dairesel** bir sınırda %50 seviye eğrisi gerçek sınırın
içine kayar: r₅₀ ≈ R − σ²/(2R). Küçük damarlarda (R ≈ 15 px, σ ≈ 4 px) bu çapta ≈ %3,5 küçüklük demektir ve
doğrusal pim regresyonu (D = a·px + b) bu 1/R'li hatayı tam gideremez. ``curvature_corrected_radius``
bu birinci derece düzeltmeyi uygular. Düzeltmenin işareti kontrast yönüne bağlı değildir: bulanık bir dairesel
sınırın %50 eğrisi her zaman dairenin merkezine doğru kayar (koyu disk, parlak disk veya halkanın deliği için aynı).

Qt içe aktarmaz; yalnızca NumPy (erf için Abramowitz–Stegun 7.1.26, |hata| < 1,5·10⁻⁷).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

SQRT2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def erf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return s * y


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(np.asarray(z) / SQRT2))


@dataclass(frozen=True)
class EsfFit:
    ok: bool
    s0: float | None = None           # kenar konumu (profil koordinatında)
    sigma: float | None = None        # kenar bulanıklığı (px)
    level_a: float | None = None      # s → −∞ seviyesi
    level_b: float | None = None      # basamak yüksekliği (işaretli)
    rms: float | None = None
    u_s0: float | None = None         # uydurma belirsizliği (k=1)
    reason: str = ""

    @property
    def contrast(self) -> float | None:
        return None if self.level_b is None else abs(self.level_b)


def fit_esf(s: np.ndarray, values: np.ndarray, s0_guess: float, sigma_guess: float = 1.5,
            max_iter: int = 60, min_contrast: float = 5.0) -> EsfFit:
    """``values(s)`` profiline Gauss ESF modelini uydurur. ``s`` artan sırada olmalıdır."""
    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(s)
    s, v = s[ok], v[ok]
    if len(s) < 6:
        return EsfFit(False, reason="profilde yeterli örnek yok")
    # başlangıç: iki uç bölgenin medyanı
    k = max(2, len(v) // 5)
    lo, hi = float(np.median(v[:k])), float(np.median(v[-k:]))
    b = hi - lo
    if abs(b) < min_contrast:
        return EsfFit(False, reason=f"kenar kontrastı düşük ({abs(b):.1f})")
    p = np.array([lo, b, float(s0_guess), max(float(sigma_guess), 0.3)])

    def model(q):
        z = (s - q[2]) / q[3]
        return q[0] + q[1] * norm_cdf(z), z

    f, z = model(p)
    r = v - f
    cost = float(r @ r)
    lam = 1e-3
    span = float(s[-1] - s[0])
    for _ in range(max_iter):
        phi = INV_SQRT_2PI * np.exp(-0.5 * z * z)
        jac = np.column_stack([np.ones_like(s), norm_cdf(z), -p[1] * phi / p[3], -p[1] * phi * z / p[3]])
        g = jac.T @ r
        h = jac.T @ jac
        improved = False
        for _ in range(15):
            try:
                step = np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-12), g)
            except np.linalg.LinAlgError:
                return EsfFit(False, reason="uydurma tekil")
            q = p + step
            q[3] = min(max(q[3], 0.2), span)
            fq, zq = model(q)
            rq = v - fq
            cq = float(rq @ rq)
            if cq <= cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
        conv = abs(cost - cq) <= 1e-12 * max(cost, 1.0) or abs(step[2]) < 1e-6
        p, f, z, r, cost = q, fq, zq, rq, cq
        lam = max(lam / 10.0, 1e-12)
        if conv:
            break
    if not (s[0] <= p[2] <= s[-1]):
        return EsfFit(False, reason="kenar profil penceresinin dışında")
    n = len(s)
    rms = math.sqrt(cost / n)
    u = None
    if n > 4:
        phi = INV_SQRT_2PI * np.exp(-0.5 * z * z)
        jac = np.column_stack([np.ones_like(s), norm_cdf(z), -p[1] * phi / p[3], -p[1] * phi * z / p[3]])
        try:
            cov = (cost / (n - 4)) * np.linalg.inv(jac.T @ jac)
            u = float(math.sqrt(max(cov[2, 2], 0.0)))
        except np.linalg.LinAlgError:
            u = None
    if abs(p[1]) < min_contrast:
        return EsfFit(False, reason=f"kenar kontrastı düşük ({abs(p[1]):.1f})")
    return EsfFit(True, float(p[2]), float(abs(p[3])), float(p[0]), float(p[1]), rms, u)


def threshold_crossing(s: np.ndarray, values: np.ndarray, level: float) -> float | None:
    """Önceki yöntem: ``level`` seviyesinin ilk geçişi, doğrusal ara değerleme (karşılaştırma için)."""
    v = np.asarray(values, dtype=np.float64)
    for i in range(len(v) - 1):
        a, b = v[i], v[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or a == b:
            continue
        if (a - level) * (b - level) <= 0:
            return float(s[i] + (level - a) / (b - a) * (s[i + 1] - s[i]))
    return None


RMS_NOISE_FACTOR = 3.0    # ışın artığı > 3 × görüntü gürültüsü → ışın tek kenar modeline uymuyor
RMS_FLOOR = 1.5           # gri düzey; neredeyse gürültüsüz görüntüde aşırı katılığı önler
CROWDED_ROOM_SIGMA = 2.0   # kesilmiş pencerede kenarın iki yanında en az bu kadar σ kalmalı


def estimate_noise_sigma(gray_f: np.ndarray) -> float:
    """Görüntü gürültüsünün standart sapması (Immerkær 1996, hızlı Laplasyen yöntemi)."""
    import cv2

    g = np.asarray(gray_f, dtype=np.float32)
    if g.ndim != 2 or min(g.shape) < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    lap = cv2.filter2D(g, -1, k)[1:-1, 1:-1]
    h, w = lap.shape
    return float(math.sqrt(math.pi / 2.0) * np.abs(lap).sum() / (6.0 * h * w))


def curvature_corrected_radius(r50: float, sigma: float) -> float:
    """Gauss bulanık dairesel sınırın %50 yarıçapından gerçek yarıçap (birinci derece): R ≈ r₅₀ + σ²/(2r₅₀).

    Kontrast yönünden bağımsızdır (delik için de +). σ ≥ r₅₀/2 ise düzeltme güvenilmez; değer
    değiştirilmeden döner (çağıran bunu düşük güven olarak işaretlemelidir).
    """
    if r50 <= 0 or sigma <= 0 or sigma >= 0.5 * r50:
        return r50
    return r50 + sigma * sigma / (2.0 * r50)


def isolate_edge_windows(prof: np.ndarray, center: np.ndarray, rel_level: float = 0.3, smooth: int = 3
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Her satırda (ışın profili) ``center`` yakınındaki ana kenarı komşu kenarlardan ayıran [lo, hi) aralığı.

    Ana gradyan tepesinden iki yana yürünür: önce tepenin yarısının altına inilir (gürültü kıpırtısında
    durmamak için), sonra |gradyan| artmaya başladığı vadiye kadar. Vadinin ötesinde tepenin ``rel_level``
    katından ve vadinin 2 katından büyük başka bir gradyan varsa (komşu kenar) pencere vadide kesilir.
    NaN içeren satırlar kesilmez.
    """
    import cv2

    P = np.asarray(prof, dtype=np.float64)
    n, m = P.shape
    lo = np.zeros(n, dtype=np.int64)
    hi = np.full(n, m, dtype=np.int64)
    if m < 5 or n == 0:
        return lo, hi
    finite = np.all(np.isfinite(P), axis=1)
    k = max(3, int(smooth) | 1)
    G = np.abs(np.gradient(np.where(np.isfinite(P), P, 0.0), axis=1))
    G = cv2.blur(G.astype(np.float32), (k, 1), borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    idx = np.arange(m)[None, :]
    c = np.clip(np.asarray(center, dtype=np.int64), 0, m - 1)[:, None]
    span = max(2, m // 6)
    near = np.abs(idx - c) <= span
    p = np.argmax(np.where(near, G, -np.inf), axis=1)
    rows = np.arange(n)
    peak = G[rows, p]
    use = finite & (peak > 0)

    def walk(direction: int) -> np.ndarray:
        i = p.copy()
        active = use.copy()
        for _ in range(m):
            nxt = i + direction
            can = active & (nxt >= 0) & (nxt < m)
            if not can.any():
                break
            gi = G[rows, i]
            gn = G[rows, np.clip(nxt, 0, m - 1)]
            move = can & ((gn <= gi) | (gi > 0.5 * peak))
            i = np.where(move, nxt, i)
            active = move
        return i

    for direction in (-1, +1):
        valley = walk(direction)
        beyond = idx > valley[:, None] if direction > 0 else idx < valley[:, None]
        other = np.max(np.where(beyond, G, -np.inf), axis=1)
        cut = use & (other > rel_level * peak) & (other > 2.0 * G[rows, valley])
        if direction > 0:
            hi = np.where(cut, valley + 1, hi)
        else:
            lo = np.where(cut, valley, lo)
    return lo, hi


def fit_esf_batch(S: np.ndarray, V: np.ndarray, W: np.ndarray, s0_guess: np.ndarray, sigma_guess: float = 1.5,
                  max_iter: int = 40, min_contrast: float = 5.0) -> dict[str, np.ndarray]:
    """``fit_esf``'in çok ışınlı, vektörel hali (her satır bağımsız bir profil).

    ``S``, ``V``: (n, m) konum ve değer; ``W``: (n, m) bool, kullanılacak örnekler (bitişik pencere).
    Dönüş: ``s0, sigma, a, b, rms, u_s0, ok`` dizileri.
    """
    S = np.asarray(S, dtype=np.float64)
    W = np.asarray(W, dtype=bool) & np.isfinite(V) & np.isfinite(S)
    V = np.where(W, V, 0.0).astype(np.float64)
    n, m = V.shape
    w = W.astype(np.float64)
    cnt = w.sum(axis=1)
    # başlangıç seviyeleri: pencerenin iki ucundaki %20'lik bölgenin medyanı
    order = np.cumsum(W, axis=1)                          # 1..cnt geçerli örnek sırası
    kk = np.maximum(2, (cnt // 5).astype(np.int64))[:, None]
    first = W & (order <= kk)
    last = W & (order > (cnt[:, None] - kk))
    with warnings.catch_warnings():               # tümü NaN satır → NaN (aşağıda ok0 ile elenir)
        warnings.simplefilter("ignore", RuntimeWarning)
        lo_lvl = np.nanmedian(np.where(first, V, np.nan), axis=1)
        hi_lvl = np.nanmedian(np.where(last, V, np.nan), axis=1)
    b0 = hi_lvl - lo_lvl
    ok0 = (cnt >= 6) & np.isfinite(b0) & (np.abs(b0) >= min_contrast)
    p = np.column_stack([np.nan_to_num(lo_lvl), np.nan_to_num(b0), np.asarray(s0_guess, dtype=np.float64),
                         np.full(n, max(float(sigma_guess), 0.3))])
    smin = np.where(W, S, np.inf).min(axis=1)
    smax = np.where(W, S, -np.inf).max(axis=1)
    span = np.where(ok0, smax - smin, 1.0)

    def resid(q):
        z = (S - q[:, 2:3]) / q[:, 3:4]
        Phi = norm_cdf(z)
        return (V - (q[:, 0:1] + q[:, 1:2] * Phi)) * w, z, Phi

    def jac(q, z, Phi):
        phi = INV_SQRT_2PI * np.exp(-0.5 * z * z)
        J = np.stack([np.ones_like(z), Phi, -q[:, 1:2] * phi / q[:, 3:4], -q[:, 1:2] * phi * z / q[:, 3:4]],
                     axis=2)
        return J * w[:, :, None]

    r, z, Phi = resid(p)
    cost = (r * r).sum(axis=1)
    lam = np.full(n, 1e-3)
    eye = np.eye(4)[None]
    for _ in range(max_iter):
        J = jac(p, z, Phi)
        Jt = J.transpose(0, 2, 1)
        g = (Jt @ r[:, :, None])[:, :, 0]
        H = Jt @ J
        D = np.einsum("nkk->nk", H)[:, :, None] * eye
        A = H + lam[:, None, None] * (D + 1e-12 * eye)
        A[~ok0] = eye[0]
        try:
            step = np.linalg.solve(A, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        q = p + step
        q[:, 3] = np.clip(q[:, 3], 0.2, span)
        rq, zq, Pq = resid(q)
        cq = (rq * rq).sum(axis=1)
        acc = ok0 & np.isfinite(cq) & (cq <= cost)
        p = np.where(acc[:, None], q, p)
        r = np.where(acc[:, None], rq, r)
        z = np.where(acc[:, None], zq, z)
        Phi = np.where(acc[:, None], Pq, Phi)
        cost = np.where(acc, cq, cost)
        lam = np.where(acc, np.maximum(lam / 10.0, 1e-12), np.minimum(lam * 10.0, 1e12))
        if np.all(~ok0 | (np.abs(step[:, 2]) < 1e-6) | (lam >= 1e12)):
            break
    J = jac(p, z, Phi)
    H = J.transpose(0, 2, 1) @ J
    u = np.full(n, np.nan)
    dof = cnt - 4
    good = ok0 & (dof > 0)
    if good.any():
        Hg = H[good]
        det_ok = np.abs(np.linalg.det(Hg)) > 1e-300
        inv = np.full_like(Hg, np.nan)
        if det_ok.any():
            inv[det_ok] = np.linalg.inv(Hg[det_ok])
        var = (cost[good] / dof[good]) * inv[:, 2, 2]
        u[good] = np.sqrt(np.clip(var, 0.0, None))
    rms = np.sqrt(cost / np.maximum(cnt, 1))
    ok = (ok0 & (p[:, 2] >= smin) & (p[:, 2] <= smax) & (np.abs(p[:, 1]) >= min_contrast)
          & np.all(np.isfinite(p), axis=1))
    return {"s0": p[:, 2], "sigma": np.abs(p[:, 3]), "a": p[:, 0], "b": p[:, 1], "rms": rms, "u_s0": u,
            "ok": ok, "lo_s": smin, "hi_s": smax}


def fit_esf2_batch(S: np.ndarray, V: np.ndarray, W: np.ndarray, s0_guess: np.ndarray, s1_guess: np.ndarray,
                   sigma_guess: float = 1.5, max_iter: int = 60, min_contrast: float = 5.0) -> dict[str, np.ndarray]:
    """İki basamaklı ESF: v = a + b·Φ((s−s0)/σ) + c·Φ((s−s1)/σ), ortak σ (aynı optik bulanıklık).

    İnce bir katmanın (ör. kesitte dış kılıf halkası) iki kenarı birbirine 2σ'dan yakınsa tek basamak modeli
    kayar; bu model iki kenarı birlikte çözer. ``s0`` ölçülmek istenen (ana) kenar, ``s1`` komşu kenardır.
    Dönüş: ``s0, s1, sigma, b, c, rms, u_s0, ok``.
    """
    S = np.asarray(S, dtype=np.float64)
    W = np.asarray(W, dtype=bool) & np.isfinite(V) & np.isfinite(S)
    V = np.where(W, V, 0.0).astype(np.float64)
    n, m = V.shape
    w = W.astype(np.float64)
    cnt = w.sum(axis=1)
    smin = np.where(W, S, np.inf).min(axis=1)
    smax = np.where(W, S, -np.inf).max(axis=1)
    s0g = np.asarray(s0_guess, dtype=np.float64)
    s1g = np.asarray(s1_guess, dtype=np.float64)
    sg = max(float(sigma_guess), 0.3)

    # Başlangıç seviyeleri: konum sabitken model a, b, c'de doğrusaldır → en küçük kareler
    def lin_init():
        Z0 = norm_cdf((S - s0g[:, None]) / sg)
        Z1 = norm_cdf((S - s1g[:, None]) / sg)
        A = np.stack([np.ones_like(S), Z0, Z1], axis=2) * w[:, :, None]
        At = A.transpose(0, 2, 1)
        H = At @ A + 1e-9 * np.eye(3)[None]
        return np.linalg.solve(H, (At @ (V * w)[:, :, None]))[:, :, 0]

    abc = lin_init()
    ok0 = (cnt >= 10) & np.all(np.isfinite(abc), axis=1) & (np.abs(abc[:, 1]) >= min_contrast)
    p = np.column_stack([abc, s0g, s1g, np.full(n, sg)])
    p[~ok0] = np.array([0.0, 1.0, 0.0, 0.0, -1.0, 1.0])
    span = np.where(ok0, smax - smin, 1.0)
    inner = s1g < s0g

    def resid(q):
        z0 = (S - q[:, 3:4]) / q[:, 5:6]
        z1 = (S - q[:, 4:5]) / q[:, 5:6]
        P0, P1 = norm_cdf(z0), norm_cdf(z1)
        return (V - (q[:, 0:1] + q[:, 1:2] * P0 + q[:, 2:3] * P1)) * w, z0, z1, P0, P1

    def jac(q, z0, z1, P0, P1):
        f0 = INV_SQRT_2PI * np.exp(-0.5 * z0 * z0)
        f1 = INV_SQRT_2PI * np.exp(-0.5 * z1 * z1)
        sgm = q[:, 5:6]
        J = np.stack([np.ones_like(z0), P0, P1, -q[:, 1:2] * f0 / sgm, -q[:, 2:3] * f1 / sgm,
                      -(q[:, 1:2] * f0 * z0 + q[:, 2:3] * f1 * z1) / sgm], axis=2)
        return J * w[:, :, None]

    r, z0, z1, P0, P1 = resid(p)
    cost = (r * r).sum(axis=1)
    lam = np.full(n, 1e-3)
    eye = np.eye(6)[None]
    for _ in range(max_iter):
        J = jac(p, z0, z1, P0, P1)
        Jt = J.transpose(0, 2, 1)
        g = (Jt @ r[:, :, None])[:, :, 0]
        H = Jt @ J
        D = np.einsum("nkk->nk", H)[:, :, None] * eye
        A = H + lam[:, None, None] * (D + 1e-9 * eye)
        A[~ok0] = eye[0]
        try:
            step = np.linalg.solve(A, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        q = p + step
        q[:, 5] = np.clip(q[:, 5], 0.2, span)
        # komşu kenar ana kenarın başlangıçtaki tarafında ve pencere içinde kalır (yer değiştirme/kaçma olmaz)
        q[:, 4] = np.where(inner, np.clip(q[:, 4], smin, q[:, 3] - 0.5), np.clip(q[:, 4], q[:, 3] + 0.5, smax))
        rq, a0, a1, b0, b1 = resid(q)
        cq = (rq * rq).sum(axis=1)
        acc = ok0 & np.isfinite(cq) & (cq <= cost)
        p = np.where(acc[:, None], q, p)
        r = np.where(acc[:, None], rq, r)
        z0, z1 = np.where(acc[:, None], a0, z0), np.where(acc[:, None], a1, z1)
        P0, P1 = np.where(acc[:, None], b0, P0), np.where(acc[:, None], b1, P1)
        cost = np.where(acc, cq, cost)
        lam = np.where(acc, np.maximum(lam / 10.0, 1e-12), np.minimum(lam * 10.0, 1e12))
        if np.all(~ok0 | ((np.abs(step[:, 3]) < 1e-6) & (np.abs(step[:, 4]) < 1e-6)) | (lam >= 1e12)):
            break
    J = jac(p, z0, z1, P0, P1)
    H = J.transpose(0, 2, 1) @ J
    u = np.full(n, np.nan)
    dof = cnt - 6
    good = ok0 & (dof > 0)
    if good.any():
        Hg = H[good]
        inv = np.full_like(Hg, np.nan)
        det_ok = np.abs(np.linalg.det(Hg)) > 1e-300
        if det_ok.any():
            inv[det_ok] = np.linalg.inv(Hg[det_ok])
        u[good] = np.sqrt(np.clip((cost[good] / dof[good]) * inv[:, 3, 3], 0.0, None))
    rms = np.sqrt(cost / np.maximum(cnt, 1))
    sep = np.abs(p[:, 3] - p[:, 4])
    ok = (ok0 & np.all(np.isfinite(p), axis=1) & (p[:, 3] >= smin) & (p[:, 3] <= smax)
          & (np.abs(p[:, 1]) >= min_contrast) & (sep >= 0.5) & (np.abs(p[:, 1]) >= np.abs(p[:, 2])))
    return {"s0": p[:, 3], "s1": p[:, 4], "sigma": np.abs(p[:, 5]), "b": p[:, 1], "c": p[:, 2], "rms": rms,
            "u_s0": u, "ok": ok}

def refine_radial_edges(gray_f: np.ndarray, cx: float, cy: float, radii_guess: np.ndarray, angles: np.ndarray,
                        half_window: float = 6.0, step: float = 0.25, sigma_guess: float = 1.5,
                        min_contrast: float = 5.0, isolate: bool = True, max_rms: float | None = None,
                        neighbour_side: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Her ışında kaba kenar yarıçapı çevresinde ESF uydurur (tüm ışınlar tek seferde, vektörel).

    Dönüş: (yarıçap, sigma, u_yarıçap, ok maskesi) — başarısız ışınlarda NaN.
    ``gray_f``: float32 gri görüntü. Örnekleme çift doğrusal ara değerlemedir.
    ``isolate``: pencere komşu bir kenara (ör. ince kılıfın iç kenarı) uzanıyorsa, iki kenar arasındaki
    gradyan vadisinde kesilir; kesilen pencerede kenarın bir yanında 2σ'dan az yer kalırsa ışın atılır.
    ``max_rms``: verilirse, artığı bundan büyük olan (tek basamak modeline uymayan) ışınlar atılır.
    ``neighbour_side``: −1 (içeride) / +1 (dışarıda) bilinen bir komşu kenar varsa (ince katman), o ışınlarda
    iki basamaklı model (:func:`fit_esf2_batch`) de denenir; artığı belirgin biçimde küçükse o kullanılır.
    """
    import cv2

    r0 = np.asarray(radii_guess, dtype=np.float64)
    ang = np.asarray(angles, dtype=np.float64)
    n = len(ang)
    out_r = np.full(n, np.nan)
    out_s = np.full(n, np.nan)
    out_u = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return out_r, out_s, out_u, ok
    offs = np.arange(-half_window, half_window + step / 2, step)
    R = np.where(np.isfinite(r0), r0, 0.0)[:, None] + offs[None, :]
    mx = (cx + R * np.cos(ang)[:, None]).astype(np.float32)
    my = (cy + R * np.sin(ang)[:, None]).astype(np.float32)
    prof = cv2.remap(np.asarray(gray_f, dtype=np.float32), mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).astype(np.float64)
    m = len(offs)
    W_all = (R > 0) & np.isfinite(r0)[:, None] & np.isfinite(prof)
    W = W_all.copy()
    lo = np.zeros(n, dtype=np.int64)
    hi = np.full(n, m, dtype=np.int64)
    idx = np.arange(m)[None, :]
    if isolate:
        lo, hi = isolate_edge_windows(np.where(W, prof, np.nan), np.full(n, int(np.argmin(np.abs(offs)))),
                                      smooth=int(round(max(sigma_guess, 1.0) / step)))
        W &= (idx >= lo[:, None]) & (idx < hi[:, None])
    s0g = np.where(np.isfinite(r0), r0, 0.0)
    fit = fit_esf_batch(R, prof, W, s0g, sigma_guess, min_contrast=min_contrast)
    good = fit["ok"].copy()
    truncated = (lo > 0) | (hi < m)
    room = np.minimum(fit["s0"] - fit["lo_s"], fit["hi_s"] - fit["s0"])
    # Komşu kenar bu kenara 2σ'dan yakın: ESF platosu görülemez, sonuç kayar → ışın kullanılmaz.
    good &= ~(truncated & (room < CROWDED_ROOM_SIGMA * fit["sigma"]))
    if max_rms is not None:
        good &= fit["rms"] <= max_rms      # profil tek kenar değil (iç içe iki basamak, yansıma, leke)
    r_s0, r_sig, r_u = fit["s0"].copy(), fit["sigma"].copy(), fit["u_s0"].copy()
    if neighbour_side in (-1, 1):
        # Komşu kenarın ilk tahmini: kesilen tarafta en güçlü gradyan; kesilmediyse 2σ ötesi
        side_cut = lo > 0 if neighbour_side < 0 else hi < m
        G = np.abs(np.gradient(np.where(W_all, prof, 0.0), axis=1))
        beyond = (idx < lo[:, None]) if neighbour_side < 0 else (idx >= hi[:, None])
        k_peak = np.argmax(np.where(beyond, G, -np.inf), axis=1)
        s1g = np.where(side_cut, R[np.arange(n), k_peak], s0g + neighbour_side * 2.5 * max(sigma_guess, 1.0))
        f2 = fit_esf2_batch(R, prof, W_all, s0g, s1g, sigma_guess, min_contrast=min_contrast)
        sep_ok = np.abs(f2["s0"] - f2["s1"]) >= np.maximum(1.0, 0.5 * f2["sigma"])
        use2 = f2["ok"] & sep_ok & (~good | (f2["rms"] < 0.8 * fit["rms"]))
        if max_rms is not None:
            use2 &= f2["rms"] <= max_rms
        r_s0 = np.where(use2, f2["s0"], r_s0)
        r_sig = np.where(use2, f2["sigma"], r_sig)
        r_u = np.where(use2, f2["u_s0"], r_u)
        good |= use2
    out_r[good] = r_s0[good]
    out_s[good] = r_sig[good]
    out_u[good] = r_u[good]
    return out_r, out_s, out_u, good


@dataclass(frozen=True)
class RefinedCircle:
    cx: float
    cy: float
    r: float                 # eğrilik düzeltmeli yarıçap (px)
    r50: float               # ESF (%50) kenarlarına uydurulan çemberin yarıçapı
    sigma: float             # kenar bulanıklığının medyanı (px)
    u_r: float | None        # uydurma belirsizliği (k=1, px)
    n_ok: int                # ESF uydurması başarılı ışın sayısı
    n_rays: int
    fit_method: str
    curvature_applied: bool
    # ESF kenar noktaları (x, y), eğrilik düzeltmesi radyal olarak uygulanmış; biçim/dairesellik için
    edge_points: tuple[tuple[float, float], ...] = ()
    edge_model: str = "esf"          # esf | esf+komsu (iki basamaklı model kullanılan ışın varsa)
    u_edge_px: float | None = None   # tek kenar noktasının ESF konum belirsizliği (medyan, k=1)

    @property
    def diameter(self) -> float:
        return 2.0 * self.r

    @property
    def u_diameter(self) -> float | None:
        return None if self.u_r is None else 2.0 * self.u_r

    def as_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "r": self.r, "r50": self.r50, "sigma_px": self.sigma,
                "u_r": self.u_r, "n_ok": self.n_ok, "n_rays": self.n_rays, "fit_method": self.fit_method,
                "curvature_applied": self.curvature_applied, "n_edge_points": len(self.edge_points),
                "edge_model": self.edge_model, "u_edge_px": self.u_edge_px}


def refine_circle(gray_f: np.ndarray, cx: float, cy: float, r: float, n_rays: int = 90,
                  half_window: float | None = None, min_ok_fraction: float = 0.4, passes: int = 2,
                  min_contrast: float = 5.0, neighbour_side: int = 0) -> RefinedCircle | None:
    """Kaba çemberi (cx, cy, r) ESF kenarları + geometrik çember uydurma + eğrilik düzeltmesiyle iyileştirir.

    Başarısızsa (yeterli ışında kenar yoksa, uydurma yakınsamazsa) ``None`` döner; çağıran eski sonucu korur.
    ``half_window``: ışın boyunca arama yarı genişliği (px). Verilmezse min(6, 0.35·r); ikinci geçişte 4σ ile sınırlıdır.
    ``neighbour_side``: kenarın hemen içinde (−1) / dışında (+1) ince bir katmanın ikinci kenarı varsa
    (ör. kesitte dış kılıf halkası) iki basamaklı ESF de denenir (:func:`refine_radial_edges`).
    """
    from measurement.circle_fit import CircleFitError, fit_circle

    if r <= 2.0 or gray_f.ndim != 2:
        return None
    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    win = float(half_window) if half_window is not None else min(6.0, 0.35 * r)
    fit = None
    sig = None
    n_ok = 0
    h, w = gray_f.shape
    m = int(r * 1.3) + 8
    crop = gray_f[max(0, int(cy) - m):min(h, int(cy) + m), max(0, int(cx) - m):min(w, int(cx) + m)]
    max_rms = max(RMS_NOISE_FACTOR * estimate_noise_sigma(crop), RMS_FLOOR)
    for _ in range(max(1, passes)):
        rr, sg, uu, ok = refine_radial_edges(gray_f, cx, cy, np.full(n_rays, r), angles, half_window=win,
                                              sigma_guess=sig or 1.5, min_contrast=min_contrast,
                                              max_rms=max_rms, neighbour_side=neighbour_side)
        n_ok = int(ok.sum())
        if n_ok < max(8, int(min_ok_fraction * n_rays)):
            return None
        pts = np.column_stack([cx + rr[ok] * np.cos(angles[ok]), cy + rr[ok] * np.sin(angles[ok])])
        try:
            fit = fit_circle(pts)
        except CircleFitError:
            return None
        sig = float(np.median(sg[ok]))
        cx, cy, r = fit.cx, fit.cy, fit.r
        win = min(max(4.0 * sig, 3.0), 0.35 * r) if half_window is None else win
    assert fit is not None and sig is not None
    rc = curvature_corrected_radius(fit.r, sig)
    # son geçişin kenar noktaları, uydurulan merkezden radyal yönde eğrilik düzeltmesi kadar kaydırılır
    d = pts - np.array([fit.cx, fit.cy])
    dn = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    shifted = pts + dn * (rc - fit.r)
    pts_out = tuple((float(x), float(y)) for x, y in shifted)
    u_ok = uu[ok]
    u_edge = float(np.median(u_ok[np.isfinite(u_ok)])) if np.isfinite(u_ok).any() else None
    return RefinedCircle(fit.cx, fit.cy, rc, fit.r, sig, fit.u_r, n_ok, n_rays, fit.method, rc != fit.r,
                         pts_out, "esf+komsu" if neighbour_side else "esf", u_edge)
