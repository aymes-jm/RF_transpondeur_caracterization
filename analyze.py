#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze.py
==========

Caractérisation des porteuses isolées après canalisation.

À partir de ``carriers.json`` (produit par ``detect.py`` puis enrichi par
``channelize.py``), le script analyse chaque fichier IQ de porteuse et
mesure :

  * le **rythme symbole** ``Rs`` ;
  * le **rolloff** ``alpha`` de la mise en forme SRRC ;
  * la **modulation** parmi QPSK, OQPSK, 8PSK, 16QAM, 16APSK et 32APSK.

Principe
--------
1. La densité spectrale de puissance (PSD) du canal est estimée par Welch.
2. Le rythme symbole est déduit de la largeur à **-3 dB** de la PSD : pour
   une porteuse SRRC, la PSD vaut la moitié de son niveau plat à
   ``f = ±Rs/2``, donc la largeur à mi-puissance vaut exactement ``Rs``,
   quel que soit le rolloff.  Les ondulations du plancher de bruit sont
   préalablement lissées et le plancher est retiré.
3. Le rolloff est estimé en ajustant la forme théorique de la PSD SRRC
   (cosinus surélevé) au spectre mesuré, pour ``Rs`` fixé.  Une recherche
   fine donne une valeur continue, qui est ensuite arrondie au jeu de
   valeurs du simulateur (0,05 à 0,25 par pas de 0,05).
4. La modulation est classée à partir de la forme d'onde à 8
   échantillons/symbole :
   - la puissance normalisée du terme ``y^4`` (raie à ``4 f``) sépare
     QPSK/OQPSK/16QAM des modulations à phase plus fine ;
   - le moment d'ordre 4 corrigé du bruit sépare 8PSK, 16APSK, 16QAM et
     32APSK, dont les enveloppes et le nombre d'anneaux diffèrent ;
   - QPSK et OQPSK sont départagés en priorité par la comparaison des
     cyclospectres de ``|y|^2``, ``Re(y)^2`` et ``Im(y)^2`` : pour OQPSK,
     les raies à ``Rs`` des voies I et Q sont en opposition de phase dans
     l'enveloppe et s'annulent, alors que celles des voies restent fortes.
     La raie d'ordre 8 et le rapport d'énergie I/Q à un demi-symbole
     servent de critères secondaires.

Le rythme symbole est affiné par le cyclospectre des trois statistiques
ci-dessus.  Pour OQPSK, la raie I²/Q² peut être dédoublée par un résidu
de porteuse ; on prend alors le **milieu des deux pics**, ce qui élimine
le biais.  Cette estimation suppose que les statistiques réelles I²/Q² ne
sont pas repliées : ``channelize.py`` échantillonne donc le canal à 2,5
fois la bande occupée (au lieu de 1,2).

Les résultats mesurés sont ajoutés à chaque porteuse de
``carriers.json``, ainsi qu'un bloc ``analysis`` contenant les
indicateurs de qualité (marges, résidus, confiance).

Exemple
-------
    python3 analyze.py
    python3 analyze.py --carriers carriers.json
    python3 analyze.py --no-plot

Le module peut aussi être importé :

    from analyze import analyze_carriers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import resample, welch
from scipy.signal.windows import hann

try:  # scipy >= 1.4
    from scipy.fft import next_fast_len
except Exception:  # pragma: no cover
    next_fast_len = None  # type: ignore

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_PLOT = "analysis.png"
DEFAULT_CYCLO_PLOT = "cyclospectrum.png"

# Jeu de rolloffs du simulateur.
ROLLOFFS = (0.05, 0.10, 0.15, 0.20, 0.25)
ROLLOFF_MIN = 0.03
ROLLOFF_MAX = 0.32
ROLLOFF_STEP = 0.002

# Seuils de classification, calibrés sur des simulations bruitées à
# 8 échantillons/symbole (SNR 2 à 15 dB, rolloffs 0,05 à 0,25).
MODULATIONS = ("QPSK", "OQPSK", "8PSK", "16QAM", "16APSK", "32APSK")
P4_LIKE_THRESHOLD = 0.30      # QPSK/OQPSK/16QAM ont une raie 4f notable
M4_16QAM_THRESHOLD = 1.38     # sépare PSK (≈1,26) de 16QAM (≈1,50)
M4_8PSK_MAX = 1.36            # PSK bas, 8PSK
M4_16APSK_MAX = 1.51          # 16APSK ≈1,43, 32APSK ≈1,57
P8_QPSK_THRESHOLD = 0.95      # p8c à SNR ≥ 6-8 dB : QPSK ≈1,25, OQPSK ≈0,6
ANALYSIS_SPS = 8.0

# Cyclospectre : recherche autour du Rs grossier de la PSD et seuil de
# confiance sur la proéminence du pic.
DEFAULT_CYCLO_SEARCH_FRACTION = 0.03
DEFAULT_CYCLO_MIN_PROMINENCE_DB = 13.0

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture de carriers.json et des canaux
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge le fichier ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier de détection introuvable : {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data.get("carriers"), list):
        raise ValueError("Le fichier carriers.json ne contient pas de liste 'carriers'.")
    return data


def _resolve_path(base_dir: str, path: Optional[str]) -> Optional[str]:
    """Résout un chemin relatif par rapport au répertoire de carriers.json."""
    if not path:
        return None
    if os.path.isabs(path):
        return path
    candidate = os.path.join(base_dir, path)
    if os.path.exists(candidate):
        return candidate
    if os.path.exists(path):
        return os.path.abspath(path)
    return candidate


def read_channel(
    carrier: Dict[str, Any],
    base_dir: str,
) -> Tuple[np.ndarray, float, float, Optional[float], Optional[float]]:
    """Lit le fichier IQ d'une porteuse.

    Retourne ``(y, fs, bandwidth, noise_psd_lin, snr_db)`` avec ``y`` en
    unités flottantes (division par ``iq_scale``).  ``noise_psd_lin`` et
    ``snr_db`` sont extraits de ``carriers.json`` lorsqu'ils existent.
    """
    iq_path = _resolve_path(base_dir, carrier.get("iq_file"))
    if iq_path is None or not os.path.isfile(iq_path):
        raise FileNotFoundError(f"Fichier IQ introuvable : {iq_path}")

    iq = np.fromfile(iq_path, dtype="<i2")
    if iq.size == 0:
        raise ValueError(f"Fichier IQ vide : {iq_path}")
    if iq.size % 2 != 0:
        raise ValueError(f"Nombre impair de valeurs int16 dans {iq_path}.")

    scale = float(carrier.get("iq_scale", 32767.0))
    if scale <= 0.0:
        raise ValueError(f"iq_scale invalide pour la porteuse {carrier.get('id')}.")

    y = (iq[0::2].astype(np.float64)
         + 1j * iq[1::2].astype(np.float64)) / scale

    fs = float(carrier["iq_sample_rate_hz"])
    if fs <= 0.0:
        raise ValueError(f"iq_sample_rate_hz invalide pour la porteuse {carrier.get('id')}.")

    bandwidth = carrier.get("bandwidth_hz")
    if bandwidth is None:
        bandwidth = carrier.get("channel_filter_bandwidth_hz")
    if bandwidth is None:
        raise ValueError(
            f"Bande passante absente pour la porteuse {carrier.get('id')}."
        )
    bandwidth = float(bandwidth)
    if bandwidth <= 0.0 or bandwidth > fs:
        raise ValueError(
            f"Bande passante invalide ({bandwidth}) pour la porteuse "
            f"{carrier.get('id')} (Fs = {fs})."
        )

    noise_psd_db = carrier.get("noise_psd_db")
    noise_psd_lin = 10.0 ** (float(noise_psd_db) / 10.0) if noise_psd_db is not None else None

    snr_db = carrier.get("snr_db")
    snr_db = float(snr_db) if snr_db is not None else None

    return y, fs, bandwidth, noise_psd_lin, snr_db


def compute_psd(
    y: np.ndarray,
    fs: float,
    nperseg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Calcule la PSD de Welch du canal, triée par fréquence croissante.

    Par défaut, ``nperseg`` vaut environ ``N/32`` (au plus 4096) afin
    d'obtenir un bon compromis entre résolution fréquentielle et réduction
    de la variance du spectre.
    """
    n = int(y.size)
    if n < 64:
        raise ValueError("Canal trop court pour estimer une PSD.")

    if nperseg is None:
        nperseg = min(4096, max(256, n // 32))
    nperseg = int(nperseg)
    nperseg = min(nperseg, n)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(64, nperseg)
    noverlap = nperseg // 2

    f, psd = welch(
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    f = f[order]
    psd = np.maximum(psd[order], EPS)
    return f, psd, nperseg


# ---------------------------------------------------------------------------
# Modèle SRRC et estimation du rythme symbole
# ---------------------------------------------------------------------------

def raised_cosine_psd(
    f_rel: np.ndarray,
    symbol_rate_hz: float,
    rolloff: float,
) -> np.ndarray:
    """Forme théorique de la PSD d'une porteuse SRRC.

    ``f_rel`` est la fréquence relative au centre de la porteuse.  La PSD
    vaut 1 dans la partie plate, décroît en cosinus surélevé dans la
    transition et s'annule au-delà de ``Rs(1+alpha)/2``.
    """
    x = np.abs(f_rel)
    out = np.zeros_like(x, dtype=np.float64)
    if symbol_rate_hz <= 0.0:
        return out
    if rolloff <= 0.0:
        out[x <= symbol_rate_hz / 2.0] = 1.0
        return out

    flat = (1.0 - rolloff) * symbol_rate_hz / 2.0
    edge = (1.0 + rolloff) * symbol_rate_hz / 2.0
    out[x <= flat] = 1.0
    trans = (x > flat) & (x < edge)
    if np.any(trans):
        out[trans] = 0.5 * (
            1.0 + np.cos(
                np.pi / (rolloff * symbol_rate_hz) * (x[trans] - flat)
            )
        )
    return out


def _smooth_psd(
    psd: np.ndarray,
    df: float,
    bandwidth_hz: float,
    fraction: float,
) -> np.ndarray:
    """Lisse la PSD avec une gaussienne de largeur ``fraction * B``."""
    sigma = max(1, int(round(fraction * bandwidth_hz / df)))
    return gaussian_filter1d(psd, sigma=sigma, mode="nearest")


def _find_half_power_crossings(
    fg: np.ndarray,
    pg: np.ndarray,
    noise_psd: float,
    relative_level: float,
) -> Tuple[Optional[float], Optional[float], float]:
    """Cherche les deux points où la PSD coupée atteint un niveau donné."""
    p_carrier = np.maximum(pg - noise_psd, 0.0)
    flat_mask = np.abs(fg) <= 0.15 * (fg[-1] - fg[0])
    flat_level = float(np.median(pg[flat_mask])) if np.any(flat_mask) else float(np.max(pg))
    half = relative_level * max(flat_level - noise_psd, EPS)

    mid = fg.size // 2
    left: Optional[float] = None
    right: Optional[float] = None

    for i in range(mid, 0, -1):
        if p_carrier[i] <= half:
            denom = p_carrier[i + 1] - p_carrier[i]
            frac = (half - p_carrier[i]) / denom if abs(denom) > EPS else 0.0
            left = float(fg[i] + frac * (fg[i + 1] - fg[i]))
            break
    for i in range(mid, fg.size - 1):
        if p_carrier[i] <= half:
            denom = p_carrier[i - 1] - p_carrier[i]
            frac = (p_carrier[i - 1] - half) / denom if abs(denom) > EPS else 0.0
            right = float(fg[i] - frac * (fg[i] - fg[i - 1]))
            break

    return left, right, flat_level


def estimate_symbol_rate(
    f: np.ndarray,
    psd: np.ndarray,
    bandwidth_hz: float,
    noise_psd: float,
) -> Dict[str, Any]:
    """Estime le rythme symbole par la largeur à mi-puissance de la PSD.

    Pour une porteuse SRRC, la PSD vaut la moitié de son niveau plat à
    ``±Rs/2``.  La largeur entre les deux points à -3 dB vaut donc ``Rs``.
    """
    df = float(f[1] - f[0])
    psd_smooth = _smooth_psd(psd, df, bandwidth_hz, fraction=0.02)

    n_grid = 1024
    fg = np.linspace(-bandwidth_hz / 2.0, bandwidth_hz / 2.0, n_grid)
    pg = np.interp(fg, f, psd_smooth)

    # Plusieurs niveaux de repli si le point à -3 dB est noyé dans le bruit.
    for level in (0.5, 0.6, 0.4, 0.7, 0.3):
        left, right, flat_level = _find_half_power_crossings(
            fg, pg, noise_psd, level
        )
        if left is not None and right is not None and right > left:
            rs = float(right - left)
            center = float(0.5 * (left + right))
            if rs > 0.0:
                return {
                    "symbol_rate_hz": rs,
                    "center_offset_hz": center,
                    "flat_psd": flat_level,
                    "relative_level": level,
                    "success": True,
                }

    # Repli : hypothèse d'un rolloff médian.
    return {
        "symbol_rate_hz": float(bandwidth_hz / 1.15),
        "center_offset_hz": 0.0,
        "flat_psd": float(np.max(pg)),
        "relative_level": None,
        "success": False,
    }


# ---------------------------------------------------------------------------
# Estimation du rythme par cyclospectre
# ---------------------------------------------------------------------------

def _cyclo_peak_from_signal(
    u: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
    search_fraction: float,
    allow_doublet: bool = False,
) -> Dict[str, Any]:
    """Pic du cyclospectre d'un signal réel ``u``.

    ``u`` peut être ``|y|^2`` (enveloppe), ``Re(y)^2`` ou ``Im(y)^2``.
    Pour OQPSK, les raies à ``Rs`` des deux voies I et Q sont en opposition
    de phase dans ``|y|^2`` et s'annulent ; il faut donc les traiter
    séparément.  La fonction retourne la fréquence interpolée, la phase du
    pic et le calage temporel associé.

    Si ``allow_doublet`` est vrai et que la raie est dédoublée (cas OQPSK
    avec un résidu de porteuse), le milieu des deux pics est renvoyé comme
    fréquence, tandis que la phase reste évaluée sur le pic le plus fort.
    """
    n = int(u.size)
    if n < 64:
        return {"success": False, "reason": "canal trop court"}

    u = u - np.mean(u)

    # Soustraction d'une moyenne glissante d'un symbole : atténue les
    # composantes basses fréquences sans annuler la raie à Rs.
    ma_len = int(round(fs / max(coarse_symbol_rate_hz, EPS)))
    ma_len = max(3, ma_len)
    if ma_len % 2 == 0:
        ma_len += 1
    ma_len = min(ma_len, n - 1 if n % 2 == 0 else n)
    if ma_len >= 3:
        u = u - uniform_filter1d(u, size=ma_len, mode="nearest")

    window = hann(n, sym=True)
    spectrum = np.fft.fft(u * window)
    df = fs / n
    freqs_pos = np.arange(n, dtype=np.float64) * df

    lo = max(0.0, (1.0 - search_fraction) * coarse_symbol_rate_hz)
    hi = min(fs, (1.0 + search_fraction) * coarse_symbol_rate_hz)
    idx = np.where((freqs_pos >= lo) & (freqs_pos <= hi))[0]
    idx = idx[(idx >= 1) & (idx <= n - 2)]
    if idx.size < 3:
        return {"success": False, "reason": "bande de recherche vide"}

    mags = np.abs(spectrum[idx])
    peak_pos = int(np.argmax(mags))
    j = int(idx[peak_pos])

    a = float(np.abs(spectrum[j - 1]))
    b = float(np.abs(spectrum[j]))
    c = float(np.abs(spectrum[j + 1]))
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if abs(denom) > EPS else 0.0
    peak_freq = float((j + delta) * df)

    # Dédoublement de la raie (OQPSK avec résidu de porteuse).  Les deux
    # composantes sont symétriques autour de Rs : leur milieu est un
    # estimateur non biaisé, même si l'une des deux est plus forte.
    doublet = False
    second_freq = float("nan")
    if allow_doublet:
        loc = np.where(
            (mags[1:-1] > mags[:-2]) & (mags[1:-1] > mags[2:])
        )[0] + 1

        def _interp_freq(k_loc: int) -> float:
            jj = int(idx[k_loc])
            aa = float(np.abs(spectrum[jj - 1]))
            bb = float(np.abs(spectrum[jj]))
            cc = float(np.abs(spectrum[jj + 1]))
            dd = aa - 2.0 * bb + cc
            ee = 0.5 * (aa - cc) / dd if abs(dd) > EPS else 0.0
            return float((jj + ee) * df)

        sep_max = max(int(round(0.10 * coarse_symbol_rate_hz / df)), 3)
        others = loc[(np.abs(idx[loc] - j) >= 2) &
                     (np.abs(idx[loc] - j) <= sep_max)]
        # Parmi les autres maxima, choisir celui dont le milieu avec le pic
        # principal est le plus proche du Rs grossier de la PSD.  Cela
        # identifie la composante symétrique du doublet même lorsqu'elle
        # n'est pas la deuxième plus forte.
        best_mid = None
        best_dist = np.inf
        for k2 in others:
            if mags[k2] < 0.20 * mags[peak_pos]:
                continue
            f2 = _interp_freq(int(k2))
            if f2 <= 0.0:
                continue
            mid = 0.5 * (peak_freq + f2)
            dist = abs(mid - coarse_symbol_rate_hz)
            if dist < best_dist:
                best_dist = dist
                best_mid = (f2, mid)
        if best_mid is not None and best_dist <= 0.02 * coarse_symbol_rate_hz:
            second_freq, mid_freq = best_mid
            if second_freq > 0.0 and peak_freq > 0.0:
                doublet = True
                # Le milieu est mémorisé via second_freq et peak_freq.

    # Phase à la fréquence interpolée, avec origine temporelle centrée.
    centered_index = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    peak_complex = np.sum(
        u * window * np.exp(-1j * 2.0 * np.pi * peak_freq * centered_index / fs)
    )
    peak_phase = float(np.angle(peak_complex))
    peak_magnitude = float(np.abs(peak_complex))

    # Fond local : médiane du module dans la bande, loin du pic.
    keep = idx[(idx < j - 4) | (idx > j + 4)]
    if keep.size > 10:
        background = float(np.median(np.abs(spectrum[keep])))
    else:
        background = float(np.median(mags))
    prominence_db = float(
        20.0 * np.log10((b + EPS) / (background + EPS))
    )

    # Calage temporel des instants symboles (phase du pic le plus fort).
    tau_s = (
        np.pi * peak_freq * (n - 1) / fs - peak_phase
    ) / (2.0 * np.pi * peak_freq)
    tau_s = float(tau_s % (1.0 / peak_freq))
    tau_samples = float((tau_s * fs) % (fs / peak_freq))

    # Fréquence publiée : milieu du doublet s'il existe.
    rate_hz = (
        0.5 * (peak_freq + second_freq) if doublet else peak_freq
    )

    # Séries réduites à la bande de recherche, pour la figure.
    band_db = 20.0 * np.log10(np.maximum(np.abs(spectrum[idx]), EPS))
    band_db -= float(np.median(band_db))

    return {
        "success": True,
        "symbol_rate_hz": float(rate_hz),
        "peak_phase_rad": peak_phase,
        "peak_magnitude": peak_magnitude,
        "prominence_db": prominence_db,
        "peak_bin": j,
        "bin_delta": float(delta),
        "doublet": bool(doublet),
        "peak_freq_hz": float(peak_freq),
        "second_peak_hz": float(second_freq),
        "search_low_hz": float(lo),
        "search_high_hz": float(hi),
        "background_magnitude": background,
        "timing_offset_s": tau_s,
        "timing_offset_samples": tau_samples,
        "band_freqs_hz": freqs_pos[idx],
        "band_magnitude_db": band_db,
        "coarse_symbol_rate_hz": float(coarse_symbol_rate_hz),
    }


def _estimate_cyclo_cfo(
    y: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
) -> Tuple[float, float]:
    """Estime le CFO résiduel par la raie de puissance M-ième.

    La raie d'ordre 4 est utilisée en priorité (QPSK, OQPSK, QAM, APSK) ;
    l'ordre 8 n'est essayé que si elle est faible (8PSK).  La recherche est
    limitée à ±2 % de ``Rs`` pour éviter les raies propres à la modulation.
    Retourne ``(cfo_hz, prominence_db)``.
    """
    n = int(y.size)
    if n < 64:
        return 0.0, -np.inf
    window = hann(n, sym=True)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    df = fs / n
    best_cfo = 0.0
    best_prom = -np.inf
    for order in (4, 8):
        u = y ** order
        spectrum = np.fft.fftshift(np.fft.fft(u * window))
        limit = float(order) * 0.02 * coarse_symbol_rate_hz
        idx = np.where(np.abs(freqs) <= limit)[0]
        idx = idx[(idx >= 1) & (idx <= n - 2)]
        if idx.size < 3:
            continue
        j = int(idx[np.argmax(np.abs(spectrum[idx]))])
        a = float(np.abs(spectrum[j - 1]))
        b = float(np.abs(spectrum[j]))
        c = float(np.abs(spectrum[j + 1]))
        den = a - 2.0 * b + c
        delta = 0.5 * (a - c) / den if abs(den) > EPS else 0.0
        peak_freq = float(freqs[j] + delta * df)
        background = float(np.median(np.abs(spectrum[idx])) + EPS)
        prom = float(20.0 * np.log10((b + EPS) / background))
        if prom > best_prom:
            best_prom = prom
            best_cfo = peak_freq / float(order)
        if order == 4 and prom >= 10.0:
            break
    return float(best_cfo), float(best_prom)


def estimate_cyclospectrum(
    y: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
    search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    allow_rail_doublet: bool = True,
) -> Dict[str, Any]:
    """Estime ``Rs`` par le cyclospectre, robuste à OQPSK.

    Trois statistiques sont évaluées :
      * ``|y|^2`` (enveloppe), adaptée à QPSK/8PSK/APSK ;
      * ``Re(y)^2`` et ``Im(y)^2``, qui conservent la raie à ``Rs`` de
        chaque voie et restent valides pour OQPSK (les deux raies s'y
        annulent dans ``|y|^2`` à cause du décalage d'un demi-symbole)
        ainsi que pour les modulations QAM.

    La statistique la plus proéminente est retenue pour ``Rs``.  Les
    calages temporels des voies I et Q sont conservés séparément afin que
    la démodulation OQPSK puisse prélever I et Q au bon instant.

    La phase du pic est évaluée à la fréquence interpolée par une DTFT
    centrée sur l'enregistrement, ce qui donne le calage temporel :

        tau = (pi * Rs * (N-1) / Fs - phase) / (2*pi*Rs)   [mod 1/Rs]

    ``tau`` est exprimé par rapport au début du canal IQ.
    """
    n = int(y.size)
    if n < 64:
        return {"success": False, "reason": "canal trop court"}

    candidates = {
        "envelope": np.abs(y) ** 2,
        "i_rail": np.real(y) ** 2,
        "q_rail": np.imag(y) ** 2,
    }
    results: Dict[str, Dict[str, Any]] = {}
    for key, u in candidates.items():
        try:
            results[key] = _cyclo_peak_from_signal(
                u, fs, coarse_symbol_rate_hz, search_fraction,
                allow_doublet=(
                    allow_rail_doublet and key in ("i_rail", "q_rail")
                ),
            )
        except Exception as exc:  # pragma: no cover - garde-fou
            results[key] = {"success": False, "reason": str(exc)}

    valid = {k: v for k, v in results.items() if v.get("success")}
    if not valid:
        return {"success": False, "reason": "aucune statistique exploitable"}

    # Pour OQPSK, les voies I et Q donnent deux raies fortes et cohérentes,
    # tandis que l'enveloppe est presque annulée.  On privilégie donc les
    # voies lorsque leur proéminence dépasse nettement celle de l'enveloppe
    # et que leurs deux estimations de Rs concordent.
    best_key = max(valid, key=lambda k: valid[k]["prominence_db"])
    env = results.get("envelope", {})
    i_rail = results.get("i_rail", {})
    q_rail = results.get("q_rail", {})
    if (
        i_rail.get("success") and q_rail.get("success")
        and env.get("success")
        and min(i_rail["prominence_db"], q_rail["prominence_db"])
            >= env["prominence_db"] + 3.0
        and abs(i_rail["symbol_rate_hz"] - q_rail["symbol_rate_hz"])
            <= 0.005 * max(i_rail["symbol_rate_hz"], EPS)
    ):
        best_key = "i_rail"
    best = valid[best_key]

    def _candidate_summary(key: str) -> Dict[str, Any]:
        v = results.get(key, {})
        if not v.get("success"):
            return {"success": False, "reason": v.get("reason", "échec")}
        return {
            "success": True,
            "symbol_rate_hz": float(v["symbol_rate_hz"]),
            "prominence_db": float(v["prominence_db"]),
            "timing_offset_s": float(v["timing_offset_s"]),
            "peak_phase_rad": float(v["peak_phase_rad"]),
        }

    return {
        "success": True,
        "symbol_rate_hz": float(best["symbol_rate_hz"]),
        "peak_phase_rad": float(best["peak_phase_rad"]),
        "peak_magnitude": float(best["peak_magnitude"]),
        "prominence_db": float(best["prominence_db"]),
        "peak_bin": int(best["peak_bin"]),
        "bin_delta": float(best["bin_delta"]),
        "search_low_hz": float(best["search_low_hz"]),
        "search_high_hz": float(best["search_high_hz"]),
        "background_magnitude": float(best["background_magnitude"]),
        "timing_offset_s": float(best["timing_offset_s"]),
        "timing_offset_samples": float(best["timing_offset_samples"]),
        "band_freqs_hz": best["band_freqs_hz"],
        "band_magnitude_db": best["band_magnitude_db"],
        "coarse_symbol_rate_hz": float(coarse_symbol_rate_hz),
        "statistic": best_key,
        "timing_offset_i_s": (
            float(results["i_rail"]["timing_offset_s"])
            if results["i_rail"].get("success") else float("nan")
        ),
        "timing_offset_q_s": (
            float(results["q_rail"]["timing_offset_s"])
            if results["q_rail"].get("success") else float("nan")
        ),
        "candidates": {
            "envelope": _candidate_summary("envelope"),
            "i_rail": _candidate_summary("i_rail"),
            "q_rail": _candidate_summary("q_rail"),
        },
    }


# ---------------------------------------------------------------------------
# Estimation du rolloff
# ---------------------------------------------------------------------------

def estimate_rolloff(
    f: np.ndarray,
    psd: np.ndarray,
    bandwidth_hz: float,
    symbol_rate_hz: float,
    center_offset_hz: float,
) -> Dict[str, Any]:
    """Ajuste la forme SRRC au spectre pour estimer le rolloff.

    Une recherche fine donne ``rolloff_raw``.  La valeur publiée
    ``rolloff`` est arrondie au jeu du simulateur.  Le résidu et l'écart
    au second meilleur rolloff fournissent un indicateur de confiance.
    """
    df = float(f[1] - f[0])
    psd_smooth = _smooth_psd(psd, df, bandwidth_hz, fraction=0.005)

    n_grid = 1024
    fg = center_offset_hz + np.linspace(-bandwidth_hz / 2.0, bandwidth_hz / 2.0, n_grid)
    pg = np.interp(fg, f, psd_smooth)
    mask = np.abs(fg - center_offset_hz) <= 0.495 * bandwidth_hz
    fg_rel = fg[mask] - center_offset_hz
    pg = pg[mask]

    if fg_rel.size < 16:
        return {
            "rolloff": 0.15,
            "rolloff_raw": 0.15,
            "residual": np.nan,
            "residual_second": np.nan,
            "margin": 0.0,
            "success": False,
            "model": None,
            "grid_hz": fg_rel,
            "psd": pg,
        }

    def fit_at(alpha: float) -> Tuple[float, np.ndarray, float, float]:
        template = raised_cosine_psd(fg_rel, symbol_rate_hz, alpha)
        design = np.column_stack([template, np.ones_like(template)])
        coef, _, _, _ = np.linalg.lstsq(design, pg, rcond=None)
        model = design @ coef
        residual = float(np.sum((pg - model) ** 2) / (np.sum(pg ** 2) + EPS))
        return residual, model, float(coef[0]), float(coef[1])

    # Recherche fine du rolloff continu.
    alphas = np.arange(ROLLOFF_MIN, ROLLOFF_MAX + 0.5 * ROLLOFF_STEP, ROLLOFF_STEP)
    best = (np.inf, 0.15)
    for alpha in alphas:
        residual, _, _, _ = fit_at(float(alpha))
        if residual < best[0]:
            best = (residual, float(alpha))
    rolloff_raw = best[1]

    # Résidus sur le jeu discret : sert à la confiance et au choix publié.
    discrete = []
    for alpha in ROLLOFFS:
        residual, _, _, _ = fit_at(alpha)
        discrete.append((residual, alpha))
    discrete.sort(key=lambda item: item[0])
    best_residual, best_alpha = discrete[0]
    second_residual = discrete[1][0] if len(discrete) > 1 else best_residual

    # La valeur publiée reste dans le jeu du simulateur.
    rolloff = float(best_alpha)

    # Modèle final pour la figure.
    _, model, amp, noise = fit_at(rolloff)

    return {
        "rolloff": rolloff,
        "rolloff_raw": float(rolloff_raw),
        "residual": float(best_residual),
        "residual_second": float(second_residual),
        "margin": float(second_residual - best_residual),
        "success": True,
        "model": model,
        "model_amplitude": amp,
        "model_noise": noise,
        "grid_hz": fg_rel,
        "psd": pg,
    }


# ---------------------------------------------------------------------------
# Classification de modulation
# ---------------------------------------------------------------------------

def modulation_features(y: np.ndarray) -> Dict[str, float]:
    """Calcule les moments utiles à la classification.

    - ``m4`` : moment d'ordre 4 de l'enveloppe ;
    - ``p4`` : amplitude de la raie à la fréquence ``4 f`` du signal
      ``y^4`` (forte pour QPSK/OQPSK/16QAM) ;
    - ``p8`` : amplitude de la raie du signal ``y^8`` (QPSK, 8PSK et
      certaines constellations d'ordre supérieur).

    Le signal doit être fourni à 8 échantillons/symbole pour éviter
    l'aliasing des moments d'ordre élevé ; les seuils de classification
    sont calibrés dans ces conditions.
    """
    y = y / np.sqrt(np.mean(np.abs(y) ** 2) + EPS)
    m4 = float(np.mean(np.abs(y) ** 4))

    n = int(y.size)
    window = hann(n, sym=False)
    coherent_gain = float(np.sum(window)) + EPS
    p4 = float(np.max(np.abs(np.fft.fft((y ** 4) * window))) / coherent_gain)
    p8 = float(np.max(np.abs(np.fft.fft((y ** 8) * window))) / coherent_gain)

    return {"m4": m4, "p4": p4, "p8": p8}


def iq_offset_ratio(
    y_up: np.ndarray,
    fs_up: float,
    symbol_rate_hz: float,
    timing_offset_s: float,
) -> Optional[float]:
    """Rapport d'énergie I/Q à un demi-symbole, pour QPSK vs OQPSK.

    On compare l'énergie totale ``|y|²`` à l'instant symbole et à
    ``±T/2``.  Pour QPSK, les deux voies sont actives à l'instant symbole
    et l'énergie y est plus forte qu'à ``±T/2``.  Pour OQPSK, une seule
    voie est active à chaque instant : les deux énergies sont comparables.

    La statistique est invariante à la fréquence porteuse résiduelle et à
    la phase, puisqu'elle n'utilise que ``|y|²``.
    """
    n = int(y_up.size)
    if n < 64 or symbol_rate_hz <= 0.0 or fs_up <= 0.0:
        return None

    period = 1.0 / symbol_rate_hz
    sps = fs_up / symbol_rate_hz
    tau = float(timing_offset_s)
    if not np.isfinite(tau):
        tau = 0.0
    tau = tau % period

    n_symbols = int(np.floor((n / fs_up - tau) / period)) - 1
    if n_symbols < 16:
        return None

    k = np.arange(n_symbols, dtype=np.float64)
    pos0 = (tau + k * period) * fs_up
    valid = (pos0 - sps / 2.0 >= 0.0) & (pos0 + sps / 2.0 < n - 1)
    if int(valid.sum()) < 16:
        return None
    pos0 = pos0[valid]

    power = np.abs(y_up) ** 2
    grid = np.arange(n, dtype=np.float64)
    e0 = float(np.mean(np.interp(pos0, grid, power)))
    e_plus = float(np.mean(np.interp(pos0 + sps / 2.0, grid, power)))
    e_minus = float(np.mean(np.interp(pos0 - sps / 2.0, grid, power)))
    if e_plus <= EPS or e_minus <= EPS:
        return None

    return float(min(e0 / e_plus, e0 / e_minus))


def classify_modulation(
    m4_corrected: float,
    p4_corrected: float,
    p8_corrected: float,
    offset_ratio: Optional[float],
    rolloff_raw: float,
    snr_db: float,
    rail_prominence_db: Optional[float] = None,
) -> Dict[str, Any]:
    """Classe parmi QPSK, OQPSK, 8PSK, 16QAM, 16APSK et 32APSK.

    La classification est hiérarchique :

    - une raie d'ordre 4 notable (``p4c > 0,30``) indique QPSK, OQPSK ou
      16QAM ; le moment d'ordre 4 sépare 16QAM (≈1,50) des PSK (≈1,26) ;
    - QPSK et OQPSK sont départagés en priorité par la différence de
      proéminence entre les raies I²/Q² et celle de l'enveloppe : pour
      OQPSK, les raies des voies sont fortes alors que celle de ``|y|²``
      s'annule (décalage d'un demi-symbole) ; le rapport d'énergie I/Q à
      T/2 et la raie d'ordre 8 servent de critères secondaires ;
    - sans raie d'ordre 4, le moment d'ordre 4 sépare 8PSK (≈1,26),
      16APSK (≈1,43) et 32APSK (≈1,57).
    """
    if not (
        np.isfinite(m4_corrected)
        and np.isfinite(p4_corrected)
        and np.isfinite(p8_corrected)
    ):
        return {
            "modulation": "?",
            "confidence": 0.0,
            "margin": 0.0,
            "decision": "features non finies",
            "p8_score": np.nan,
            "offset_score": np.nan,
        }

    ####################################################################
    # Famille avec raie d'ordre 4 : QPSK / OQPSK / 16QAM
    ####################################################################
    if p4_corrected > P4_LIKE_THRESHOLD:
        if m4_corrected > M4_16QAM_THRESHOLD:
            margin = float(m4_corrected - M4_16QAM_THRESHOLD)
            confidence = float(np.clip(margin / 0.10, 0.0, 1.0))
            return {
                "modulation": "16QAM",
                "confidence": confidence,
                "margin": margin,
                "decision": "p4 élevé + m4 > 1,38",
                "p8_score": np.nan,
                "offset_score": np.nan,
            }

        alpha = float(np.clip(rolloff_raw, ROLLOFFS[0], ROLLOFFS[-1]))
        # Seuil du rapport d'énergie I/Q, dépendant du rolloff.
        offset_threshold = 0.88 + 0.80 * alpha
        if offset_ratio is not None and np.isfinite(offset_ratio):
            offset_score = (float(offset_ratio) - offset_threshold) / 0.15
        else:
            offset_score = 0.0

        # La raie d'ordre 8 est exploitable à partir de ~6 dB.
        if snr_db is not None and np.isfinite(snr_db) and snr_db >= 6.0:
            p8_score = (float(p8_corrected) - P8_QPSK_THRESHOLD) / 0.25
            w_p8 = float(np.clip((snr_db - 4.0) / 6.0, 0.0, 1.0))
        else:
            p8_score = np.nan
            w_p8 = 0.0

        # Critère principal : les raies I²/Q² sont fortes pour OQPSK et
        # presque annulées dans |y|², alors que c'est l'inverse pour QPSK.
        rail_score = np.nan
        if rail_prominence_db is not None and np.isfinite(rail_prominence_db):
            # Score orienté comme les autres : positif -> QPSK,
            # négatif -> OQPSK.
            rail_score = -(float(rail_prominence_db) - 1.0) / 2.0

        if (
            np.isfinite(rail_score)
            and abs(float(rail_prominence_db) - 1.0) > 1.5
        ):
            score = rail_score + 0.25 * offset_score
            if np.isfinite(p8_score):
                score += 0.25 * p8_score
            decision = (
                "p4 élevé ; QPSK/OQPSK via raies I²/Q² vs enveloppe "
                "(p8 et énergie I/Q en appui)"
            )
        elif np.isfinite(p8_score):
            score = w_p8 * p8_score + (1.0 - w_p8) * offset_score
            decision = (
                "p4 élevé ; raie I²/Q² ambiguë ; QPSK/OQPSK via p8 "
                "et énergie I/Q à T/2"
            )
        else:
            score = offset_score
            decision = "p4 élevé ; QPSK/OQPSK via énergie I/Q à T/2"

        modulation = "QPSK" if score >= 0.0 else "OQPSK"
        margin = float(abs(score))
        confidence = float(np.clip(margin / 1.5, 0.0, 1.0))
        return {
            "modulation": modulation,
            "confidence": confidence,
            "margin": margin,
            "decision": decision,
            "p8_score": p8_score,
            "offset_score": offset_score,
            "rail_score": rail_score,
            "rail_prominence_db": rail_prominence_db,
        }

    ####################################################################
    # Famille sans raie d'ordre 4 : 8PSK / 16APSK / 32APSK
    ####################################################################
    if m4_corrected < M4_8PSK_MAX:
        modulation = "8PSK"
        margin = float(M4_8PSK_MAX - m4_corrected)
        confidence = float(np.clip(margin / 0.08, 0.0, 1.0))
    elif m4_corrected < M4_16APSK_MAX:
        modulation = "16APSK"
        margin = float(min(
            m4_corrected - M4_8PSK_MAX,
            M4_16APSK_MAX - m4_corrected,
        ))
        confidence = float(np.clip(margin / 0.07, 0.0, 1.0))
    else:
        modulation = "32APSK"
        margin = float(m4_corrected - M4_16APSK_MAX)
        confidence = float(np.clip(margin / 0.08, 0.0, 1.0))

    return {
        "modulation": modulation,
        "confidence": confidence,
        "margin": margin,
        "decision": "p4 faible + m4 corrigé",
        "p8_score": np.nan,
        "offset_score": np.nan,
    }


# ---------------------------------------------------------------------------
# Analyse d'une porteuse et de toutes les porteuses
# ---------------------------------------------------------------------------

def analyze_carrier(
    carrier: Dict[str, Any],
    base_dir: str,
    nperseg: Optional[int] = None,
    cyclo_search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    cyclo_min_prominence_db: float = DEFAULT_CYCLO_MIN_PROMINENCE_DB,
) -> Dict[str, Any]:
    """Analyse une porteuse et retourne les résultats mesurés."""
    y, fs, bandwidth, noise_psd, snr_db = read_channel(carrier, base_dir)
    f, psd, nperseg_used = compute_psd(y, fs, nperseg=nperseg)

    # Plancher de bruit : valeur de detect.py, sinon estimation spectrale.
    if noise_psd is None:
        in_band = np.abs(f) <= bandwidth / 2.0
        noise_psd = float(np.percentile(psd[in_band], 5.0)) if np.any(in_band) else float(np.min(psd))
    noise_psd = max(float(noise_psd), EPS)

    # Rs grossier par la largeur à -3 dB de la PSD, puis Rs fin par le
    # pic du cyclospectre.  Le pic doit être suffisamment marqué ; sinon
    # on conserve l'estimation PSD (le pic et sa phase restent mémorisés).
    sr = estimate_symbol_rate(f, psd, bandwidth, noise_psd)
    psd_symbol_rate = float(sr["symbol_rate_hz"])
    center_offset = float(sr["center_offset_hz"])

    cyclo = estimate_cyclospectrum(
        y,
        fs,
        psd_symbol_rate,
        search_fraction=cyclo_search_fraction,
    )

    # Variante corrigée du CFO : la raie I²/Q² est alors unique et son
    # maximum donne directement Rs, sans dédoublement.  On ne l'utilise
    # que si la raie corrigée est franche et cohérente avec le Rs grossier.
    cyclo_cfo_corrected = False
    if cyclo.get("success"):
        cfo_cyc, prom_cyc = _estimate_cyclo_cfo(y, fs, psd_symbol_rate)
        if (
            np.isfinite(prom_cyc)
            and prom_cyc >= 12.0
            and abs(cfo_cyc) <= 0.03 * psd_symbol_rate
        ):
            if abs(cfo_cyc) > EPS:
                n_cyc = np.arange(y.size, dtype=np.float64)
                y_cyc = y * np.exp(
                    -1j * 2.0 * np.pi * cfo_cyc * n_cyc / fs
                )
            else:
                y_cyc = y
            cyclo_cyc = estimate_cyclospectrum(
                y_cyc,
                fs,
                psd_symbol_rate,
                search_fraction=cyclo_search_fraction,
                allow_rail_doublet=False,
            )
            if cyclo_cyc.get("success"):
                cand_cyc = cyclo_cyc.get("candidates", {})

                def _prom_cyc(key: str) -> float:
                    item = cand_cyc.get(key, {})
                    if item.get("success"):
                        return float(item.get("prominence_db", np.nan))
                    return float("nan")

                pi_c = _prom_cyc("i_rail")
                pq_c = _prom_cyc("q_rail")
                if (
                    np.isfinite(pi_c) and np.isfinite(pq_c)
                    and min(pi_c, pq_c) >= 16.0
                    and abs(cyclo_cyc["symbol_rate_hz"] - psd_symbol_rate)
                        <= 0.01 * psd_symbol_rate
                ):
                    cyclo = cyclo_cyc
                    cyclo_cfo_corrected = True

    # Différence de proéminence entre les raies I²/Q² et celle de
    # l'enveloppe : très positive pour OQPSK, négative pour QPSK.
    rail_prominence_db = None
    if cyclo.get("success"):
        cand = cyclo.get("candidates", {})

        def _cand_prom(key: str) -> float:
            item = cand.get(key, {})
            if item.get("success"):
                return float(item.get("prominence_db", np.nan))
            return float("nan")

        pi = _cand_prom("i_rail")
        pq = _cand_prom("q_rail")
        pe = _cand_prom("envelope")
        if np.isfinite(pi) and np.isfinite(pq) and np.isfinite(pe):
            rail_prominence_db = float(min(pi, pq) - pe)
    if cyclo.get("success") and cyclo["prominence_db"] >= cyclo_min_prominence_db:
        symbol_rate = float(cyclo["symbol_rate_hz"])
        symbol_rate_method = "cyclospectrum"
    else:
        symbol_rate = psd_symbol_rate
        symbol_rate_method = "psd_fallback"

    ro = estimate_rolloff(
        f=f,
        psd=psd,
        bandwidth_hz=bandwidth,
        symbol_rate_hz=symbol_rate,
        center_offset_hz=center_offset,
    )

    # SNR utilisé pour corriger le moment d'ordre 4 et les raies.
    if snr_db is None:
        flat = sr.get("flat_psd", np.max(psd))
        snr_lin_est = max(float(flat) / noise_psd - 1.0, EPS)
        snr_db = float(10.0 * np.log10(snr_lin_est))
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    ps = snr_lin / (1.0 + snr_lin)
    pn = 1.0 / (1.0 + snr_lin)

    # Les moments et raies sont calculés à 8 échantillons/symbole pour
    # éviter l'aliasing des moments d'ordre élevé du signal canalise.
    n_up = int(round(y.size * ANALYSIS_SPS * symbol_rate / fs))
    if n_up < 64:
        y_up = y
        fs_up = fs
    else:
        y_up = resample(y, n_up)
        fs_up = fs * n_up / y.size

    feats = modulation_features(y_up)
    m4 = float(feats["m4"])
    p4 = float(feats["p4"])
    p8 = float(feats["p8"])
    m4_corrected = (m4 - 4.0 * ps * pn - 2.0 * pn ** 2) / max(ps ** 2, EPS)
    p4_corrected = p4 / max(ps ** 2, EPS)
    p8_corrected = p8 / max(ps ** 4, EPS)

    timing_for_feature = (
        float(cyclo.get("timing_offset_s", 0.0))
        if cyclo.get("success") else 0.0
    )
    offset_ratio = iq_offset_ratio(
        y_up,
        fs_up,
        symbol_rate,
        timing_for_feature,
    )

    mod = classify_modulation(
        m4_corrected=m4_corrected,
        p4_corrected=p4_corrected,
        p8_corrected=p8_corrected,
        offset_ratio=offset_ratio,
        rolloff_raw=ro["rolloff_raw"],
        snr_db=float(snr_db),
        rail_prominence_db=rail_prominence_db,
    )

    flat = sr.get("flat_psd", np.nan)
    snr_psd_db = (
        float(10.0 * np.log10(max(float(flat) / noise_psd - 1.0, EPS)))
        if flat is not None and np.isfinite(flat) else np.nan
    )

    cyclo_ok = bool(cyclo.get("success", False))
    cyclo_rs = float(cyclo["symbol_rate_hz"]) if cyclo_ok else float("nan")
    cyclo_phase = float(cyclo["peak_phase_rad"]) if cyclo_ok else float("nan")
    cyclo_mag = float(cyclo["peak_magnitude"]) if cyclo_ok else float("nan")
    cyclo_prom = float(cyclo["prominence_db"]) if cyclo_ok else float("nan")
    cyclo_tau_s = float(cyclo["timing_offset_s"]) if cyclo_ok else float("nan")
    cyclo_tau_samples = float(cyclo["timing_offset_samples"]) if cyclo_ok else float("nan")
    cyclo_reliable = bool(cyclo_ok and cyclo_prom >= cyclo_min_prominence_db)

    # OQPSK : la démodulation prélève I à l'instant symbole et Q à +T/2.
    # Le calage publié doit donc être celui de la voie I, et non celui de
    # l'enveloppe (qui peut tomber entre les deux voies).
    if mod["modulation"] == "OQPSK" and cyclo_ok:
        tau_i = float(cyclo.get("timing_offset_i_s", np.nan))
        if np.isfinite(tau_i):
            cyclo_tau_s = tau_i
            cyclo_tau_samples = float(
                (tau_i * fs) % (fs / max(cyclo_rs, EPS))
            )

    result = {
        "symbol_rate_hz": symbol_rate,
        "symbol_rate_method": symbol_rate_method,
        "psd_symbol_rate_hz": psd_symbol_rate,
        "cyclospectrum_success": cyclo_ok,
        "cyclospectrum_symbol_rate_hz": cyclo_rs,
        "cyclospectrum_peak_phase_rad": cyclo_phase,
        "cyclospectrum_peak_magnitude": cyclo_mag,
        "cyclospectrum_prominence_db": cyclo_prom,
        "cyclospectrum_peak_bin": int(cyclo.get("peak_bin", -1)) if cyclo_ok else -1,
        "cyclospectrum_bin_delta": float(cyclo.get("bin_delta", 0.0)) if cyclo_ok else float("nan"),
        "cyclospectrum_phase_reliable": cyclo_reliable,
        "cyclospectrum_search_low_hz": float(cyclo.get("search_low_hz", np.nan)) if cyclo_ok else float("nan"),
        "cyclospectrum_search_high_hz": float(cyclo.get("search_high_hz", np.nan)) if cyclo_ok else float("nan"),
        "cyclospectrum_statistic": cyclo.get("statistic", "envelope") if cyclo_ok else None,
        "cyclospectrum_cfo_corrected": bool(cyclo_cfo_corrected),
        "cyclospectrum_timing_i_s": (
            float(cyclo.get("timing_offset_i_s", np.nan)) if cyclo_ok else float("nan")
        ),
        "cyclospectrum_timing_q_s": (
            float(cyclo.get("timing_offset_q_s", np.nan)) if cyclo_ok else float("nan")
        ),
        "symbol_timing_offset_s": cyclo_tau_s,
        "symbol_timing_offset_samples": cyclo_tau_samples,
        "rolloff": ro["rolloff"],
        "rolloff_raw": ro["rolloff_raw"],
        "modulation": mod["modulation"],
        "modulation_confidence": mod["confidence"],
        "symbol_rate_center_offset_hz": center_offset,
        "snr_db": float(snr_db),
        "snr_psd_db": snr_psd_db,
        "m4": m4,
        "m4_corrected": m4_corrected,
        "p4_line": p4,
        "p8_line": p8,
        "p4_corrected": p4_corrected,
        "p8_corrected": p8_corrected,
        "iq_offset_ratio": (
            float(offset_ratio) if offset_ratio is not None else float("nan")
        ),
        "modulation_decision": mod["decision"],
        "modulation_p8_score": mod["p8_score"],
        "modulation_offset_score": mod["offset_score"],
        "modulation_rail_score": mod.get("rail_score", np.nan),
        "rail_prominence_db": (
            float(rail_prominence_db)
            if rail_prominence_db is not None else np.nan
        ),
        "rolloff_residual": ro["residual"],
        "rolloff_margin": ro["margin"],
        "modulation_margin": mod["margin"],
        "symbol_rate_success": bool(sr["success"]),
        "rolloff_success": bool(ro["success"]),
        "nperseg": int(nperseg_used),
        "n_samples": int(y.size),
        "bandwidth_hz": bandwidth,
        # Séries conservées pour les figures uniquement.
        "_plot": {
            "f_hz": f,
            "psd": psd,
            "noise_psd": noise_psd,
            "center_offset_hz": center_offset,
            "grid_hz": ro["grid_hz"],
            "psd_grid": ro["psd"],
            "model": ro["model"],
            "cyclo_freqs_hz": cyclo.get("band_freqs_hz") if cyclo_ok else None,
            "cyclo_magnitude_db": cyclo.get("band_magnitude_db") if cyclo_ok else None,
            "cyclo_peak_hz": cyclo_rs,
            "cyclo_coarse_hz": psd_symbol_rate,
            "cyclo_prominence_db": cyclo_prom,
            "symbol_rate_method": symbol_rate_method,
        },
    }
    return result


def analyze_carriers(
    data: Dict[str, Any],
    base_dir: str,
    nperseg: Optional[int] = None,
    cyclo_search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    cyclo_min_prominence_db: float = DEFAULT_CYCLO_MIN_PROMINENCE_DB,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Analyse toutes les porteuses et enrichit les dictionnaires.

    Retourne ``(carriers_enrichis, metadata)``.
    """
    carriers = data.get("carriers", [])
    enriched: List[Dict[str, Any]] = []
    n_ok = 0
    n_failed = 0
    errors: List[Dict[str, Any]] = []

    for idx, carrier in enumerate(carriers):
        cid = int(carrier.get("id", idx))
        try:
            result = analyze_carrier(
                carrier,
                base_dir,
                nperseg=nperseg,
                cyclo_search_fraction=cyclo_search_fraction,
                cyclo_min_prominence_db=cyclo_min_prominence_db,
            )
            carrier_out = dict(carrier)
            carrier_out.update({
                "measured_symbol_rate_hz": result["symbol_rate_hz"],
                "measured_rolloff": result["rolloff"],
                "measured_modulation": result["modulation"],
                "measured_modulation_confidence": result["modulation_confidence"],
                "cyclospectrum_peak_phase_rad": result["cyclospectrum_peak_phase_rad"],
                "symbol_timing_offset_s": result["symbol_timing_offset_s"],
                "analysis": {
                    "symbol_rate_hz": result["symbol_rate_hz"],
                    "symbol_rate_method": result["symbol_rate_method"],
                    "psd_symbol_rate_hz": result["psd_symbol_rate_hz"],
                    "cyclospectrum_success": result["cyclospectrum_success"],
                    "cyclospectrum_symbol_rate_hz": result["cyclospectrum_symbol_rate_hz"],
                    "cyclospectrum_peak_phase_rad": result["cyclospectrum_peak_phase_rad"],
                    "cyclospectrum_peak_magnitude": result["cyclospectrum_peak_magnitude"],
                    "cyclospectrum_prominence_db": result["cyclospectrum_prominence_db"],
                    "cyclospectrum_peak_bin": result["cyclospectrum_peak_bin"],
                    "cyclospectrum_bin_delta": result["cyclospectrum_bin_delta"],
                    "cyclospectrum_phase_reliable": result["cyclospectrum_phase_reliable"],
                    "symbol_timing_reliable": result["cyclospectrum_phase_reliable"],
                    "cyclospectrum_search_low_hz": result["cyclospectrum_search_low_hz"],
                    "cyclospectrum_search_high_hz": result["cyclospectrum_search_high_hz"],
                    "cyclospectrum_statistic": result.get("cyclospectrum_statistic"),
                    "cyclospectrum_cfo_corrected": result.get("cyclospectrum_cfo_corrected"),
                    "cyclospectrum_timing_i_s": result.get("cyclospectrum_timing_i_s"),
                    "cyclospectrum_timing_q_s": result.get("cyclospectrum_timing_q_s"),
                    "symbol_timing_offset_s": result["symbol_timing_offset_s"],
                    "symbol_timing_offset_samples": result["symbol_timing_offset_samples"],
                    "rolloff": result["rolloff"],
                    "rolloff_raw": result["rolloff_raw"],
                    "modulation": result["modulation"],
                    "modulation_confidence": result["modulation_confidence"],
                    "modulation_margin": result["modulation_margin"],
                    "snr_db": result["snr_db"],
                    "snr_psd_db": result["snr_psd_db"],
                    "symbol_rate_center_offset_hz": result["symbol_rate_center_offset_hz"],
                    "m4": result["m4"],
                    "m4_corrected": result["m4_corrected"],
                    "p4_line": result["p4_line"],
                    "p8_line": result["p8_line"],
                    "p4_corrected": result["p4_corrected"],
                    "p8_corrected": result["p8_corrected"],
                    "iq_offset_ratio": result["iq_offset_ratio"],
                    "modulation_decision": result["modulation_decision"],
                    "rail_prominence_db": result.get("rail_prominence_db"),
                    "modulation_rail_score": result.get("modulation_rail_score"),
                    "modulation_p8_score": result["modulation_p8_score"],
                    "modulation_offset_score": result["modulation_offset_score"],
                    "rolloff_residual": result["rolloff_residual"],
                    "rolloff_margin": result["rolloff_margin"],
                    "nperseg": result["nperseg"],
                    "n_samples": result["n_samples"],
                    "method": (
                        "cyclospectrum peak (parabolic interpolation) + "
                        "SRRC template fit; classification hiérarchique "
                        "m4/p4/p8 + énergie I/Q à T/2"
                    ),
                },
                "_analysis_plot": result["_plot"],
            })
            n_ok += 1
            if progress:
                print(
                    f"  [#{cid:02d}] Rs={result['symbol_rate_hz']/1e3:9.2f} kBd  "
                    f"({result['symbol_rate_method']}, pic "
                    f"{result['cyclospectrum_prominence_db']:5.1f} dB)  "
                    f"alpha={result['rolloff']:.2f} (brut {result['rolloff_raw']:.3f})  "
                    f"{result['modulation']:7s}  conf={result['modulation_confidence']:.2f}"
                )
        except Exception as exc:
            n_failed += 1
            carrier_out = dict(carrier)
            carrier_out["analysis_error"] = str(exc)
            errors.append({"id": cid, "error": str(exc)})
            if progress:
                print(f"  [#{cid:02d}] ÉCHEC : {exc}")
        enriched.append(carrier_out)

    metadata = {
        "script": "analyze.py",
        "version": VERSION,
        "method": {
            "symbol_rate": (
                "pic du cyclospectre de |y|^2, interpolation parabolique ; "
                "repli sur la largeur à -3 dB de la PSD si la proéminence "
                "du pic est insuffisante"
            ),
            "rolloff": "ajustement du gabarit SRRC, recherche fine puis arrondi au jeu",
            "modulation": (
                "classification hiérarchique : p4 élevé -> QPSK/OQPSK/16QAM "
                "(m4 + p8 + énergie I/Q à T/2) ; sinon 8PSK/16APSK/32APSK "
                "via m4 corrigé"
            ),
        },
        "parameters": {
            "nperseg_rule": "min(4096, max(256, N//32))",
            "modulation_analysis_sps": ANALYSIS_SPS,
            "rolloff_grid": list(ROLLOFFS),
            "rolloff_search": [ROLLOFF_MIN, ROLLOFF_MAX, ROLLOFF_STEP],
            "p4_like_threshold": P4_LIKE_THRESHOLD,
            "m4_16qam_threshold": M4_16QAM_THRESHOLD,
            "m4_8psk_max": M4_8PSK_MAX,
            "m4_16apsk_max": M4_16APSK_MAX,
            "p8_qpsk_threshold": P8_QPSK_THRESHOLD,
            "modulations": list(MODULATIONS),
            "cyclospectrum_search_fraction": float(cyclo_search_fraction),
            "cyclospectrum_min_prominence_db": float(cyclo_min_prominence_db),
        },
        "symbol_timing": {
            "phase_field": "cyclospectrum_peak_phase_rad",
            "phase_units": "radians",
            "offset_field": "symbol_timing_offset_s",
            "offset_units": (
                "secondes ; symbol_timing_offset_samples est en échantillons "
                "à la fréquence Fs_ch du canal"
            ),
            "window": "Hann symétrique, origine temporelle centrée",
            "formula": (
                "tau = (pi*Rs*(N-1)/Fs - phase) / (2*pi*Rs) mod 1/Rs"
            ),
            "note": (
                "tau est relatif au début du canal IQ ; une constante de "
                "phase liée à la mise en forme peut subsister et être "
                "absorbée par une boucle de rythme."
            ),
        },
        "n_carriers": len(carriers),
        "n_analyzed": n_ok,
        "n_failed": n_failed,
        "errors": errors,
    }
    return enriched, metadata


# ---------------------------------------------------------------------------
# Sauvegarde et figure
# ---------------------------------------------------------------------------

def update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> None:
    """Met à jour ``carriers.json`` de façon atomique.

    Les séries internes ``_analysis_plot`` sont retirées avant écriture.
    """
    clean_carriers = []
    for carrier in carriers:
        c = {k: v for k, v in carrier.items() if not k.startswith("_")}
        clean_carriers.append(c)

    data = dict(data)
    data["carriers"] = clean_carriers
    data["analysis"] = metadata

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def plot_analysis(
    carriers: List[Dict[str, Any]],
    output_png: str,
    show: bool = False,
) -> None:
    """Trace la PSD mesurée et le gabarit SRRC ajusté pour chaque porteuse."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = [c.get("_analysis_plot") for c in carriers]
    n = len(carriers)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols, 2.8 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        r = results[idx]
        if r is None:
            ax.text(0.5, 0.5, "analyse indisponible", ha="center", va="center")
            ax.set_axis_off()
            continue

        f_mhz = r["f_hz"] / 1e6
        psd_db = 10.0 * np.log10(np.maximum(r["psd"], EPS))
        ax.plot(f_mhz, psd_db, color="#2563eb", lw=0.8, label="PSD mesurée")

        if r["model"] is not None:
            # Le gabarit est ajusté en fréquence relative ; on le replace
            # autour du décalage résiduel du canal pour l'affichage.
            fg_mhz = (r["grid_hz"] + r["center_offset_hz"]) / 1e6
            model_db = 10.0 * np.log10(np.maximum(r["model"], EPS))
            ax.plot(fg_mhz, model_db, color="#dc2626", lw=1.0, ls="--",
                    label="gabarit SRRC")

        ax.axvline(r["center_offset_hz"] / 1e6, color="#111827", lw=0.7, ls=":")
        ax.set_xlim(-0.55 * carrier.get("bandwidth_hz", 1.0) / 1e6,
                    0.55 * carrier.get("bandwidth_hz", 1.0) / 1e6)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Fréquence baseband (MHz)", fontsize=7)
        ax.set_ylabel("PSD (dB/Hz)", fontsize=7)
        ax.tick_params(labelsize=7)
        method = r.get("symbol_rate_method", "?")
        method_short = "cyclo" if method == "cyclospectrum" else "PSD"
        ax.set_title(
            f"#{carrier.get('id')}  Rs={carrier.get('measured_symbol_rate_hz', 0)/1e3:.1f} kBd "
            f"[{method_short}]  α={carrier.get('measured_rolloff', 0):.2f}\n"
            f"{carrier.get('measured_modulation', '?')}  "
            f"conf={carrier.get('measured_modulation_confidence', 0):.2f}",
            fontsize=8.5,
        )
        ax.legend(fontsize=6.5, loc="lower left")

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Caractérisation des porteuses : PSD mesurée et gabarit SRRC ajusté",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Analyse enregistrée dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


def plot_cyclospectrum(
    carriers: List[Dict[str, Any]],
    output_png: str,
    show: bool = False,
) -> None:
    """Trace le cyclospectre autour de Rs pour chaque porteuse."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(carriers)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols, 2.7 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        r = carrier.get("_analysis_plot")
        if r is None or r.get("cyclo_freqs_hz") is None:
            ax.text(0.5, 0.5, "cyclospectre indisponible",
                    ha="center", va="center")
            ax.set_axis_off()
            continue

        # Unité d'affichage : MHz pour les porteuses larges, kHz sinon.
        if r["cyclo_peak_hz"] >= 1e6:
            unit_scale = 1e6
            unit_label = "MHz"
        else:
            unit_scale = 1e3
            unit_label = "kHz"
        freqs_plot = np.asarray(r["cyclo_freqs_hz"]) / unit_scale
        mags_db = np.asarray(r["cyclo_magnitude_db"])
        peak_plot = r["cyclo_peak_hz"] / unit_scale
        coarse_plot = r["cyclo_coarse_hz"] / unit_scale

        # Zoom autour du pic : le lobe principal fait quelques bins.
        peak_idx = int(np.argmin(np.abs(freqs_plot - peak_plot)))
        half_zoom = 20
        lo = max(0, peak_idx - half_zoom)
        hi = min(freqs_plot.size, peak_idx + half_zoom + 1)
        f_zoom = freqs_plot[lo:hi]
        m_zoom = mags_db[lo:hi]
        m_smooth = gaussian_filter1d(m_zoom, sigma=1.5, mode="nearest")

        ax.plot(f_zoom, m_zoom, color="#9ca3af", lw=0.7, label="|U(f)| brut")
        ax.plot(f_zoom, m_smooth, color="#2563eb", lw=1.1, label="|U(f)| lissé")
        ax.axhline(0.0, color="#6b7280", lw=0.7, ls=":")
        ax.plot(
            [peak_plot],
            [mags_db[peak_idx]],
            "o", color="#dc2626", ms=4.5, label="pic interpolé",
        )
        ax.axvline(
            peak_plot,
            color="#dc2626", lw=1.0, ls="--",
        )
        ax.axvline(
            coarse_plot,
            color="#111827", lw=0.9, ls=":", label="Rs PSD grossier",
        )
        # Le trait du Rs grossier peut être hors du zoom ; on impose les
        # limites pour garder le pic centré et lisible.
        ax.set_xlim(float(f_zoom[0]), float(f_zoom[-1]))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(alpha=0.25)
        ax.set_xlabel(f"Fréquence cyclique ({unit_label})", fontsize=7)
        ax.set_ylabel("Cyclospectre relatif (dB)", fontsize=7)
        ax.tick_params(labelsize=7)
        method = r.get("symbol_rate_method", "?")
        ax.set_title(
            f"#{carrier.get('id')}  Rs={carrier.get('measured_symbol_rate_hz', 0)/1e3:.2f} kBd\n"
            f"pic={r.get('cyclo_prominence_db', float('nan')):.1f} dB  "
            f"[{method}]",
            fontsize=8.5,
        )
        ax.legend(fontsize=6.5, loc="lower left")

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Cyclospectre de |y|² : pic à Rs et interpolation parabolique",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Cyclospectre enregistré dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Résumé terminal
# ---------------------------------------------------------------------------

def print_summary(
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    carriers_path: str,
    plot_path: Optional[str],
    cyclo_plot_path: Optional[str] = None,
) -> None:
    print()
    print("Analyse des porteuses terminée")
    print(f"  Porteuses traitées  : {metadata['n_carriers']:10d}")
    print(f"  Analyses réussies   : {metadata['n_analyzed']:10d}")
    print(f"  Échecs              : {metadata['n_failed']:10d}")
    print()
    if carriers:
        print(
            "  #    Fc (MHz)   B (MHz)   Rs (kBd)   Méthode   Pic(dB)  "
            "Rolloff   Modulation   Conf.   SNR (dB)"
        )
        print("-" * 112)
        for carrier in carriers:
            if "analysis_error" in carrier:
                print(
                    f"{carrier.get('id', 0):3d}   ERREUR : {carrier['analysis_error']}"
                )
                continue
            ana = carrier.get("analysis", {})
            method = ana.get("symbol_rate_method", "?")
            method_short = "cyclo" if method == "cyclospectrum" else "PSD"
            print(
                f"{carrier.get('id', 0):3d} "
                f"{carrier.get('center_freq_hz', 0.0)/1e6:10.4f} "
                f"{carrier.get('bandwidth_hz', 0.0)/1e6:9.4f} "
                f"{carrier.get('measured_symbol_rate_hz', 0.0)/1e3:10.2f} "
                f"{method_short:>9s} "
                f"{ana.get('cyclospectrum_prominence_db', float('nan')):8.1f} "
                f"{carrier.get('measured_rolloff', 0.0):9.2f} "
                f"{carrier.get('measured_modulation', '?'):>10s} "
                f"{carrier.get('measured_modulation_confidence', 0.0):7.2f} "
                f"{ana.get('snr_db', float('nan')):8.2f}"
            )
    else:
        print("  Aucune porteuse à analyser.")
    print()
    print(f"  JSON mis à jour     : {carriers_path}")
    if plot_path:
        print(f"  Figure PSD/gabarit  : {plot_path}")
    if cyclo_plot_path:
        print(f"  Figure cyclospectre : {cyclo_plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Caractérisation des porteuses : rythme symbole, rolloff et "
            "modulation à partir des IQ canalises."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier de détection/canalisation (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure PSD/gabarit (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--cyclo-plot", default=DEFAULT_CYCLO_PLOT,
                        help=f"Figure du cyclospectre (défaut : {DEFAULT_CYCLO_PLOT})")
    parser.add_argument("--no-plot", action="store_true",
                        help="Ne génère aucune figure")
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure")
    parser.add_argument("--nperseg", type=int, default=None,
                        help="Longueur de segment Welch (défaut : N//32, max 4096)")
    parser.add_argument("--cyclo-search-percent", type=float,
                        default=100.0 * DEFAULT_CYCLO_SEARCH_FRACTION,
                        help=(
                            "Demi-largeur de recherche du pic cyclospectal, "
                            "en pourcentage du Rs PSD (défaut : "
                            f"{100.0 * DEFAULT_CYCLO_SEARCH_FRACTION:.1f})"
                        ))
    parser.add_argument("--cyclo-min-prominence-db", type=float,
                        default=DEFAULT_CYCLO_MIN_PROMINENCE_DB,
                        help=(
                            "Proéminence minimale du pic cyclospectal pour "
                            f"l'utiliser (défaut : "
                            f"{DEFAULT_CYCLO_MIN_PROMINENCE_DB:.1f} dB)"
                        ))
    parser.add_argument("--quiet", action="store_true",
                        help="Réduit les messages de progression")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        carriers_path = os.path.abspath(args.carriers)
        base_dir = os.path.dirname(carriers_path)
        data = load_carriers(carriers_path)

        if not args.quiet:
            print(f"[analyze] {len(data['carriers'])} porteuse(s) à analyser")

        carriers, metadata = analyze_carriers(
            data=data,
            base_dir=base_dir,
            nperseg=args.nperseg,
            cyclo_search_fraction=args.cyclo_search_percent / 100.0,
            cyclo_min_prominence_db=args.cyclo_min_prominence_db,
            progress=not args.quiet,
        )

        update_carriers_json(carriers_path, data, carriers, metadata)

        plot_path = None
        cyclo_plot_path = None
        if not args.no_plot:
            plot_path = args.plot
            if not os.path.isabs(plot_path):
                plot_path = os.path.join(base_dir, plot_path)
            try:
                plot_analysis(carriers, plot_path, show=args.show)
            except Exception as exc:
                print(f"[avertissement] Figure non générée : {exc}", file=sys.stderr)
                plot_path = None

            cyclo_plot_path = args.cyclo_plot
            if not os.path.isabs(cyclo_plot_path):
                cyclo_plot_path = os.path.join(base_dir, cyclo_plot_path)
            try:
                plot_cyclospectrum(carriers, cyclo_plot_path, show=False)
            except Exception as exc:
                print(
                    f"[avertissement] Figure cyclospectre non générée : {exc}",
                    file=sys.stderr,
                )
                cyclo_plot_path = None

        print_summary(carriers, metadata, carriers_path, plot_path, cyclo_plot_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
