#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detect.py
=========

Détection des porteuses présentes dans un signal de transpondeur satellite.

Le script :

  1. lit le signal I/Q entrelacé ``signal.bin`` (entiers signés 16 bits
     little-endian) ;
  2. lit la fréquence d'échantillonnage ``Fs`` et la bande du transpondeur
     ``BW`` dans ``signal_params.json`` ;
  3. reconstruit une densité spectrale de puissance (PSD) moyennée par la
     méthode de Welch ;
  4. estime le plancher de bruit avec une méthode CFAR à statistique
     d'ordre (OS-CFAR) : filtre glissant de percentile, puis raffinement
     du plancher par interpolation dans les zones occupées par les
     porteuses ;
  5. détecte les maxima du rapport signal/bruit spectral, délimite le
     support fréquentiel de chaque porteuse et estime sa fréquence
     centrale, sa bande passante occupée et son SNR ;
  6. affiche le spectre avec les porteuses identifiées ;
  7. enregistre les caractéristiques dans ``carriers.json``.

Exemple
-------
    python3 detect.py
    python3 detect.py --signal signal.bin --params signal_params.json
    python3 detect.py --no-show --threshold-db 1.0

Le module peut aussi être importé :

    from detect import load_signal, compute_psd, detect_carriers
    x, params = load_signal("signal.bin", "signal_params.json")
    f, psd, meta = compute_psd(x, params["sample_rate_hz"])
    carriers, info = detect_carriers(f, psd, params)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.signal import find_peaks, welch

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_SIGNAL = "signal.bin"
DEFAULT_PARAMS = "signal_params.json"
DEFAULT_OUTPUT = "carriers.json"
DEFAULT_PLOT = "detection.png"

# Résolution fréquentielle visée pour la PSD de Welch.
TARGET_DF_HZ = 6.0e3

# Paramètres du CFAR.
DEFAULT_CFAR_PERCENTILE = 20.0       # percentile du filtre OS-CFAR
DEFAULT_CFAR_WINDOW_HZ = 8.0e6       # fenêtre de référence glissante
DEFAULT_THRESHOLD_DB = 1.0           # seuil CFAR (au-dessus du plancher)
DEFAULT_PROMINENCE_DB = 1.0          # proéminence minimale d'un pic
DEFAULT_EDGE_DROP_DB = 15.0          # descente sous le pic pour les bords
DEFAULT_EDGE_FLOOR_DB = 1.25         # niveau minimal des bords (au-dessus bruit)
DEFAULT_EDGE_GUARD_HZ = 0.25e6       # garde vis-à-vis des bords de bande
DEFAULT_NOISE_GUARD_HZ = 0.50e6      # garde pour l'estimation du plancher
DEFAULT_REFINE_GUARD_HZ = 0.15e6     # dilatation du masque des porteuses
DEFAULT_MIN_BANDWIDTH_HZ = 20.0e3    # largeur minimale d'une détection

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture du signal et des paramètres
# ---------------------------------------------------------------------------

def load_signal(
    signal_path: str = DEFAULT_SIGNAL,
    params_path: str = DEFAULT_PARAMS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Charge le signal I/Q et les paramètres de simulation.

    Retourne ``(x, params)`` où ``x`` est le signal complexe normalisé par
    le facteur d'échelle int16 enregistré dans le JSON.
    """
    if not os.path.isfile(signal_path):
        raise FileNotFoundError(f"Fichier signal introuvable : {signal_path}")
    if not os.path.isfile(params_path):
        raise FileNotFoundError(f"Fichier de paramètres introuvable : {params_path}")

    with open(params_path, "r", encoding="utf-8") as fh:
        params = json.load(fh)

    fs = float(params.get("sample_rate_hz", 0.0))
    if fs <= 0.0:
        raise ValueError("sample_rate_hz absent ou invalide dans le JSON.")

    transponder = params.get("transponder", {})
    band_bw = float(transponder.get("bandwidth_hz", 0.0))
    if band_bw <= 0.0:
        raise ValueError("transponder.bandwidth_hz absent ou invalide dans le JSON.")
    if band_bw > fs:
        raise ValueError(
            f"Bande du transpondeur ({band_bw/1e6:.3f} MHz) supérieure à Fs "
            f"({fs/1e6:.3f} MHz)."
        )

    # Facteur d'échelle utilisé lors de la quantification int16.
    output = params.get("output", {})
    scale = float(output.get("scale", output.get("full_scale", 32767.0)))
    if scale <= 0.0:
        raise ValueError("Facteur d'échelle int16 invalide dans le JSON.")

    iq = np.fromfile(signal_path, dtype="<i2")
    if iq.size == 0:
        raise ValueError(f"Fichier signal vide : {signal_path}")
    if iq.size % 2 != 0:
        raise ValueError(
            "Le fichier signal contient un nombre impair de valeurs int16 ; "
            "les échantillons I/Q doivent être entrelacés par paires."
        )

    n_samples = iq.size // 2
    n_expected = params.get("n_samples")
    if n_expected is not None and int(n_expected) != n_samples:
        print(
            f"[avertissement] n_samples du JSON ({n_expected}) différent du "
            f"nombre d'échantillons du fichier ({n_samples}).",
            file=sys.stderr,
        )

    x = (iq[0::2].astype(np.float64) + 1j * iq[1::2].astype(np.float64)) / scale
    return x.astype(np.complex128, copy=False), params


# ---------------------------------------------------------------------------
# PSD de Welch
# ---------------------------------------------------------------------------

def choose_nperseg(fs: float, n_samples: int, target_df_hz: float = TARGET_DF_HZ) -> int:
    """Choisit une longueur de segment de Welch donnant ~``target_df_hz``."""
    if n_samples < 256:
        return max(16, n_samples)
    ideal = max(256.0, fs / max(target_df_hz, 1.0))
    nperseg = int(2 ** round(np.log2(ideal)))
    nperseg = max(1024, min(nperseg, 16384))
    nperseg = min(nperseg, n_samples)
    if nperseg % 2:
        nperseg -= 1
    return max(16, nperseg)


def compute_psd(
    x: np.ndarray,
    fs: float,
    nperseg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Calcule la PSD moyennée (Welch) sur deux bandes latérales.

    Retourne ``(f, psd, meta)`` avec les fréquences triées par ordre
    croissant et une PSD en densité (unité²/Hz).
    """
    n_samples = int(x.size)
    if nperseg is None:
        nperseg = choose_nperseg(fs, n_samples)
    nperseg = int(nperseg)
    if nperseg <= 0 or nperseg > n_samples:
        raise ValueError(
            f"nperseg invalide ({nperseg}) pour {n_samples} échantillons."
        )
    noverlap = nperseg // 2

    f, psd = welch(
        x,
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
    psd = psd[order]
    psd = np.maximum(psd, EPS)

    n_segments = max(1, (n_samples - noverlap) // (nperseg - noverlap))
    meta = {
        "nperseg": nperseg,
        "noverlap": noverlap,
        "window": "hann",
        "n_segments": int(n_segments),
        "frequency_resolution_hz": float(fs / nperseg),
    }
    return f, psd, meta


# ---------------------------------------------------------------------------
# Estimation du plancher de bruit (CFAR)
# ---------------------------------------------------------------------------

def _extrapolate_linear(
    f: np.ndarray,
    f_valid: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Interpole ``values`` sur ``f`` puis extrapole linéairement aux bords."""
    out = np.interp(f, f_valid, values)

    if f_valid.size >= 2:
        m = min(50, f_valid.size - 1)
        slope_left = (values[m] - values[0]) / (f_valid[m] - f_valid[0])
        slope_right = (values[-1] - values[-1 - m]) / (
            f_valid[-1] - f_valid[-1 - m]
        )
        left = f < f_valid[0]
        right = f > f_valid[-1]
        out[left] = values[0] + slope_left * (f[left] - f_valid[0])
        out[right] = values[-1] + slope_right * (f[right] - f_valid[-1])
    return out


def estimate_noise_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    window_hz: float,
    percentile: float,
    smooth_hz: float = 0.5e6,
) -> np.ndarray:
    """Estime le plancher de bruit par OS-CFAR glissant.

    Un filtre de percentile est appliqué sur une fenêtre de référence de
    ``window_hz``.  Le percentile bas (20 % par défaut) rejette les
    porteuses et suit les ondulations lentes du plancher.  Le résultat est
    lissé puis extrapolé aux bords de la bande.
    """
    values = psd_db[valid]
    f_valid = f[valid]
    if values.size == 0:
        raise ValueError("Aucune case fréquentielle valide pour le CFAR.")

    size = int(round(window_hz / df))
    size = max(3, size)
    if size % 2 == 0:
        size += 1
    if size > values.size:
        size = values.size if values.size % 2 else values.size - 1
        size = max(3, size)

    floor = percentile_filter(values, percentile=percentile, size=size, mode="nearest")

    sigma = max(1.0, smooth_hz / df)
    sigma = min(sigma, max(1.0, size / 4.0))
    floor = gaussian_filter1d(floor, sigma=sigma, mode="nearest")

    return _extrapolate_linear(f, f_valid, floor)


def refine_noise_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    floor: np.ndarray,
    supports: Sequence[Tuple[int, int]],
    guard_hz: float = DEFAULT_REFINE_GUARD_HZ,
    max_gap_hz: float = 6.0e6,
    smooth_hz: float = 0.2e6,
) -> np.ndarray:
    """Raffine le plancher en interpolant la PSD hors des porteuses.

    Les supports détectés sont masqués (avec une garde), puis la PSD des
    cases bruitées restantes est interpolée sur les zones masquées.  Si un
    trou entre deux cases bruitées est trop grand, on conserve le plancher
    CFAR initial pour éviter une extrapolation hasardeuse.
    """
    mask = np.zeros(f.size, dtype=bool)
    guard = max(1, int(round(guard_hz / df)))
    for lo, hi in supports:
        mask[max(0, lo - guard): min(mask.size, hi + guard + 1)] = True

    noise = valid & ~mask
    if int(noise.sum()) < 10:
        return floor

    f_noise = f[noise]
    p_noise = psd_db[noise]
    out = np.interp(f, f_noise, p_noise)

    # Distance au plus proche point bruité de part et d'autre.
    left = np.searchsorted(f_noise, f, side="right") - 1
    right = np.searchsorted(f_noise, f, side="left")
    left = np.clip(left, 0, f_noise.size - 1)
    right = np.clip(right, 0, f_noise.size - 1)
    dist = np.maximum(np.abs(f - f_noise[left]), np.abs(f - f_noise[right]))
    bad = dist > (max_gap_hz / 2.0)
    out[bad] = floor[bad]

    sigma = max(1.0, smooth_hz / df)
    out = gaussian_filter1d(out, sigma=sigma, mode="nearest")
    return out


# ---------------------------------------------------------------------------
# Détection et caractérisation des porteuses
# ---------------------------------------------------------------------------

def _support_edges(
    statistic: np.ndarray,
    peak: int,
    left_bound: int,
    right_bound: int,
    level: float,
) -> Tuple[int, int]:
    """Étend le support autour d'un pic tant que la statistique reste au-
    dessus du niveau ``level``, sans dépasser les bornes fournies."""
    lo = peak
    while lo > left_bound and statistic[lo - 1] >= level:
        lo -= 1
    hi = peak
    while hi < right_bound and statistic[hi + 1] >= level:
        hi += 1
    return lo, hi


def detect_carriers(
    f: np.ndarray,
    psd: np.ndarray,
    params: Dict[str, Any],
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    cfar_percentile: float = DEFAULT_CFAR_PERCENTILE,
    cfar_window_hz: Optional[float] = None,
    prominence_db: float = DEFAULT_PROMINENCE_DB,
    edge_drop_db: float = DEFAULT_EDGE_DROP_DB,
    edge_floor_db: float = DEFAULT_EDGE_FLOOR_DB,
    refine: bool = True,
    min_bandwidth_hz: float = DEFAULT_MIN_BANDWIDTH_HZ,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Détecte les porteuses et estime leurs caractéristiques.

    Paramètres
    ----------
    f, psd
        Fréquences (Hz) et PSD (densité) issues de :func:`compute_psd`.
    params
        Dictionnaire des paramètres de simulation (utilisé pour ``BW``).
    threshold_db
        Seuil CFAR en dB au-dessus du plancher de bruit estimé.
    cfar_percentile
        Percentile du filtre glissant OS-CFAR.
    cfar_window_hz
        Fenêtre de référence du CFAR.  ``None`` choisit automatiquement
        ``min(8 MHz, 0.35 * BW)``.
    prominence_db
        Proéminence minimale d'un pic pour être retenu.
    edge_drop_db
        Descente sous le pic utilisée pour délimiter le support.
    edge_floor_db
        Niveau minimal du support au-dessus du plancher de bruit.
    refine
        Active le raffinement du plancher de bruit par interpolation.
    min_bandwidth_hz
        Largeur minimale d'une porteuse détectée.

    Retourne ``(carriers, info)``.
    """
    f = np.asarray(f, dtype=np.float64)
    psd = np.maximum(np.asarray(psd, dtype=np.float64), EPS)

    transponder = params.get("transponder", {})
    band_bw = float(transponder.get("bandwidth_hz", 0.0))
    if band_bw <= 0.0:
        band_bw = float(f.max() - f.min())
    if band_bw <= 0.0:
        raise ValueError("Bande du transpondeur invalide.")

    df = float(f[1] - f[0])
    if df <= 0.0:
        raise ValueError("Grille fréquentielle invalide.")

    in_band = np.abs(f) <= band_bw / 2.0
    if int(in_band.sum()) < 8:
        raise ValueError("Pas assez de cases dans la bande du transpondeur.")

    fb = f[in_band]
    pb = psd[in_band]
    psd_db = 10.0 * np.log10(pb)

    # Zone d'estimation du plancher : on évite la transition de bord.
    noise_guard = min(DEFAULT_NOISE_GUARD_HZ, 0.05 * band_bw)
    valid = np.abs(fb) <= (band_bw / 2.0 - noise_guard)
    if int(valid.sum()) < 32:
        valid = np.abs(fb) <= 0.98 * band_bw / 2.0

    if cfar_window_hz is None:
        cfar_window_hz = min(DEFAULT_CFAR_WINDOW_HZ, 0.35 * band_bw)
    cfar_window_hz = float(max(1.0e6, cfar_window_hz))

    floor = estimate_noise_floor(
        psd_db=psd_db,
        f=fb,
        df=df,
        valid=valid,
        window_hz=cfar_window_hz,
        percentile=cfar_percentile,
    )

    # Garde vis-à-vis des bords de bande pour la recherche des pics.
    edge_guard = max(1, int(round(min(DEFAULT_EDGE_GUARD_HZ, 0.02 * band_bw) / df)))
    min_distance = max(1, int(round(0.1e6 / df)))
    smooth_sigma = 2.0

    peaks = np.array([], dtype=int)
    supports: List[Tuple[int, int]] = []

    # Deux passes : la seconde utilise le plancher raffiné.
    n_passes = 2 if refine else 1
    for pass_index in range(n_passes):
        statistic = psd_db - floor
        smooth_stat = gaussian_filter1d(statistic, sigma=smooth_sigma, mode="nearest")

        peaks, _ = find_peaks(
            smooth_stat,
            height=threshold_db,
            prominence=prominence_db,
            distance=min_distance,
        )

        supports = []
        for j, peak in enumerate(peaks):
            left_bound = (
                0
                if j == 0
                else int(peaks[j - 1] + np.argmin(smooth_stat[peaks[j - 1]: peak + 1]))
            )
            right_bound = (
                smooth_stat.size - 1
                if j == len(peaks) - 1
                else int(peak + np.argmin(smooth_stat[peak: peaks[j + 1] + 1]))
            )
            left_bound = max(left_bound, edge_guard)
            right_bound = min(right_bound, smooth_stat.size - 1 - edge_guard)

            level = max(float(smooth_stat[peak]) - edge_drop_db, edge_floor_db)
            lo, hi = _support_edges(smooth_stat, int(peak), left_bound, right_bound, level)
            supports.append((lo, hi))

        if refine and pass_index == 0 and supports:
            floor = refine_noise_floor(
                psd_db=psd_db,
                f=fb,
                df=df,
                valid=valid,
                floor=floor,
                supports=supports,
            )

    # Caractérisation finale.
    statistic = psd_db - floor
    smooth_stat = gaussian_filter1d(statistic, sigma=smooth_sigma, mode="nearest")
    floor_lin = 10.0 ** (floor / 10.0)

    carriers: List[Dict[str, Any]] = []
    for j, peak in enumerate(peaks):
        lo, hi = supports[j]
        bw = float(fb[hi] - fb[lo])
        if bw < min_bandwidth_hz:
            continue

        # Fréquence centrale : milieu du support détecté.
        fc = 0.5 * (fb[lo] + fb[hi])

        # SNR : puissance excédentaire / puissance de bruit sur le support.
        noise_power = float(np.sum(floor_lin[lo: hi + 1]))
        excess = float(np.sum(pb[lo: hi + 1] - floor_lin[lo: hi + 1]))
        if noise_power <= 0.0:
            continue
        snr_db = 10.0 * np.log10(max(excess / noise_power, EPS))

        peak_psd_db = float(np.max(psd_db[lo: hi + 1]))
        mean_noise_db = float(10.0 * np.log10(np.mean(floor_lin[lo: hi + 1])))
        cfar_margin_db = float(smooth_stat[peak] - threshold_db)

        carriers.append({
            "center_freq_hz": fc,
            "bandwidth_hz": bw,
            "occupied_band_hz": [float(fb[lo]), float(fb[hi])],
            "snr_db": float(snr_db),
            "peak_psd_db": peak_psd_db,
            "noise_psd_db": mean_noise_db,
            "cfar_margin_db": cfar_margin_db,
            "support_bins": int(hi - lo + 1),
        })

    # Tri par fréquence croissante et renumérotation.
    carriers.sort(key=lambda c: c["center_freq_hz"])
    for idx, carrier in enumerate(carriers):
        carrier["id"] = idx

    # Statistiques du plancher sur la zone valide.
    floor_valid = floor[valid]
    info = {
        "frequency_resolution_hz": df,
        "n_bins_in_band": int(fb.size),
        "n_valid_noise_bins": int(valid.sum()),
        "noise_guard_hz": float(noise_guard),
        "edge_guard_hz": float(edge_guard * df),
        "cfar": {
            "method": "OS-CFAR (filtre de percentile glissant)",
            "window_hz": float(cfar_window_hz),
            "percentile": float(cfar_percentile),
            "threshold_db": float(threshold_db),
            "prominence_db": float(prominence_db),
            "edge_drop_db": float(edge_drop_db),
            "edge_floor_db": float(edge_floor_db),
            "refinement": bool(refine),
        },
        "noise_floor": {
            "median_psd_db": float(np.median(floor_valid)),
            "min_psd_db": float(np.min(floor_valid)),
            "max_psd_db": float(np.max(floor_valid)),
            "ripple_pp_db": float(np.max(floor_valid) - np.min(floor_valid)),
        },
        "n_detected": len(carriers),
        # Séries utiles pour la figure (non sérialisées dans le JSON).
        "frequency_hz": fb,
        "psd_db": psd_db,
        "noise_floor_db": floor,
        "statistic_db": statistic,
        "smooth_statistic_db": smooth_stat,
        "peaks": peaks,
    }
    return carriers, info


# ---------------------------------------------------------------------------
# Sauvegarde et affichage
# ---------------------------------------------------------------------------

def _noise_floor_metadata(info: Dict[str, Any]) -> Dict[str, Any]:
    """Statistiques + courbe du plancher de bruit pour ``carriers.json``.

    La courbe est sous-échantillonnée à au plus 2048 points pour limiter la
    taille du JSON ; elle suit les ondulations lentes du plancher.
    """
    meta = dict(info.get("noise_floor", {}))
    f_nf = np.asarray(info.get("frequency_hz", []), dtype=float)
    level = np.asarray(info.get("noise_floor_db", []), dtype=float)
    if f_nf.size and f_nf.size == level.size:
        step = max(1, int(np.ceil(f_nf.size / 2048.0)))
        meta["frequency_hz"] = [float(v) for v in f_nf[::step]]
        meta["level_db"] = [float(v) for v in level[::step]]
        meta["n_points"] = int(len(meta["frequency_hz"]))
    return meta


def build_output(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    signal_path: str,
    params_path: str,
) -> Dict[str, Any]:
    """Construit le contenu sérialisable de ``carriers.json``."""
    transponder = params.get("transponder", {})
    return {
        "detector": "detect.py",
        "version": VERSION,
        "source": {
            "signal_file": os.path.basename(signal_path),
            "params_file": os.path.basename(params_path),
            "format": "int16_le_interleaved_iq",
            "sample_rate_hz": float(params.get("sample_rate_hz", 0.0)),
            "transponder_bandwidth_hz": float(transponder.get("bandwidth_hz", 0.0)),
            "duration_s": params.get("duration_s"),
            "n_samples": params.get("n_samples"),
            "scale": float(
                params.get("output", {}).get(
                    "scale", params.get("output", {}).get("full_scale", 32767.0)
                )
            ),
            "full_scale": float(
                params.get("output", {}).get("full_scale", 32767.0)
            ),
        },
        "spectrum": {
            "method": "Welch",
            "window": psd_meta["window"],
            "nperseg": psd_meta["nperseg"],
            "noverlap": psd_meta["noverlap"],
            "n_segments": psd_meta["n_segments"],
            "frequency_resolution_hz": psd_meta["frequency_resolution_hz"],
            "n_bins_in_band": info["n_bins_in_band"],
        },
        "detection": info["cfar"],
        "noise_floor": _noise_floor_metadata(info),
        "n_carriers": len(carriers),
        "carriers": carriers,
    }


def save_carriers(
    output_path: str,
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    signal_path: str,
    params_path: str,
) -> Dict[str, Any]:
    """Écrit ``carriers.json`` et retourne son contenu."""
    payload = build_output(
        carriers=carriers,
        info=info,
        params=params,
        psd_meta=psd_meta,
        signal_path=signal_path,
        params_path=params_path,
    )
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return payload


def plot_detection(
    info: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    params: Dict[str, Any],
    output_png: str,
    show: bool = True,
) -> None:
    """Trace la PSD, le plancher de bruit et les porteuses détectées."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    f_mhz = info["frequency_hz"] / 1e6
    psd_db = info["psd_db"]
    floor_db = info["noise_floor_db"]
    stat_db = info["statistic_db"]
    smooth_stat = info["smooth_statistic_db"]
    threshold = info["cfar"]["threshold_db"]
    band_bw_mhz = float(params["transponder"]["bandwidth_hz"]) / 1e6

    fig = plt.figure(figsize=(17.0, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.10)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # --- Panneau supérieur : PSD et porteuses -------------------------------
    ax1.plot(f_mhz, psd_db, color="#5b7db1", lw=0.8, label="PSD Welch")
    ax1.plot(f_mhz, floor_db, color="#d97706", lw=1.4, ls="--",
             label="Plancher de bruit (OS-CFAR)")

    colors = plt.get_cmap("tab20")
    handles: List[Patch] = []
    y_lo = float(np.percentile(psd_db, 1.0) - 6.0)
    y_hi = float(np.max(psd_db) + 7.0)
    for carrier in carriers:
        k = int(carrier["id"])
        color = colors(k % 20)
        lo, hi = carrier["occupied_band_hz"]
        lo_mhz, hi_mhz = lo / 1e6, hi / 1e6
        fc_mhz = carrier["center_freq_hz"] / 1e6
        bw_mhz = carrier["bandwidth_hz"] / 1e6
        snr = carrier["snr_db"]

        ax1.axvspan(lo_mhz, hi_mhz, color=color, alpha=0.16, lw=0)
        ax1.axvline(fc_mhz, color=color, lw=1.0, alpha=0.9)

        peak_idx = np.argmin(np.abs(info["frequency_hz"] - carrier["center_freq_hz"]))
        y_text = min(float(psd_db[peak_idx]) + 1.8 + (k % 2) * 1.8, y_hi - 1.0)
        ax1.annotate(
            f"#{k}",
            xy=(fc_mhz, y_text),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=color,
        )
        handles.append(
            Patch(
                facecolor=color,
                alpha=0.35,
                edgecolor=color,
                label=(
                    f"#{k}  fc={fc_mhz:8.3f} MHz  B={bw_mhz:6.3f} MHz  "
                    f"SNR={snr:5.2f} dB"
                ),
            )
        )

    ax1.axvline(-band_bw_mhz / 2.0, color="k", lw=0.8, ls=":")
    ax1.axvline(band_bw_mhz / 2.0, color="k", lw=0.8, ls=":")
    ax1.set_xlim(-band_bw_mhz / 2.0 * 1.02, band_bw_mhz / 2.0 * 1.02)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_ylabel("Densité spectrale (dB/Hz)")
    ax1.set_title(
        f"Détection CFAR des porteuses — {len(carriers)} porteuse(s) détectée(s)",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelbottom=False)

    # Légende à droite, avec une entrée par porteuse.
    legend1 = ax1.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        fontsize=7.6,
        framealpha=0.92,
        title="Porteuses détectées",
        title_fontsize=8.5,
    )
    ax1.add_artist(legend1)
    line_handles = [
        plt.Line2D([], [], color="#5b7db1", lw=0.8, label="PSD Welch"),
        plt.Line2D([], [], color="#d97706", lw=1.4, ls="--", label="Plancher CFAR"),
    ]
    ax1.legend(handles=line_handles, loc="lower left", fontsize=8, framealpha=0.9)

    # --- Panneau inférieur : statistique CFAR -------------------------------
    ax2.plot(f_mhz, stat_db, color="#9ca3af", lw=0.7, label="D = PSD − plancher")
    ax2.plot(f_mhz, smooth_stat, color="#1d4ed8", lw=1.0, label="D lissée")
    ax2.axhline(threshold, color="#dc2626", lw=1.2, ls="--",
                label=f"Seuil CFAR = {threshold:.2f} dB")
    if info["peaks"].size:
        peak_f = info["frequency_hz"][info["peaks"]] / 1e6
        ax2.plot(peak_f, smooth_stat[info["peaks"]], "v", color="#111827",
                 ms=5, label="Pics détectés")
    ax2.set_xlabel("Fréquence (MHz)")
    ax2.set_ylabel("Statistique CFAR D (dB)")
    ax2.set_xlim(-band_bw_mhz / 2.0 * 1.02, band_bw_mhz / 2.0 * 1.02)
    ax2.set_ylim(
        min(-2.0, float(np.percentile(stat_db, 1.0)) - 1.0),
        max(threshold + 2.0, float(np.max(smooth_stat)) + 2.0),
    )
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.subplots_adjust(left=0.065, right=0.73, top=0.94, bottom=0.075)
    fig.savefig(output_png, dpi=150)
    print(f"[figure] Spectre de détection enregistré dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:  # environnement graphique indisponible
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


def print_summary(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    output_path: str,
    plot_path: str,
) -> None:
    """Affiche un tableau récapitulatif des porteuses détectées."""
    fs = float(params.get("sample_rate_hz", 0.0))
    band_bw = float(params["transponder"]["bandwidth_hz"])
    print()
    print("Détection CFAR terminée")
    print(f"  Fs                  : {fs/1e6:10.3f} MHz")
    print(f"  Bande transpondeur  : {band_bw/1e6:10.3f} MHz")
    print(
        f"  Résolution PSD      : {psd_meta['frequency_resolution_hz']/1e3:10.3f} kHz "
        f"(nperseg={psd_meta['nperseg']}, {psd_meta['n_segments']} moyennes)"
    )
    nf = info["noise_floor"]
    print(
        f"  Plancher de bruit   : {nf['median_psd_db']:10.2f} dB/Hz "
        f"(ondulation estimée {nf['ripple_pp_db']:.2f} dB crête-à-crête)"
    )
    print(
        f"  Seuil CFAR          : {info['cfar']['threshold_db']:10.2f} dB "
        f"(OS-CFAR, percentile {info['cfar']['percentile']:.0f} %, "
        f"fenêtre {info['cfar']['window_hz']/1e6:.1f} MHz)"
    )
    print(f"  Porteuses détectées : {len(carriers):10d}")
    print()
    if carriers:
        print(
            "  #    Fc (MHz)   B (MHz)   SNR (dB)   Support (MHz)          "
            "Marge CFAR (dB)"
        )
        print("-" * 82)
        for carrier in carriers:
            lo, hi = carrier["occupied_band_hz"]
            print(
                f"{carrier['id']:3d} "
                f"{carrier['center_freq_hz']/1e6:10.4f} "
                f"{carrier['bandwidth_hz']/1e6:9.4f} "
                f"{carrier['snr_db']:10.2f}   "
                f"[{lo/1e6:8.4f}, {hi/1e6:8.4f}] "
                f"{carrier['cfar_margin_db']:12.2f}"
            )
    else:
        print("  Aucune porteuse détectée.")
    print()
    print(f"Fichiers générés : {output_path}, {plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Détection CFAR des porteuses d'un signal de transpondeur "
            "satellite (signal.bin + signal_params.json)."
        )
    )
    parser.add_argument("--signal", default=DEFAULT_SIGNAL,
                        help=f"Fichier I/Q int16 entrelacé (défaut : {DEFAULT_SIGNAL})")
    parser.add_argument("--params", default=DEFAULT_PARAMS,
                        help=f"Fichier JSON des paramètres (défaut : {DEFAULT_PARAMS})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Fichier JSON de sortie (défaut : {DEFAULT_OUTPUT})")
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure de sortie (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--nperseg", type=int, default=None,
                        help="Longueur de segment Welch (défaut : automatique ~6 kHz)")
    parser.add_argument("--threshold-db", type=float, default=DEFAULT_THRESHOLD_DB,
                        help=f"Seuil CFAR en dB (défaut : {DEFAULT_THRESHOLD_DB})")
    parser.add_argument("--cfar-percentile", type=float,
                        default=DEFAULT_CFAR_PERCENTILE,
                        help=f"Percentile OS-CFAR (défaut : {DEFAULT_CFAR_PERCENTILE})")
    parser.add_argument("--cfar-window-mhz", type=float, default=None,
                        help="Fenêtre CFAR en MHz (défaut : min(8, 0.35*BW))")
    parser.add_argument("--prominence-db", type=float, default=DEFAULT_PROMINENCE_DB,
                        help=f"Proéminence minimale des pics (défaut : {DEFAULT_PROMINENCE_DB})")
    parser.add_argument("--edge-drop-db", type=float, default=DEFAULT_EDGE_DROP_DB,
                        help=f"Descente sous le pic pour les bords (défaut : {DEFAULT_EDGE_DROP_DB})")
    parser.add_argument("--edge-floor-db", type=float, default=DEFAULT_EDGE_FLOOR_DB,
                        help=f"Niveau minimal des bords (défaut : {DEFAULT_EDGE_FLOOR_DB})")
    parser.add_argument("--no-refine", action="store_true",
                        help="Désactive le raffinement du plancher de bruit")
    parser.add_argument("--no-show", action="store_true",
                        help="N'affiche pas la figure (mode sans écran)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        x, params = load_signal(args.signal, args.params)
        f, psd, psd_meta = compute_psd(x, float(params["sample_rate_hz"]), args.nperseg)

        cfar_window = (
            None if args.cfar_window_mhz is None
            else float(args.cfar_window_mhz) * 1e6
        )
        carriers, info = detect_carriers(
            f,
            psd,
            params,
            threshold_db=args.threshold_db,
            cfar_percentile=args.cfar_percentile,
            cfar_window_hz=cfar_window,
            prominence_db=args.prominence_db,
            edge_drop_db=args.edge_drop_db,
            edge_floor_db=args.edge_floor_db,
            refine=not args.no_refine,
        )

        save_carriers(
            output_path=args.output,
            carriers=carriers,
            info=info,
            params=params,
            psd_meta=psd_meta,
            signal_path=args.signal,
            params_path=args.params,
        )
        plot_detection(
            info=info,
            carriers=carriers,
            params=params,
            output_png=args.plot,
            show=not args.no_show,
        )
        print_summary(
            carriers=carriers,
            info=info,
            params=params,
            psd_meta=psd_meta,
            output_path=args.output,
            plot_path=args.plot,
        )
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
