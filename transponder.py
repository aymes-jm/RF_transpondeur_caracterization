#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transponder.py
==============

Simulation du contenu d'un transpondeur satellite de télécommunication.

Le script génère un signal complexe (I/Q) composé de plusieurs porteuses
indépendantes, chacune étant :

  * modulée en QPSK, OQPSK, 8PSK, 16QAM, 16APSK ou 32APSK ;
  * mise en forme par un filtre en racine de cosinus surélevé (SRRC) ;
    pour OQPSK, la voie Q est retardée d'un demi-symbole ;
  * placée à une fréquence centrale telle que les supports fréquentiels
    des porteuses soient disjoints ;
  * affectée d'un SNR tiré entre un minimum propre à la modulation
    (2 dB pour QPSK/OQPSK, 6 dB pour 8PSK, 10 dB pour 16APSK,
    12 dB pour 16QAM, 15 dB pour 32APSK) et ce minimum + 5 dB.
    Les plages sont donc 2–7, 6–11, 10–15, 12–17 et 15–20 dB.

Le plancher de bruit du transpondeur peut présenter de 1 à 4 ondulations
d'amplitude totale comprise entre 0,5 et 3 dB crête-à-crête.

Sorties
-------
  * signal.bin          : données I/Q entrelacées, entiers signés 16 bits
                          little-endian (I0, Q0, I1, Q1, ...) ;
  * signal_params.json  : paramètres complets de la simulation ;
  * spectrum.png        : spectre moyenné du signal généré (également affiché).

Exemple
-------
    python3 transponder.py --duration 0.1 --seed 0

Le module peut aussi être importé :

    from transponder import simulate_transponder
    x, params, iq = simulate_transponder(duration=0.05, seed=42)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly, upfirdn, welch

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_DURATION = 0.1          # s
DEFAULT_FS = 50.0e6             # Hz (marge de garde autour des 40 MHz)
DEFAULT_BANDWIDTH = 40.0e6      # Hz
MIN_CARRIERS = 3
MAX_CARRIERS = 20
MIN_CARRIER_BW = 0.1e6          # Hz
MAX_CARRIER_BW = 5.0e6          # Hz
# SNR minimal dépendant de la modulation : les constellations d'ordre
# élevé ne sont pas exploitables aux mêmes niveaux de bruit que QPSK.
MIN_SNR_DB_BY_MODULATION = {
    "QPSK": 2.0,
    "OQPSK": 2.0,
    "8PSK": 6.0,
    "16APSK": 10.0,
    "16QAM": 12.0,
    "32APSK": 15.0,
}
MIN_SNR_DB = min(MIN_SNR_DB_BY_MODULATION.values())
# La plage de SNR est [SNR_min, SNR_min + SNR_SPAN_DB] pour chaque modulation.
SNR_SPAN_DB = 5.0
MAX_SNR_DB = max(MIN_SNR_DB_BY_MODULATION.values()) + SNR_SPAN_DB
ROLLOFFS = (0.05, 0.10, 0.15, 0.20, 0.25)
MODULATIONS = ("QPSK", "OQPSK", "8PSK", "16QAM", "16APSK", "32APSK")

# Suréchantillonnage utilisé pour la génération des porteuses avant
# rééchantillonnage vers la fréquence d'échantillonnage finale.
GEN_SPS = 16
SRRC_SPAN = 64                  # en symboles

# PSD de bruit arbitraire. Le signal est normalisé en sortie ; seule la
# valeur relative du bruit et des porteuses importe.
NOISE_PSD = 1.0

EPS = 1e-30


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def db_to_lin(db: float) -> float:
    """Conversion dB -> puissance linéaire."""
    return 10.0 ** (db / 10.0)


def constellation_points(modulation: str) -> np.ndarray:
    """Retourne les points de la constellation, normalisés à une puissance
    moyenne unitaire.

    Modulations disponibles : QPSK, OQPSK, 8PSK, 16QAM, 16APSK, 32APSK.
    OQPSK utilise la constellation QPSK ; le décalage d'un demi-symbole
    entre I et Q est appliqué lors de la mise en forme.
    """
    modulation = modulation.upper().replace("-", "")

    if modulation == "QPSK":
        return np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j],
                        dtype=np.complex128) / np.sqrt(2.0)

    if modulation == "OQPSK":
        # Même constellation que QPSK ; le décalage I/Q est temporel.
        return constellation_points("QPSK")

    if modulation == "8PSK":
        return np.exp(1j * 2.0 * np.pi * np.arange(8) / 8.0)

    if modulation == "16QAM":
        # 16-QAM carré, niveaux I/Q {-3,-1,+1,+3}/sqrt(10), puissance
        # moyenne unitaire.  Ordre : I décroissant, puis Q décroissant.
        levels = np.array([3.0, 1.0, -1.0, -3.0]) / np.sqrt(10.0)
        points = [complex(i, q) for i in levels for q in levels]
        return np.array(points, dtype=np.complex128)

    if modulation == "16APSK":
        # 16APSK du standard DVB-S2 : anneau intérieur de 4 points,
        # anneau extérieur de 12 points, rapport de rayons gamma = 2.57.
        gamma = 2.57
        r1 = np.sqrt(16.0 / (4.0 + 12.0 * gamma ** 2))
        r2 = gamma * r1
        inner = r1 * np.exp(1j * 2.0 * np.pi * np.arange(4) / 4.0)
        outer = r2 * np.exp(1j * (2.0 * np.pi * np.arange(12) / 12.0
                                  + np.pi / 12.0))
        return np.concatenate((inner, outer))

    if modulation == "32APSK":
        # 32APSK à 3 anneaux (4 + 12 + 16), rapports de rayons
        # gamma1 = 2.84 et gamma2 = 5.27 (valeurs de type DVB-S2).
        # Anneau intérieur : 4 points à 0°, 90°, 180°, 270°.
        # Anneau médian   : 12 points à 15° + 30°k.
        # Anneau extérieur: 16 points à 22.5°k.
        gamma1 = 2.84
        gamma2 = 5.27
        r1 = np.sqrt(
            32.0 / (4.0 + 12.0 * gamma1 ** 2 + 16.0 * gamma2 ** 2)
        )
        r2 = gamma1 * r1
        r3 = gamma2 * r1
        inner = r1 * np.exp(1j * 2.0 * np.pi * np.arange(4) / 4.0)
        middle = r2 * np.exp(
            1j * (2.0 * np.pi * np.arange(12) / 12.0 + np.pi / 12.0)
        )
        outer = r3 * np.exp(1j * 2.0 * np.pi * np.arange(16) / 16.0)
        return np.concatenate((inner, middle, outer))

    raise ValueError(f"Modulation inconnue : {modulation}")


def srrc_taps(sps: int, span: int, alpha: float) -> np.ndarray:
    """Filtre SRRC (Root Raised Cosine) normalisé à une énergie unitaire.

    Paramètres
    ----------
    sps : nombre d'échantillons par symbole.
    span : longueur du filtre en symboles (de part et d'autre).
    alpha : rolloff (0 < alpha <= 1).
    """
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("Le rolloff doit être compris entre 0 et 1.")

    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1, dtype=np.float64) / sps

    # Formule générale du SRRC.
    num = (np.sin(np.pi * t * (1.0 - alpha))
           + 4.0 * alpha * t * np.cos(np.pi * t * (1.0 + alpha)))
    den = np.pi * t * (1.0 - (4.0 * alpha * t) ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        h = num / den

    # t = 0
    h[np.abs(t) < 1e-12] = 1.0 - alpha + 4.0 * alpha / np.pi

    # Singularités t = +/- 1/(4 alpha)
    if alpha > 0.0:
        ts = 1.0 / (4.0 * alpha)
        limit = (alpha / np.sqrt(2.0)) * (
            (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
            + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
        )
        for s in (-ts, ts):
            idx = np.where(np.isclose(t, s, atol=1e-12, rtol=0.0))[0]
            if idx.size:
                h[idx] = limit

    h /= np.sqrt(np.sum(h * h))
    return h


def _fraction_ratio(ratio: float, max_denominator: int = 1000) -> Fraction:
    """Approxime un rapport réel par une fraction de petit dénominateur."""
    return Fraction(float(ratio)).limit_denominator(max_denominator)


# ---------------------------------------------------------------------------
# Allocation des porteuses dans la bande du transpondeur
# ---------------------------------------------------------------------------

def allocate_carriers(
    rng: np.random.Generator,
    n_carriers: int,
    band_bw: float = DEFAULT_BANDWIDTH,
    min_bw: float = MIN_CARRIER_BW,
    max_bw: float = MAX_CARRIER_BW,
    min_gap: float = 0.10e6,
    max_gap: float = 1.00e6,
    min_edge_guard: float = 0.50e6,
    max_attempts: int = 2000,
    modulations: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Tire aléatoirement des largeurs de bande et des espacements, puis
    place les porteuses de façon à ce que leurs supports soient disjoints.

    La largeur de bande d'une porteuse est sa bande occupée
    ``Rs * (1 + rolloff)``.  Les porteuses sont réparties sur toute la
    bande du transpondeur, avec une marge de garde aux bords et des
    espacements aléatoires entre leurs supports.

    ``modulations`` permet de restreindre le tirage à un sous-ensemble
    (par exemple ``("OQPSK",)`` pour un test).
    """
    if not (MIN_CARRIERS <= n_carriers <= MAX_CARRIERS):
        raise ValueError(
            f"Le nombre de porteuses doit être compris entre "
            f"{MIN_CARRIERS} et {MAX_CARRIERS}."
        )

    if modulations is None:
        allowed_modulations = tuple(MODULATIONS)
    else:
        allowed_modulations = tuple(str(m).upper() for m in modulations)
        if not allowed_modulations:
            raise ValueError("La liste des modulations est vide.")
        unknown = [m for m in allowed_modulations if m not in MODULATIONS]
        if unknown:
            raise ValueError(
                f"Modulations inconnues : {', '.join(unknown)}. "
                f"Disponibles : {', '.join(MODULATIONS)}."
            )

    log_min = np.log(min_bw)
    log_max = np.log(max_bw)

    bws: Optional[np.ndarray] = None
    gaps: Optional[np.ndarray] = None

    # On tire des largeurs log-uniformes pour couvrir aussi bien les
    # porteuses étroites que les larges.  On rejette les tirages dont
    # l'encombrement total dépasse la bande disponible.
    for _ in range(max_attempts):
        cand_bws = np.exp(rng.uniform(log_min, log_max, size=n_carriers))
        cand_gaps = rng.uniform(min_gap, max_gap, size=max(0, n_carriers - 1))
        total = float(cand_bws.sum() + cand_gaps.sum())
        if total <= band_bw - 2.0 * min_edge_guard:
            bws, gaps = cand_bws, cand_gaps
            break

    if bws is None:
        # Repli déterministe si les tirages ont échoué : on réduit les
        # largeurs pour tenir dans la bande.
        gaps = np.full(max(0, n_carriers - 1), min_gap)
        available = band_bw - 2.0 * min_edge_guard - gaps.sum()
        bws = np.full(n_carriers, np.clip(available / n_carriers,
                                          min_bw, max_bw))

    # Répartition de l'espace libre (marges de garde et espaces entre
    # porteuses) pour étaler les porteuses sur toute la bande.  Les
    # intervalles libres sont tirés aléatoirement, ce qui évite de
    # regrouper toutes les porteuses dans un même sous-ensemble de la bande.
    total = float(bws.sum() + gaps.sum())
    free = max(0.0, band_bw - total - 2.0 * min_edge_guard)
    n_free_slots = n_carriers + 1  # bord gauche, N-1 gaps, bord droit
    weights = rng.uniform(0.2, 1.0, size=n_free_slots)
    weights /= weights.sum()
    extra = free * weights

    left = -band_bw / 2.0 + min_edge_guard + float(extra[0])

    carriers: List[Dict[str, Any]] = []
    for i in range(n_carriers):
        bw = float(bws[i])
        center = left + bw / 2.0
        left += bw

        modulation = str(rng.choice(allowed_modulations))
        rolloff = float(rng.choice(ROLLOFFS))
        min_snr_db = float(MIN_SNR_DB_BY_MODULATION[modulation])
        max_snr_db = float(min_snr_db + SNR_SPAN_DB)
        snr_db = float(rng.uniform(min_snr_db, max_snr_db))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        carriers.append({
            "id": i,
            "center_freq_hz": center,
            "bandwidth_hz": bw,
            "occupied_band_hz": [center - bw / 2.0, center + bw / 2.0],
            "symbol_rate_hz": bw / (1.0 + rolloff),
            "rolloff": rolloff,
            "modulation": modulation,
            "snr_db": snr_db,
            "min_snr_db": min_snr_db,
            "max_snr_db": max_snr_db,
            "phase_rad": phase,
            "iq_offset_symbols": 0.5 if modulation == "OQPSK" else 0.0,
        })

        if i < len(gaps):
            # Espace de base + part de l'espace libre.
            left += float(gaps[i]) + float(extra[1 + i])

    return carriers


# ---------------------------------------------------------------------------
# Plancher de bruit ondulé
# ---------------------------------------------------------------------------

def design_noise_ripple(
    rng: np.random.Generator,
    band_bw: float = DEFAULT_BANDWIDTH,
) -> Dict[str, Any]:
    """Tire les paramètres du plancher de bruit ondulé.

    Le plancher comporte de 1 à 4 ondulations sinusoïdales.  L'amplitude
    totale crête-à-crête est tirée entre 0,5 et 3 dB.
    """
    n_undulations = int(rng.integers(1, 5))          # 1, 2, 3 ou 4
    cycles = rng.integers(1, 5, size=n_undulations)  # 1 à 4 ondulations
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_undulations)
    weights = rng.uniform(0.3, 1.0, size=n_undulations)
    weights /= weights.sum()
    ripple_pp_db = float(rng.uniform(0.5, 3.0))

    return {
        "n_undulations": n_undulations,
        "cycles": [int(c) for c in cycles],
        "phases_rad": [float(p) for p in phases],
        "weights": [float(w) for w in weights],
        "ripple_pp_db": ripple_pp_db,
        "bandwidth_hz": band_bw,
    }


def transponder_edge_taper(
    freqs: np.ndarray,
    band_bw: float,
    taper_hz: float = 0.20e6,
) -> np.ndarray:
    """Gabarit de bord de bande du transpondeur (transition en cosinus).

    Le gabarit vaut 1 dans la bande utile et rejoint 0 aux bords
    ±band_bw/2 sur une largeur ``taper_hz``.  Cette transition douce
    évite les rebonds spectraux d'un masque idéal.
    """
    a = np.abs(freqs)
    flat = max(0.0, band_bw / 2.0 - taper_hz)
    mask = np.zeros_like(a, dtype=np.float64)
    mask[a <= flat] = 1.0
    if taper_hz > 0.0:
        trans = (a > flat) & (a < band_bw / 2.0)
        mask[trans] = 0.5 * (
            1.0 + np.cos(np.pi * (a[trans] - flat) / taper_hz)
        )
    return mask


def noise_shape_from_ripple(
    freqs: np.ndarray,
    ripple: Dict[str, Any],
    band_bw: float = DEFAULT_BANDWIDTH,
    edge_taper_hz: float = 0.20e6,
) -> np.ndarray:
    """Construit le gabarit de PSD de bruit (sans unité) sur la grille FFT.

    Le gabarit vaut 0 hors de la bande du transpondeur et présente une
    transition douce aux bords.  Dans la bande utile, sa moyenne vaut 1,
    de sorte que la PSD moyenne vaut ``NOISE_PSD``.
    """
    in_band = np.abs(freqs) <= band_bw / 2.0
    shape = np.zeros_like(freqs, dtype=np.float64)

    if not np.any(in_band):
        return shape

    # Coordonnée normalisée 0..1 dans la bande.
    x = (freqs[in_band] + band_bw / 2.0) / band_bw

    base = np.zeros_like(x)
    for cycles, phase, weight in zip(
        ripple["cycles"], ripple["phases_rad"], ripple["weights"]
    ):
        base += weight * np.sin(2.0 * np.pi * cycles * x + phase)

    base -= base.mean()
    pp = float(base.max() - base.min())
    if pp > 0.0:
        base /= pp

    ripple_db = base * float(ripple["ripple_pp_db"])
    shape[in_band] = 10.0 ** (ripple_db / 10.0)

    # Moyenne unitaire dans la bande utile.
    mean_shape = float(shape[in_band].mean())
    if mean_shape > 0.0:
        shape[in_band] /= mean_shape

    # Transition douce aux bords du transpondeur.
    shape *= transponder_edge_taper(freqs, band_bw, edge_taper_hz)

    return shape


# ---------------------------------------------------------------------------
# Génération d'une porteuse
# ---------------------------------------------------------------------------

def generate_carrier(
    rng: np.random.Generator,
    symbol_rate: float,
    rolloff: float,
    modulation: str,
    fs: float,
    duration: float,
    phase: float = 0.0,
    sps_gen: int = GEN_SPS,
    span: int = SRRC_SPAN,
) -> Tuple[np.ndarray, float]:
    """Génère une porteuse complexe à bande de base, échantillonnée à ``fs``.

    Pour OQPSK, la voie Q est retardée d'un demi-symbole après la mise en
    forme SRRC.  Retourne le signal (de longueur ``round(duration * fs)``)
    et le rythme symbole effectif après rééchantillonnage.
    """
    if symbol_rate <= 0.0:
        raise ValueError("Le rythme symbole doit être positif.")

    h = srrc_taps(sps_gen, span, rolloff)
    points = constellation_points(modulation)

    # Marge de symboles pour absorber le régime transitoire du filtre.
    n_sym = int(np.ceil(duration * symbol_rate)) + 2 * span
    symbols = points[rng.integers(0, len(points), size=n_sym)]

    # Mise en forme à sps_gen échantillons/symbole.  Les voies I et Q sont
    # filtrées séparément pour pouvoir appliquer le décalage OQPSK.
    y_i = upfirdn(h, symbols.real, up=sps_gen)
    y_q = upfirdn(h, symbols.imag, up=sps_gen)

    if modulation.upper().replace("-", "") == "OQPSK":
        # OQPSK : la voie Q est retardée d'un demi-symbole.  À sps_gen=16,
        # le décalage vaut exactement 8 échantillons.
        offset = int(round(sps_gen / 2.0))
        if offset > 0:
            y_q = np.concatenate(
                (np.zeros(offset, dtype=np.float64), y_q)
            )[:y_q.size]

    y = y_i + 1j * y_q
    y = y[(len(h) - 1) // 2:]  # compensation du retard du filtre

    fs_gen = symbol_rate * sps_gen
    ratio = _fraction_ratio(fs / fs_gen)
    y = resample_poly(y, ratio.numerator, ratio.denominator)

    n_samples = int(round(duration * fs))
    if len(y) < n_samples:
        # Cas limite : complète avec des zéros (ne devrait pas arriver).
        y = np.pad(y, (0, n_samples - len(y)))
    start = (len(y) - n_samples) // 2
    y = y[start:start + n_samples]

    # Rythme symbole effectif dans la base de temps de sortie.
    rs_eff = (fs / sps_gen) * (ratio.denominator / ratio.numerator)

    if phase:
        y = y * np.exp(1j * phase)

    return y.astype(np.complex128, copy=False), float(rs_eff)


# ---------------------------------------------------------------------------
# Bruit
# ---------------------------------------------------------------------------

def generate_noise(
    rng: np.random.Generator,
    n_samples: int,
    fs: float,
    shape: np.ndarray,
    noise_psd: float = NOISE_PSD,
) -> np.ndarray:
    """Génère un bruit gaussien complexe dont la PSD suit ``shape``.

    ``shape`` est un gabarit sans unité défini sur la grille
    ``np.fft.fftfreq(n_samples, 1/fs)``.  La PSD résultante vaut
    ``noise_psd * shape`` (puissance/Hz).
    """
    # Bruit blanc complexe circulaire, E|G|^2 = 1.
    g = (rng.standard_normal(n_samples)
         + 1j * rng.standard_normal(n_samples)) / np.sqrt(2.0)

    # PSD discrète : puissance par bin = PSD * df, avec df = fs / N.
    # Le facteur N compense la normalisation 1/N de l'IFFT.
    amplitude = np.sqrt(n_samples * noise_psd * shape * fs)
    noise = np.fft.ifft(amplitude * g)
    return noise.astype(np.complex128, copy=False)


# ---------------------------------------------------------------------------
# Simulation complète
# ---------------------------------------------------------------------------

def simulate_transponder(
    duration: float = DEFAULT_DURATION,
    fs: float = DEFAULT_FS,
    band_bw: float = DEFAULT_BANDWIDTH,
    n_carriers: Optional[int] = None,
    seed: Optional[int] = None,
    modulations: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    """Simule le signal complexe du transpondeur.

    Retourne ``(signal, parametres, iq)`` où ``signal`` est le signal
    complexe en virgule flottante, ``parametres`` un dictionnaire
    sérialisable en JSON et ``iq`` le tableau int16 entrelacé I/Q prêt à
    être écrit dans ``signal.bin``.
    """
    if duration <= 0.0:
        raise ValueError("La durée doit être positive.")
    if fs <= band_bw:
        raise ValueError(
            "La fréquence d'échantillonnage doit être supérieure à la "
            "bande du transpondeur (marge de garde nécessaire)."
        )

    rng = np.random.default_rng(seed)
    t0 = time.time()

    if n_carriers is None:
        n_carriers = int(rng.integers(MIN_CARRIERS, MAX_CARRIERS + 1))
    if not (MIN_CARRIERS <= n_carriers <= MAX_CARRIERS):
        raise ValueError(
            f"Le nombre de porteuses doit être compris entre "
            f"{MIN_CARRIERS} et {MAX_CARRIERS}."
        )

    n_samples = int(round(duration * fs))
    freqs = np.fft.fftfreq(n_samples, d=1.0 / fs)

    # 1) Placement des porteuses.
    carriers = allocate_carriers(
        rng, n_carriers, band_bw=band_bw, modulations=modulations
    )

    # 2) Plancher de bruit ondulé.
    edge_taper_hz = 0.20e6
    ripple = design_noise_ripple(rng, band_bw=band_bw)
    shape = noise_shape_from_ripple(
        freqs, ripple, band_bw=band_bw, edge_taper_hz=edge_taper_hz
    )

    # 3) Bruit de fond.
    x = generate_noise(rng, n_samples, fs, shape, noise_psd=NOISE_PSD)

    # 4) Porteuses.
    n_index = np.arange(n_samples, dtype=np.float64)
    for c in carriers:
        bw = float(c["bandwidth_hz"])
        fc = float(c["center_freq_hz"])
        rs = float(c["symbol_rate_hz"])
        alpha = float(c["rolloff"])

        y, rs_eff = generate_carrier(
            rng=rng,
            symbol_rate=rs,
            rolloff=alpha,
            modulation=c["modulation"],
            fs=fs,
            duration=duration,
            phase=float(c["phase_rad"]),
        )

        # PSD locale de bruit dans la bande occupée de la porteuse.
        band_mask = np.abs(freqs - fc) <= bw / 2.0
        local_shape = float(shape[band_mask].mean()) if np.any(band_mask) else 1.0
        noise_power_in_band = NOISE_PSD * local_shape * bw
        target_power = db_to_lin(float(c["snr_db"])) * noise_power_in_band

        measured_power = float(np.mean(np.abs(y) ** 2))
        if measured_power <= 0.0:
            raise RuntimeError("Porteuse de puissance nulle.")
        y *= np.sqrt(target_power / measured_power)

        # Translation en fréquence.
        y *= np.exp(1j * 2.0 * np.pi * fc * n_index / fs)
        x += y

        # Paramètres effectifs (le rééchantillonnage introduit une erreur
        # relative négligeable, mais on la reporte dans le JSON).
        c["symbol_rate_requested_hz"] = rs
        c["symbol_rate_hz"] = rs_eff
        c["bandwidth_requested_hz"] = bw
        c["bandwidth_hz"] = rs_eff * (1.0 + alpha)
        c["occupied_band_hz"] = [fc - c["bandwidth_hz"] / 2.0,
                                 fc + c["bandwidth_hz"] / 2.0]
        c["power_lin"] = target_power
        c["noise_power_in_band_lin"] = noise_power_in_band
        c["local_noise_shape"] = local_shape

    # 5) Normalisation et quantification 16 bits.
    peak = float(max(np.max(np.abs(x.real)), np.max(np.abs(x.imag))))
    if peak <= 0.0:
        raise RuntimeError("Signal généré nul.")
    full_scale = 32767.0
    scale = 0.99 * full_scale / peak
    iq = np.empty(2 * n_samples, dtype="<i2")
    iq[0::2] = np.clip(np.rint(x.real * scale), -32768, 32767).astype(np.int16)
    iq[1::2] = np.clip(np.rint(x.imag * scale), -32768, 32767).astype(np.int16)

    # 6) Paramètres de simulation.
    params: Dict[str, Any] = {
        "generator": "transponder.py",
        "version": VERSION,
        "seed": seed,
        "duration_s": duration,
        "sample_rate_hz": fs,
        "n_samples": n_samples,
        "transponder": {
            "bandwidth_hz": band_bw,
            "band_start_hz": -band_bw / 2.0,
            "band_stop_hz": band_bw / 2.0,
            "edge_taper_hz": edge_taper_hz,
            "noise_floor": {
                "noise_psd": NOISE_PSD,
                "n_undulations": ripple["n_undulations"],
                "cycles": ripple["cycles"],
                "phases_rad": ripple["phases_rad"],
                "weights": ripple["weights"],
                "ripple_pp_db": ripple["ripple_pp_db"],
            },
        },
        "n_carriers": len(carriers),
        "allowed_modulations": (
            [str(m).upper() for m in modulations]
            if modulations is not None else list(MODULATIONS)
        ),
        "min_snr_db_by_modulation": dict(MIN_SNR_DB_BY_MODULATION),
        "max_snr_db_by_modulation": {
            m: float(v + SNR_SPAN_DB)
            for m, v in MIN_SNR_DB_BY_MODULATION.items()
        },
        "snr_span_db": float(SNR_SPAN_DB),
        "max_snr_db": float(MAX_SNR_DB),
        "carriers": carriers,
        "output": {
            "file": "signal.bin",
            "format": "int16_le",
            "interleaved_iq": True,
            "n_samples": n_samples,
            "n_bytes": int(iq.nbytes),
            "scale": scale,
            "full_scale": full_scale,
            "peak_abs": peak,
        },
        "generation": {
            "gen_sps": GEN_SPS,
            "srrc_span_symbols": SRRC_SPAN,
            "elapsed_s": float(time.time() - t0),
        },
    }

    return x, params, iq


# ---------------------------------------------------------------------------
# Écriture des fichiers
# ---------------------------------------------------------------------------

def _ensure_parent(path: str) -> None:
    """Crée le répertoire parent d'un fichier de sortie si nécessaire."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_iq_int16(path: str, iq: np.ndarray) -> None:
    """Écrit un tableau int16 little-endian entrelacé I/Q."""
    _ensure_parent(path)
    iq.astype("<i2", copy=False).tofile(path)


def save_json(path: str, params: Dict[str, Any]) -> None:
    """Écrit les paramètres de simulation au format JSON."""
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Affichage du spectre
# ---------------------------------------------------------------------------

def plot_averaged_spectrum(
    x: np.ndarray,
    fs: float,
    params: Dict[str, Any],
    output_png: str = "spectrum.png",
    nperseg: int = 8192,
    show: bool = True,
) -> None:
    """Calcule et affiche le spectre moyenné (Welch) du signal."""
    import matplotlib
    if not show or not os.environ.get("DISPLAY"):
        # Pas d'affichage interactif : on force un backend non graphique.
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nper = max(16, min(nperseg, len(x)))
    f, pxx = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nper,
        noverlap=nper // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    f = f[order]
    pxx = pxx[order]
    pdb = 10.0 * np.log10(pxx + EPS)

    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(f / 1e6, pdb, color="C0", linewidth=0.8,
            label="Spectre moyenné (Welch)")

    band_bw_mhz = params["transponder"]["bandwidth_hz"] / 1e6
    band = band_bw_mhz / 2.0
    ax.axvspan(-band, band, color="orange", alpha=0.06,
               label=f"Bande transpondeur ({band_bw_mhz:.0f} MHz)")

    for i, c in enumerate(params["carriers"]):
        fc = c["center_freq_hz"] / 1e6
        ax.axvline(fc, color="C1", linestyle="--", linewidth=0.6,
                   alpha=0.55,
                   label="Centres vrais des porteuses" if i == 0 else None)

    # Échelle verticale lisible : on encadre la dynamique dans la bande
    # du transpondeur, les fuites hors bande étant volontairement coupées.
    in_band = np.abs(f) <= params["transponder"]["bandwidth_hz"] / 2.0
    pdb_band = pdb[in_band] if np.any(in_band) else pdb
    lo = float(np.percentile(pdb_band, 2.0)) - 6.0
    hi = float(np.percentile(pdb_band, 99.9)) + 8.0
    ax.set_ylim(lo, hi)

    ax.set_xlim(-fs / 2e6, fs / 2e6)
    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("Densité spectrale de puissance (dB/Hz)")
    ax.set_title(
        f"Spectre moyenné du transpondeur simulé — "
        f"{params['n_carriers']} porteuses, "
        f"{params['duration_s'] * 1e3:.1f} ms"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()

    _ensure_parent(output_png)
    fig.savefig(output_png, dpi=150)
    print(f"[spectre] Figure sauvegardée dans {output_png}")
    if show:
        try:
            plt.show()
        except Exception as exc:  # environnement graphique indisponible
            print(f"[spectre] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Affichage récapitulatif
# ---------------------------------------------------------------------------

def print_summary(params: Dict[str, Any]) -> None:
    """Affiche un tableau récapitulatif des porteuses."""
    print()
    print("Transpondeur simulé")
    print("-------------------")
    print(f"  Durée            : {params['duration_s'] * 1e3:.3f} ms")
    print(f"  Fs               : {params['sample_rate_hz'] / 1e6:.3f} MHz")
    print(f"  Bande            : "
          f"{params['transponder']['bandwidth_hz'] / 1e6:.3f} MHz")
    print(f"  Échantillons     : {params['n_samples']}")
    print(f"  Nombre de porteuses : {params['n_carriers']}")
    print(f"  Ondulations bruit: "
          f"{params['transponder']['noise_floor']['n_undulations']} "
          f"({params['transponder']['noise_floor']['ripple_pp_db']:.2f} dB "
          f"crête-à-crête)")
    print()
    header = (f"{'#':>2}  {'Fc (MHz)':>10}  {'B (MHz)':>8}  "
              f"{'Rs (kBd)':>9}  {'rolloff':>7}  {'mod.':>7}  "
              f"{'SNR (dB)':>8}")
    print(header)
    print("-" * len(header))
    for c in params["carriers"]:
        print(f"{c['id']:>2}  {c['center_freq_hz'] / 1e6:>10.4f}  "
              f"{c['bandwidth_hz'] / 1e6:>8.4f}  "
              f"{c['symbol_rate_hz'] / 1e3:>9.3f}  "
              f"{c['rolloff']:>7.2f}  {c['modulation']:>7}  "
              f"{c['snr_db']:>8.2f}")
    print()


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulation d'un transpondeur satellite multi-porteuses."
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION,
        help=f"Durée du signal en secondes (défaut : {DEFAULT_DURATION})."
    )
    parser.add_argument(
        "--fs", type=float, default=DEFAULT_FS,
        help=f"Fréquence d'échantillonnage en Hz (défaut : {DEFAULT_FS:.0f})."
    )
    parser.add_argument(
        "--bandwidth", type=float, default=DEFAULT_BANDWIDTH,
        help=f"Bande du transpondeur en Hz (défaut : {DEFAULT_BANDWIDTH:.0f})."
    )
    parser.add_argument(
        "--carriers", type=int, default=None,
        help=f"Nombre de porteuses ({MIN_CARRIERS} à {MAX_CARRIERS}, "
             "défaut : aléatoire)."
    )
    parser.add_argument(
        "--modulations", type=str, default=None,
        help=(
            "Liste de modulations séparées par des virgules, parmi "
            f"{', '.join(MODULATIONS)} (défaut : toutes)."
        )
    )
    parser.add_argument(
        "--seed", type=int, default=1973,
        help="Graine du générateur aléatoire (défaut : 1973)."
    )
    parser.add_argument(
        "--output", type=str, default="signal.bin",
        help="Fichier de sortie I/Q (défaut : signal.bin)."
    )
    parser.add_argument(
        "--json", type=str, default="signal_params.json",
        help="Fichier JSON des paramètres (défaut : signal_params.json)."
    )
    parser.add_argument(
        "--spectrum", type=str, default="spectrum.png",
        help="Fichier PNG du spectre (défaut : spectrum.png)."
    )
    parser.add_argument(
        "--nperseg", type=int, default=8192,
        help="Longueur de segment pour le spectre moyenné (défaut : 8192)."
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Ne pas ouvrir de fenêtre d'affichage du spectre."
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    modulations = None
    if args.modulations:
        modulations = [
            m.strip().upper().replace("-", "")
            for m in args.modulations.split(",")
            if m.strip()
        ]
        if not modulations:
            print("[erreur] --modulations ne contient aucune modulation.",
                  file=sys.stderr)
            return 1

    print("[1/3] Simulation du transpondeur...")
    x, params, iq = simulate_transponder(
        duration=args.duration,
        fs=args.fs,
        band_bw=args.bandwidth,
        n_carriers=args.carriers,
        seed=args.seed,
        modulations=modulations,
    )

    print(f"[2/3] Écriture de {args.output} et {args.json}...")
    save_iq_int16(args.output, iq)
    params["output"]["file"] = args.output
    save_json(args.json, params)

    print("[3/3] Calcul du spectre moyenné...")
    plot_averaged_spectrum(
        x, args.fs, params,
        output_png=args.spectrum,
        nperseg=args.nperseg,
        show=not args.no_show,
    )

    print_summary(params)
    print(f"Fichiers générés : {args.output}, {args.json}, {args.spectrum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
