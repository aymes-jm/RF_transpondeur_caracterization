#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
demodulate.py
=============

Démodulation des porteuses canalises à partir des paramètres mesurés dans
``carriers.json``.

Pour chaque porteuse, le script :

  1. lit le canal IQ et les paramètres mesurés (``Rs``, rolloff,
     modulation, calage temporel, décalage fréquentiel grossier) ;
  2. corrige le décalage fréquentiel résiduel grossier ;
  3. suréchantillonne le canal, applique le filtre adapté SRRC et
     prélève les symboles aux instants donnés par la phase du pic
     cyclospectral de l'étape 4 ;
  4. mesure finement le décalage fréquentiel résiduel et la phase initiale
     de la porteuse par la méthode de la puissance M-ième :
        - QPSK        : M = 4 ;
        - 8PSK        : M = 8 ;
        - 16APSK      : M = 4, sur l'anneau intérieur (masque doux) ;
     le pic est interpolé paraboliquement, puis la phase est estimée après
     correction de fréquence.  Si la raie M-ième n'est pas assez proéminente
     (seuil 13 dB), le résidu fin est mis à zéro et le centre grossier de la
     PSD est conservé ; les champs ``cfo_reliable`` et ``cfo_fallback``
     l'indiquent ;
  5. corrige les symboles, prend la décision la plus proche et produit les
     bits selon le codage documenté ci-dessous ;
  6. enregistre les symboles complexes et les chaînes de bits.

Sorties
-------
Pour chaque porteuse ``id`` :

  * ``symbols/carrier_XX.iq``
        symboles complexes synchronisés.  Fichier **brut sans en-tête**,
        little-endian, **complex64** : pour chaque symbole, un **float32 I**
        suivi d'un **float32 Q**, soit **8 octets par symbole**.  La taille
        du fichier vaut donc ``8 * n_symbols`` octets.  Les symboles sont
        normalisés à une puissance moyenne unitaire ; le facteur d'échelle
        avant normalisation est conservé dans ``symbol_rms_before_norm``.
  * ``symbols/carrier_XX.bits.txt``
        une chaîne de bits par symbole, avec un en-tête précisant le
        codage, l'ordre des bits et les paramètres de démodulation ;
  * ``symbols/carrier_XX.bitstream.txt``
        le flux de bits concaténé (les retours à la ligne ne font pas
        partie des données).

Codages adoptés
---------------
* **QPSK** (2 bits/symbole), Gray sur les signes I/Q :
    00 -> (+1+j)/sqrt(2) ; 01 -> (+1-j)/sqrt(2) ;
    10 -> (-1+j)/sqrt(2) ; 11 -> (-1-j)/sqrt(2).
* **OQPSK** (2 bits/symbole) : même constellation et même table que QPSK ;
    la voie Q est décalée d'un demi-symbole à la génération.  Le
    démodulateur prélève I à l'instant symbole et Q à +T/2.  Comme une
    rotation de porteuse quelconque mélange les deux voies décalées, une
    première passe estime CFO et phase puis corrige le signal **continu**
    avant le prélèvement ; une seconde passe estime le résidu.  Un
    balayage du calage temporel sur une période symbole est ensuite
    effectué pour maximiser l'ouverture de la constellation.
* **8PSK** (3 bits/symbole), Gray autour du cercle :
    000 -> 0°, 001 -> 45°, 011 -> 90°, 010 -> 135°,
    110 -> 180°, 111 -> 225°, 101 -> 270°, 100 -> 315°.
* **16QAM** (4 bits/symbole), Gray sur chaque voie I et Q :
    niveaux I/Q {-3,-1,+1,+3}/sqrt(10) ; la table complète (16 codes)
    est fournie dans ``carriers.json`` et dans l'en-tête des bits.
* **16APSK** (4 bits/symbole), index binaire naturel 0..15 :
    - points 0..3  : anneau intérieur, angles 0°, 90°, 180°, 270° ;
    - points 4..15 : anneau extérieur, angles 15° + 30°k.
    Ce mapping est explicitement **non Gray**.
* **32APSK** (5 bits/symbole), index binaire naturel 0..31 :
    - points 0..3  : anneau intérieur, 4 points à 0°, 90°, 180°, 270° ;
    - points 4..15 : anneau médian, 12 points à 15° + 30°k ;
    - points 16..31: anneau extérieur, 16 points à 22.5°k.
    Ce mapping est également **non Gray** ; la table complète est dans
    ``carriers.json``.

L'ordre des bits est **MSB d'abord**. La phase absolue de la porteuse est
résolue à une symétrie près (pi/2 pour QPSK/OQPSK/16QAM/16APSK/32APSK,
pi/4 pour 8PSK), car le signal simulé ne contient pas de préambule connu.
Le démodulateur choisit la rotation qui aligne la phase moyenne de la
puissance M-ième sur la constellation de référence.

Exemple
-------
    python3 demodulate.py
    python3 demodulate.py --carriers carriers.json --outdir symbols
    python3 demodulate.py --no-plot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample, upfirdn
from scipy.signal.windows import hann

try:
    from transponder import constellation_points, srrc_taps
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "demodulate.py nécessite transponder.py (constellation_points, "
        "srrc_taps) dans le même répertoire."
    ) from exc

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_OUTDIR = "symbols"
DEFAULT_PLOT = "constellations.png"

DEFAULT_SPS = 8                 # échantillons par symbole pour le filtrage
DEFAULT_SPAN = 16               # demi-longueur du filtre SRRC en symboles
DEFAULT_CFO_SEARCH_KHZ = 25.0   # recherche du CFO résiduel après correction grossière
APSK_INNER_SIGMA = 0.50         # largeur du masque doux pour l'anneau intérieur 16APSK
APSK32_INNER_SIGMA = 0.35       # masque plus étroit pour l'anneau intérieur 32APSK
APSK_CFO_SEARCH_HZ = 5.0e3      # recherche CFO résiduel pour APSK (après correction grossière)
MIN_INNER_WEIGHT = 64.0

EPS = 1e-30

# Ordre M de la puissance utilisée pour retirer la modulation.
MODULATIONS = ("QPSK", "OQPSK", "8PSK", "16QAM", "16APSK", "32APSK")
MOD_ORDER = {
    "QPSK": 4,
    "OQPSK": 4,
    "8PSK": 8,
    "16QAM": 4,
    "16APSK": 4,
    "32APSK": 4,
}

# Tables de codage. L'indice de la table correspond à l'indice du point
# dans constellation_points(modulation).
QPSK_BITS = ("00", "01", "10", "11")
QPSK_MAPPING_NAME = "gray_iq_sign"

PSK8_BITS = ("000", "001", "011", "010", "110", "111", "101", "100")
PSK8_MAPPING_NAME = "gray_around_circle"

APSK16_BITS = tuple(format(i, "04b") for i in range(16))
APSK16_MAPPING_NAME = "natural_binary_index_non_gray"

# 16-QAM : Gray sur chaque voie, I puis Q ; l'ordre correspond à
# constellation_points("16QAM") (I décroissant, puis Q décroissant).
QAM16_BITS = (
    "1010", "1011", "1001", "1000",
    "1110", "1111", "1101", "1100",
    "0110", "0111", "0101", "0100",
    "0010", "0011", "0001", "0000",
)
QAM16_MAPPING_NAME = "gray_16qam"

APSK32_BITS = tuple(format(i, "05b") for i in range(32))
APSK32_MAPPING_NAME = "natural_binary_index_non_gray"

MAPPING_NAMES = {
    "QPSK": QPSK_MAPPING_NAME,
    "OQPSK": QPSK_MAPPING_NAME,
    "8PSK": PSK8_MAPPING_NAME,
    "16QAM": QAM16_MAPPING_NAME,
    "16APSK": APSK16_MAPPING_NAME,
    "32APSK": APSK32_MAPPING_NAME,
}
MAPPING_BITS = {
    "QPSK": QPSK_BITS,
    "OQPSK": QPSK_BITS,
    "8PSK": PSK8_BITS,
    "16QAM": QAM16_BITS,
    "16APSK": APSK16_BITS,
    "32APSK": APSK32_BITS,
}


# ---------------------------------------------------------------------------
# Lecture du JSON et du canal
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier carriers.json introuvable : {path}")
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


def _relpath_for_json(path: str, base_dir: str) -> str:
    """Chemin relatif portable pour le JSON."""
    try:
        rel = os.path.relpath(os.path.abspath(path), start=os.path.abspath(base_dir))
    except ValueError:
        rel = os.path.abspath(path)
    return rel.replace(os.sep, "/")


def read_channel(carrier: Dict[str, Any], base_dir: str) -> Tuple[np.ndarray, float]:
    """Lit le fichier IQ d'une porteuse et retourne ``(y, fs)``."""
    iq_path = _resolve_path(base_dir, carrier.get("iq_file"))
    if iq_path is None or not os.path.isfile(iq_path):
        raise FileNotFoundError(f"Fichier IQ introuvable : {iq_path}")

    iq = np.fromfile(iq_path, dtype="<i2")
    if iq.size == 0:
        raise ValueError(f"Fichier IQ vide : {iq_path}")
    if iq.size % 2:
        raise ValueError(f"Nombre impair de valeurs int16 dans {iq_path}.")

    scale = float(carrier.get("iq_scale", 32767.0))
    if scale <= 0.0:
        raise ValueError(f"iq_scale invalide pour la porteuse {carrier.get('id')}.")

    y = (iq[0::2].astype(np.float64)
         + 1j * iq[1::2].astype(np.float64)) / scale
    fs = float(carrier["iq_sample_rate_hz"])
    if fs <= 0.0:
        raise ValueError(f"iq_sample_rate_hz invalide pour la porteuse {carrier.get('id')}.")
    return y.astype(np.complex128, copy=False), fs


# ---------------------------------------------------------------------------
# Filtrage adapté et prélèvement des symboles
# ---------------------------------------------------------------------------

def matched_filter_signal(
    y: np.ndarray,
    fs: float,
    symbol_rate_hz: float,
    rolloff: float,
    sps: int = DEFAULT_SPS,
    span: int = DEFAULT_SPAN,
) -> Tuple[np.ndarray, float]:
    """Rééchantillonne le canal à ``sps`` échantillons/symbole et applique
    le filtre adapté SRRC.  Retourne ``(z, fs_up)``."""
    if symbol_rate_hz <= 0.0:
        raise ValueError("Rythme symbole invalide.")
    if not (0.0 <= rolloff <= 1.0):
        raise ValueError("Rolloff invalide.")

    n = int(y.size)
    n_up = int(round(n * sps * symbol_rate_hz / fs))
    if n_up < 64:
        raise ValueError("Canal trop court pour la démodulation.")
    y_up = resample(y, n_up)
    fs_up = fs * n_up / n

    h = srrc_taps(sps, span, rolloff)
    z = upfirdn(h, y_up)
    delay = (len(h) - 1) // 2
    z = z[delay:delay + len(y_up)]
    if z.size < 32:
        raise ValueError("Filtre adapté trop court.")
    return z, fs_up


def sample_symbols(
    z: np.ndarray,
    fs_up: float,
    symbol_rate_hz: float,
    timing_offset_s: float,
    modulation: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Prélève les symboles dans la sortie du filtre adapté.

    Pour OQPSK, la voie I est prélevée à l'instant symbole et la voie Q
    à ``+T/2``.  Retourne ``(symboles, indices, rms_avant_normalisation)``.
    """
    period = 1.0 / symbol_rate_hz
    n_symbols = int(np.floor((z.size / fs_up - timing_offset_s) / period)) - 1
    if n_symbols < 1:
        timing_offset_s = float(timing_offset_s % period)
        n_symbols = int(np.floor((z.size / fs_up - timing_offset_s) / period)) - 1
    if n_symbols < 1:
        raise ValueError("Aucun symbole complet dans le canal.")

    k = np.arange(n_symbols, dtype=np.float64)
    t = timing_offset_s + k * period
    pos = t * fs_up
    is_oqpsk = bool(modulation and modulation.upper().replace("-", "") == "OQPSK")

    # Interpolation linéaire (le signal est largement suréchantillonné).
    idx = np.arange(z.size, dtype=np.float64)
    if is_oqpsk:
        pos_q = pos + 0.5 * period * fs_up
        valid = (
            (pos >= 0.0)
            & (pos < z.size - 1)
            & (pos_q >= 0.0)
            & (pos_q < z.size - 1)
        )
        pos = pos[valid]
        pos_q = pos_q[valid]
        k = k[valid]
        if pos.size < 1:
            raise ValueError("Aucun symbole OQPSK valide.")
        symbols = (
            np.interp(pos, idx, z.real)
            + 1j * np.interp(pos_q, idx, z.imag)
        )
    else:
        valid = (pos >= 0.0) & (pos < z.size - 1)
        pos = pos[valid]
        k = k[valid]
        if pos.size < 1:
            raise ValueError("Aucun symbole valide après le calage temporel.")
        symbols = (
            np.interp(pos, idx, z.real)
            + 1j * np.interp(pos, idx, z.imag)
        )

    rms = float(np.sqrt(np.mean(np.abs(symbols) ** 2)) + EPS)
    symbols = symbols / rms
    return symbols, k, rms


def matched_filter_and_sample(
    y: np.ndarray,
    fs: float,
    symbol_rate_hz: float,
    rolloff: float,
    timing_offset_s: float,
    sps: int = DEFAULT_SPS,
    span: int = DEFAULT_SPAN,
    modulation: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Applique le filtre adapté SRRC et prélève les symboles synchronisés.

    Pour OQPSK, la voie I est prélevée à l'instant symbole et la voie Q
    à ``+T/2``, ce qui reconstruit les symboles QPSK équivalents.

    Retourne ``(symboles, indices_symboles, fs_up, rms_avant_normalisation)``.
    Les symboles sont normalisés à une puissance moyenne unitaire.
    """
    z, fs_up = matched_filter_signal(
        y, fs, symbol_rate_hz, rolloff, sps=sps, span=span
    )
    symbols, k, rms = sample_symbols(
        z, fs_up, symbol_rate_hz, timing_offset_s, modulation=modulation
    )
    return symbols, k, fs_up, rms


# ---------------------------------------------------------------------------
# Estimation fine du CFO et de la phase initiale
# ---------------------------------------------------------------------------

def _modulation_weights(symbols: np.ndarray, modulation: str) -> np.ndarray:
    """Poids des symboles pour l'estimation CFO/phase.

    Pour 16APSK, un masque doux privilégie l'anneau intérieur ; pour les
    modulations PSK, tous les symboles ont le même poids.
    """
    modulation = modulation.upper()
    if modulation in ("16APSK", "32APSK"):
        sigma = APSK_INNER_SIGMA if modulation == "16APSK" else APSK32_INNER_SIGMA
        weights = np.exp(-0.5 * (np.abs(symbols) / sigma) ** 2)
        if float(np.sum(weights)) < MIN_INNER_WEIGHT:
            weights = np.ones(symbols.size, dtype=np.float64)
        return weights
    return np.ones(symbols.size, dtype=np.float64)


def estimate_phase_for_cfo(
    symbols: np.ndarray,
    modulation: str,
    fine_cfo_hz: float,
    symbol_rate_hz: float,
) -> Tuple[float, float]:
    """Phase initiale et cohérence pour un CFO fin donné.

    Retourne ``(phase_rad, coherence)``.  La cohérence est le module de
    la moyenne de ``(s e^{-j2π f k/Rs})^M`` normalisé par la moyenne des
    modules ; elle vaut ~1 pour une estimation CFO cohérente.
    """
    modulation = modulation.upper()
    m_order = MOD_ORDER[modulation]
    points = constellation_points(modulation)
    const_phase = float(np.angle(np.mean(points ** m_order)))
    n = int(symbols.size)
    weights = _modulation_weights(symbols, modulation)

    k = np.arange(n, dtype=np.float64)
    symbols_c = symbols * np.exp(
        -1j * 2.0 * np.pi * fine_cfo_hz * k / symbol_rate_hz
    )
    u_c = (symbols_c ** m_order) * weights
    mean_u = np.sum(u_c) / max(float(np.sum(weights)), EPS)
    phase = float((np.angle(mean_u) - const_phase) / m_order)
    coherence = float(np.abs(np.sum(u_c)) / (np.sum(np.abs(u_c)) + EPS))
    return phase, coherence


def estimate_cfo_phase(
    symbols: np.ndarray,
    symbol_rate_hz: float,
    modulation: str,
    cfo_search_hz: float = DEFAULT_CFO_SEARCH_KHZ,
) -> Dict[str, Any]:
    """Estime le CFO résiduel et la phase initiale par puissance M-ième.

    Pour 16APSK, seuls les symboles de l'anneau intérieur sont utilisés
    pour renforcer la raie à ``4 f`` (les contributions de l'anneau
    extérieur s'annulent en moyenne, mais ajoutent du bruit).
    """
    modulation = modulation.upper()
    if modulation not in MOD_ORDER:
        raise ValueError(f"Modulation non supportée : {modulation}")

    m_order = MOD_ORDER[modulation]
    points = constellation_points(modulation)
    const_phase = float(np.angle(np.mean(points ** m_order)))

    n = int(symbols.size)
    if n < 16:
        raise ValueError("Pas assez de symboles pour estimer CFO et phase.")

    # Masque doux pour privilégier l'anneau intérieur du 16APSK.  Les
    # contributions de l'anneau extérieur s'annulent en moyenne sur le
    # 4e moment, mais elles ajoutent du bruit ; le masque doux améliore
    # fortement la raie à 4 f sans créer les artefacts d'un seuil dur.
    weights = _modulation_weights(symbols, modulation)

    # Ne pas retirer la moyenne : si le CFO résiduel est proche de zéro,
    # la raie est au voisinage de la fréquence nulle.  La retirer
    # supprimerait le signal utile et ferait choisir un pic parasite.
    u = (symbols ** m_order) * weights

    window = hann(n, sym=True)
    spectrum = np.fft.fftshift(np.fft.fft(u * window))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / symbol_rate_hz))
    df = symbol_rate_hz / n

    # La raie est à M * f_res.  Pour le 16APSK, le résidu après correction
    # grossière reste petit (quelques kHz) ; une recherche plus étroite
    # évite les pics parasites de la modulation.  Pour QPSK/8PSK, la raie
    # est nette et la recherche peut être plus large.
    if modulation == "16APSK":
        requested_search = min(float(cfo_search_hz), APSK_CFO_SEARCH_HZ)
    else:
        requested_search = float(cfo_search_hz)
    half_width = min(0.45 * symbol_rate_hz / m_order, requested_search)
    search = np.abs(freqs) <= m_order * half_width
    if int(search.sum()) < 3:
        raise ValueError("Bande de recherche CFO vide.")

    search_idx = np.where(search)[0]
    j = int(search_idx[np.argmax(np.abs(spectrum[search]))])

    a = float(np.abs(spectrum[j - 1]))
    b = float(np.abs(spectrum[j]))
    c = float(np.abs(spectrum[j + 1]))
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if abs(denom) > EPS else 0.0
    peak_freq = float(freqs[j] + delta * df)
    fine_cfo = peak_freq / m_order

    # Fond local pour la proéminence.
    keep = search_idx[(search_idx < j - 4) | (search_idx > j + 4)]
    if keep.size > 10:
        background = float(np.median(np.abs(spectrum[keep])))
    else:
        background = float(np.median(np.abs(spectrum[search])))
    prominence_db = float(20.0 * np.log10((b + EPS) / (background + EPS)))

    # Phase après correction du CFO fin, moyennée sur les symboles retenus.
    carrier_phase, coherence = estimate_phase_for_cfo(
        symbols, modulation, fine_cfo, symbol_rate_hz
    )
    # Un pic peu proéminent est souvent un artefact de la modulation.
    # On l'accepte s'il est proéminent, ou s'il est très proche du centre
    # grossier (résidu faible même si le pic est imparfait).  Sinon on
    # préfère le centre grossier de la PSD.
    cfo_reliable = bool(
        prominence_db >= 13.0
        or (prominence_db >= 10.0 and abs(fine_cfo) <= 500.0)
    )

    return {
        "m_order": int(m_order),
        "constellation_phase_rad": const_phase,
        "fine_cfo_hz": fine_cfo,
        "peak_frequency_hz": peak_freq,
        "prominence_db": prominence_db,
        "carrier_phase_rad": carrier_phase,
        "phase_modulus_rad": float(2.0 * np.pi / m_order),
        "cfo_search_half_width_hz": float(half_width),
        "n_used_inner": int(np.sum(weights > 0.5)) if modulation == "16APSK" else n,
        "cfo_coherence": coherence,
        "cfo_reliable": cfo_reliable,
    }


# ---------------------------------------------------------------------------
# Décisions et bits
# ---------------------------------------------------------------------------

def quick_evm_percent(
    symbols: np.ndarray,
    modulation: str,
    symbol_rate_hz: float,
) -> float:
    """EVM approximatif après correction d'une phase constante.

    Utilisé pour la recherche de calage temporel OQPSK ; il ne calcule pas
    les bits et n'estime que la phase (pas le CFO).
    """
    phase, _ = estimate_phase_for_cfo(
        symbols, modulation, 0.0, symbol_rate_hz
    )
    rotated = symbols * np.exp(-1j * phase)
    points = constellation_points(modulation)
    decisions = points[np.argmin(
        np.abs(rotated[:, None] - points[None, :]), axis=1
    )]
    return float(np.sqrt(np.mean(np.abs(rotated - decisions) ** 2)) * 100.0)


def demap_symbols(
    symbols: np.ndarray,
    modulation: str,
) -> Dict[str, Any]:
    """Prend les décisions et produit les chaînes de bits.

    Retourne aussi l'EVM et un SNR estimé à partir de l'EVM.
    """
    modulation = modulation.upper()
    if modulation not in MAPPING_BITS:
        raise ValueError(f"Modulation non supportée : {modulation}")

    points = constellation_points(modulation)
    bits_table = MAPPING_BITS[modulation]

    # Distance euclidienne aux points de la constellation.
    distances = np.abs(symbols[:, None] - points[None, :])
    decisions_idx = np.argmin(distances, axis=1)
    decisions = points[decisions_idx]
    bits = [bits_table[int(i)] for i in decisions_idx]

    signal_power = float(np.mean(np.abs(symbols) ** 2))
    error_power = float(np.mean(np.abs(symbols - decisions) ** 2))
    evm_percent = 100.0 * np.sqrt(error_power / max(signal_power, EPS))
    if evm_percent > 0.0:
        snr_est_db = float(20.0 * np.log10(100.0 / evm_percent))
    else:
        snr_est_db = float("inf")

    return {
        "decisions_idx": decisions_idx,
        "decisions": decisions,
        "bits": bits,
        "bitstream": "".join(bits),
        "evm_percent": evm_percent,
        "snr_est_db": snr_est_db,
    }


# ---------------------------------------------------------------------------
# Écriture des fichiers
# ---------------------------------------------------------------------------

def save_complex64(path: str, symbols: np.ndarray) -> None:
    """Écrit les symboles en complex64 little-endian (I,Q float32)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.asarray(symbols, dtype="<c8").tofile(path)


def _header_lines(
    carrier: Dict[str, Any],
    modulation: str,
    n_symbols: int,
    symbol_rate_hz: float,
    cfo_hz: float,
    phase_rad: float,
    evm_percent: float,
) -> List[str]:
    mapping_name = MAPPING_NAMES[modulation]
    bits_per_symbol = len(MAPPING_BITS[modulation][0])
    return [
        f"# demodulate.py v{VERSION}",
        f"# carrier_id={carrier.get('id')}",
        f"# modulation={modulation}",
        f"# bits_per_symbol={bits_per_symbol}",
        f"# mapping={mapping_name}",
        "# bit_order=MSB_first",
        f"# n_symbols={n_symbols}",
        f"# symbol_rate_hz={symbol_rate_hz:.6f}",
        f"# cfo_hz={cfo_hz:.6f}",
        f"# carrier_phase_rad={phase_rad:.9f}",
        f"# evm_percent={evm_percent:.4f}",
        "# symbol_iq_format=complex64_le, no header, I_float32_le then Q_float32_le, 8 bytes/symbol",
        "# bits.txt : une chaîne de bits par symbole.",
        "# bitstream : concaténation ; les retours à la ligne ne font pas",
        "# partie des données.",
        "# Les lignes commençant par '#' sont des métadonnées.",
    ]


def save_bits(
    path: str,
    bits: Sequence[str],
    header: Sequence[str],
) -> None:
    """Écrit une chaîne de bits par ligne, précédée de l'en-tête."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for line in header:
            fh.write(line + "\n")
        for bit_string in bits:
            fh.write(bit_string + "\n")


def save_bitstream(
    path: str,
    bitstream: str,
    header: Sequence[str],
    line_width: int = 120,
) -> None:
    """Écrit le flux de bits concaténé, avec en-tête."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for line in header:
            fh.write(line + "\n")
        for i in range(0, len(bitstream), line_width):
            fh.write(bitstream[i:i + line_width] + "\n")


# ---------------------------------------------------------------------------
# Démodulation d'une porteuse
# ---------------------------------------------------------------------------

def demodulate_carrier(
    carrier: Dict[str, Any],
    base_dir: str,
    outdir: str,
    sps: int = DEFAULT_SPS,
    span: int = DEFAULT_SPAN,
    cfo_search_hz: float = DEFAULT_CFO_SEARCH_KHZ,
) -> Dict[str, Any]:
    """Démodule une porteuse et écrit ses fichiers de symboles/bits."""
    for field in ("measured_symbol_rate_hz", "measured_rolloff", "measured_modulation"):
        if field not in carrier:
            raise ValueError(f"Champ {field} absent : exécuter analyze.py d'abord.")

    modulation = str(carrier["measured_modulation"]).upper()
    symbol_rate = float(carrier["measured_symbol_rate_hz"])
    rolloff = float(carrier["measured_rolloff"])
    timing_offset = float(carrier.get("symbol_timing_offset_s", 0.0) or 0.0)
    center_freq = float(carrier.get("center_freq_hz", 0.0))

    analysis = carrier.get("analysis", {})
    coarse_cfo = float(analysis.get("symbol_rate_center_offset_hz", 0.0) or 0.0)
    cfo_corrected = bool(analysis.get("cyclospectrum_cfo_corrected", False))

    # Si le Rs a déjà été affiné par une démodulation précédente, repartir
    # de la valeur d'analyse évite une dérive cumulative lors des relances.
    if (
        analysis.get("symbol_rate_refined_by_demod")
        and analysis.get("symbol_rate_before_demod_hz")
    ):
        symbol_rate = float(analysis["symbol_rate_before_demod_hz"])

    y, fs = read_channel(carrier, base_dir)

    # Correction grossière du CFO (centre à -3 dB de la PSD de l'étape 4).
    if abs(coarse_cfo) > EPS:
        n = np.arange(y.size, dtype=np.float64)
        y = y * np.exp(-1j * 2.0 * np.pi * coarse_cfo * n / fs)

    symbols, symbol_indices, fs_up, rms = matched_filter_and_sample(
        y=y,
        fs=fs,
        symbol_rate_hz=symbol_rate,
        rolloff=rolloff,
        timing_offset_s=timing_offset,
        sps=sps,
        span=span,
        modulation=modulation,
    )

    cfo_phase = estimate_cfo_phase(
        symbols=symbols,
        symbol_rate_hz=symbol_rate,
        modulation=modulation,
        cfo_search_hz=cfo_search_hz,
    )

    # OQPSK : une rotation de porteuse quelconque mélange les voies I et Q
    # qui sont décalées d'un demi-symbole.  On corrige donc la porteuse sur
    # le signal continu AVANT le prélèvement I/Q, puis on refait une passe
    # pour estimer le résidu.  Sans cela, le mélange I/Q introduit une ISI
    # que la rotation des symboles ne peut pas défaire.
    phase_first_pass = 0.0
    if modulation == "OQPSK":
        fine0 = float(cfo_phase["fine_cfo_hz"])
        phase0 = float(cfo_phase["carrier_phase_rad"])
        phase_first_pass = phase0
        phase_start0 = phase0 - 2.0 * np.pi * fine0 * timing_offset
        n_cont = np.arange(y.size, dtype=np.float64)
        y = y * np.exp(
            -1j * (2.0 * np.pi * fine0 * n_cont / fs + phase_start0)
        )
        coarse_cfo += fine0

        # Le calage fourni par l'analyse peut tomber entre les voies I et Q
        # (la raie I² est dédoublée par le résidu de porteuse).  Après
        # correction de phase, on recherche donc le meilleur instant
        # d'échantillonnage I/Q sur une période symbole.
        z, fs_up = matched_filter_signal(
            y, fs, symbol_rate, rolloff, sps=sps, span=span
        )
        tau0 = float(timing_offset)
        symbol_rate_analysis = float(symbol_rate)

        def _ev_at(rs: float, t0: float) -> float:
            try:
                s_try, _, _ = sample_symbols(
                    z, fs_up, rs, t0, modulation=modulation
                )
            except ValueError:
                return np.inf
            return quick_evm_percent(s_try, modulation, rs)

        def _best_timing(
            rs: float,
            center: float,
            coarse_n: int = 21,
            fine_n: int = 11,
        ) -> Tuple[float, float]:
            best_ev = np.inf
            best_dt = 0.0
            for dt in np.linspace(-0.5, 0.5, coarse_n):
                ev = _ev_at(rs, center + dt / rs)
                if ev < best_ev:
                    best_ev = ev
                    best_dt = float(dt)
            if fine_n > 1:
                for dt in np.linspace(best_dt - 0.05, best_dt + 0.05, fine_n):
                    ev = _ev_at(rs, center + dt / rs)
                    if ev < best_ev:
                        best_ev = ev
                        best_dt = float(dt)
            return best_ev, best_dt

        # Calage temporel : recherche grossière sur une période symbole,
        # puis raffinement local.  Si le cyclospectre corrigé du CFO n'a pas
        # pu être utilisé (raie I²/Q² faible), on affine aussi le Rs par
        # minimisation de l'EVM, ce qui reste peu coûteux sur un canal.
        symbol_rate_analysis = float(symbol_rate)
        ev_ref, _ = _best_timing(symbol_rate_analysis, tau0, coarse_n=21, fine_n=11)
        symbol_rate_refined = False
        if not cfo_corrected:
            scales = np.linspace(0.99, 1.01, 201)
            scale_evm = np.array([
                _best_timing(
                    symbol_rate_analysis * float(scale), tau0,
                    coarse_n=21, fine_n=11,
                )[0]
                for scale in scales
            ])
            i_best = int(np.nanargmin(scale_evm))
            if (
                np.isfinite(scale_evm[i_best])
                and scale_evm[i_best] < ev_ref - 2.0
            ):
                scale_best = float(scales[i_best])
                if 0 < i_best < scales.size - 1:
                    a = scale_evm[i_best - 1]
                    b = scale_evm[i_best]
                    c = scale_evm[i_best + 1]
                    den = a - 2.0 * b + c
                    if np.isfinite(den) and abs(den) > EPS:
                        delta = 0.5 * (a - c) / den
                        step = scales[1] - scales[0]
                        scale_best += float(np.clip(delta, -1.0, 1.0)) * step
                symbol_rate = float(symbol_rate_analysis * scale_best)
                symbol_rate_refined = True

        _, best_dt = _best_timing(symbol_rate, tau0, coarse_n=21, fine_n=21)
        timing_offset = float(tau0 + best_dt / symbol_rate)
        timing_refinement_symbols = float(best_dt)
        symbols, symbol_indices, rms = sample_symbols(
            z, fs_up, symbol_rate, timing_offset, modulation=modulation
        )
        cfo_phase = estimate_cfo_phase(
            symbols=symbols,
            symbol_rate_hz=symbol_rate,
            modulation=modulation,
            cfo_search_hz=cfo_search_hz,
        )
    else:
        timing_refinement_symbols = 0.0
        symbol_rate_refined = False
        symbol_rate_analysis = float(symbol_rate)

    if cfo_phase["cfo_reliable"]:
        fine_cfo = float(cfo_phase["fine_cfo_hz"])
        carrier_phase = float(cfo_phase["carrier_phase_rad"])
        cfo_coherence = float(cfo_phase["cfo_coherence"])
        cfo_fallback = False
    else:
        # Pic M-ième peu fiable : on conserve le centre grossier de la
        # PSD, qui est un bon estimateur du CFO après correction.  On
        # recalcule la phase pour ce CFO nul.
        fine_cfo = 0.0
        carrier_phase, cfo_coherence = estimate_phase_for_cfo(
            symbols, modulation, 0.0, symbol_rate
        )
        cfo_fallback = True

    # Correction finale des symboles.
    k = symbol_indices.astype(np.float64)
    symbols = symbols * np.exp(
        -1j * (2.0 * np.pi * fine_cfo * k / symbol_rate + carrier_phase)
    )

    demap = demap_symbols(symbols, modulation)

    total_cfo = coarse_cfo + fine_cfo
    measured_carrier_freq = center_freq + total_cfo
    # Phase totale au premier symbole (pré-rotation OQPSK incluse).
    phase_reported = float(carrier_phase + phase_first_pass)
    # Phase ramenée au début du canal (t = 0) : la correction fine est
    # référencée au premier symbole, situé à t = timing_offset.
    phase_start = phase_reported - 2.0 * np.pi * total_cfo * timing_offset
    phase_start = float((phase_start + np.pi) % (2.0 * np.pi) - np.pi)

    cid = int(carrier.get("id", 0))
    base_name = f"carrier_{cid:02d}"
    iq_path = os.path.join(outdir, f"{base_name}.iq")
    bits_path = os.path.join(outdir, f"{base_name}.bits.txt")
    bitstream_path = os.path.join(outdir, f"{base_name}.bitstream.txt")

    save_complex64(iq_path, symbols)

    header = _header_lines(
        carrier=carrier,
        modulation=modulation,
        n_symbols=symbols.size,
        symbol_rate_hz=symbol_rate,
        cfo_hz=total_cfo,
        phase_rad=phase_reported,
        evm_percent=demap["evm_percent"],
    )
    save_bits(bits_path, demap["bits"], header)
    save_bitstream(bitstream_path, demap["bitstream"], header)

    metadata = {
        "carrier_id": cid,
        "symbols_file": _relpath_for_json(iq_path, base_dir),
        "symbols_filename": f"{base_name}.iq",
        "symbols_format": "complex64_le",
        "symbols_layout": "I_float32_le,Q_float32_le",
        "symbols_bytes_per_symbol": 8,
        "symbols_header_bytes": 0,
        "symbols_power_normalization": "unit_average_power",
        "symbols_time_reference": (
            "t_k = timing_offset_s + k / symbol_rate_hz, "
            "k = 0..n_symbols-1"
        ),
        "bits_file": _relpath_for_json(bits_path, base_dir),
        "bitstream_file": _relpath_for_json(bitstream_path, base_dir),
        "n_symbols": int(symbols.size),
        "bits_per_symbol": int(len(MAPPING_BITS[modulation][0])),
        "mapping": MAPPING_NAMES[modulation],
        "bit_order": "MSB_first",
        "modulation": modulation,
        "symbol_rate_hz": symbol_rate,
        "symbol_rate_analysis_hz": float(symbol_rate_analysis),
        "symbol_rate_refined": bool(symbol_rate_refined),
        "sample_rate_hz": float(fs),
        "analysis_sample_rate_hz": float(fs_up),
        "rolloff": rolloff,
        "timing_offset_s": timing_offset,
        "timing_refinement_symbols": float(timing_refinement_symbols),
        "coarse_cfo_hz": coarse_cfo,
        "fine_cfo_hz": fine_cfo,
        "frequency_offset_hz": total_cfo,
        "measured_carrier_frequency_hz": measured_carrier_freq,
        "carrier_phase_rad": phase_reported,
        "carrier_phase_start_rad": phase_start,
        "phase_modulus_rad": cfo_phase["phase_modulus_rad"],
        "cfo_prominence_db": cfo_phase["prominence_db"],
        "cfo_coherence": cfo_coherence,
        "cfo_reliable": cfo_phase["cfo_reliable"],
        "cfo_fallback": cfo_fallback,
        "cfo_m_order": cfo_phase["m_order"],
        "cfo_search_half_width_hz": cfo_phase["cfo_search_half_width_hz"],
        "n_inner_symbols_used": cfo_phase["n_used_inner"],
        "evm_percent": demap["evm_percent"],
        "snr_est_db": demap["snr_est_db"],
        "symbol_rms_before_norm": rms,
        "first_symbol_index": int(symbol_indices[0]) if symbol_indices.size else 0,
        "last_symbol_index": int(symbol_indices[-1]) if symbol_indices.size else 0,
    }

    # Données pour la figure (sous-échantillon).
    max_plot = 5000
    step = max(1, int(np.ceil(symbols.size / max_plot)))
    plot_data = {
        "i": symbols[::step].real,
        "q": symbols[::step].imag,
        "decisions_i": demap["decisions"][::step].real,
        "decisions_q": demap["decisions"][::step].imag,
        "points_i": constellation_points(modulation).real,
        "points_q": constellation_points(modulation).imag,
        "modulation": modulation,
        "evm_percent": demap["evm_percent"],
        "frequency_offset_hz": total_cfo,
        "carrier_phase_rad": phase_reported,
    }

    return {"metadata": metadata, "plot": plot_data}


def demodulate_carriers(
    data: Dict[str, Any],
    base_dir: str,
    outdir: str,
    sps: int = DEFAULT_SPS,
    span: int = DEFAULT_SPAN,
    cfo_search_hz: float = DEFAULT_CFO_SEARCH_KHZ,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Démodule toutes les porteuses et enrichit leurs dictionnaires."""
    carriers = data.get("carriers", [])
    enriched: List[Dict[str, Any]] = []
    n_ok = 0
    n_failed = 0
    errors: List[Dict[str, Any]] = []

    for idx, carrier in enumerate(carriers):
        cid = int(carrier.get("id", idx))
        try:
            result = demodulate_carrier(
                carrier=carrier,
                base_dir=base_dir,
                outdir=outdir,
                sps=sps,
                span=span,
                cfo_search_hz=cfo_search_hz,
            )
            carrier_out = dict(carrier)
            carrier_out["demodulation"] = result["metadata"]
            carrier_out["_demod_plot"] = result["plot"]
            meta = result["metadata"]
            if meta.get("symbol_rate_refined"):
                carrier_out["measured_symbol_rate_hz"] = meta["symbol_rate_hz"]
                ana = dict(carrier_out.get("analysis", {}))
                ana["symbol_rate_hz"] = meta["symbol_rate_hz"]
                ana["symbol_rate_before_demod_hz"] = meta["symbol_rate_analysis_hz"]
                ana["symbol_rate_refined_by_demod"] = True
                carrier_out["analysis"] = ana
            carrier_out["symbol_timing_offset_s"] = meta["timing_offset_s"]
            n_ok += 1
            if progress:
                meta = result["metadata"]
                print(
                    f"  [#{cid:02d}] {meta['modulation']:7s}  "
                    f"Nsym={meta['n_symbols']:8d}  "
                    f"CFO={meta['frequency_offset_hz']:10.2f} Hz  "
                    f"phi={meta['carrier_phase_rad']:+7.3f} rad  "
                    f"EVM={meta['evm_percent']:5.1f}%"
                )
        except Exception as exc:
            n_failed += 1
            carrier_out = dict(carrier)
            carrier_out["demodulation_error"] = str(exc)
            errors.append({"id": cid, "error": str(exc)})
            if progress:
                print(f"  [#{cid:02d}] ÉCHEC : {exc}")
        enriched.append(carrier_out)

    mappings = {}
    for modulation in MODULATIONS:
        points = constellation_points(modulation)
        mappings[modulation] = {
            "bits_per_symbol": len(MAPPING_BITS[modulation][0]),
            "name": MAPPING_NAMES[modulation],
            "bit_order": "MSB_first",
            "bits": list(MAPPING_BITS[modulation]),
            "points": [[float(p.real), float(p.imag)] for p in points],
        }

    metadata = {
        "script": "demodulate.py",
        "version": VERSION,
        "method": (
            "correction CFO grossière + filtrage adapté SRRC + "
            "prélèvement au calage cyclospectral + CFO/phase par puissance "
            "M-ième (anneau intérieur pour 16APSK) + décision au plus proche"
        ),
        "symbols_format": "complex64_le",
        "symbols_format_details": {
            "dtype": "complex64",
            "endianness": "little",
            "layout": "I float32 then Q float32, one complex symbol per 8 bytes",
            "header_bytes": 0,
            "bytes_per_symbol": 8,
            "power_normalization": "unit average power",
            "n_symbols_field": "n_symbols",
            "symbol_rate_field": "symbol_rate_hz",
            "raw_rms_field": "symbol_rms_before_norm",
        },
        "bit_order": "MSB_first",
        "mappings": mappings,
        "parameters": {
            "sps": int(sps),
            "span": int(span),
            "cfo_search_khz": float(cfo_search_hz / 1e3),
            "apsk_cfo_search_khz": float(APSK_CFO_SEARCH_HZ / 1e3),
            "apsk_inner_sigma": APSK_INNER_SIGMA,
        },
        "n_carriers": len(carriers),
        "n_demodulated": n_ok,
        "n_failed": n_failed,
        "errors": errors,
    }
    return enriched, metadata


# ---------------------------------------------------------------------------
# Mise à jour du JSON
# ---------------------------------------------------------------------------

def update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> None:
    """Met à jour ``carriers.json`` de façon atomique."""
    clean = []
    for carrier in carriers:
        c = {k: v for k, v in carrier.items() if not k.startswith("_")}
        clean.append(c)

    data = dict(data)
    data["carriers"] = clean
    data["demodulation"] = metadata

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Figure des constellations
# ---------------------------------------------------------------------------

def plot_constellations(
    carriers: List[Dict[str, Any]],
    output_png: str,
    show: bool = False,
) -> None:
    """Trace les constellations démodulées et les points idéaux."""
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
        figsize=(4.2 * ncols, 3.0 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        r = carrier.get("_demod_plot")
        if r is None:
            ax.text(0.5, 0.5, "démodulation indisponible",
                    ha="center", va="center")
            ax.set_axis_off()
            continue

        ax.scatter(r["i"], r["q"], s=4, alpha=0.35, color="#2563eb",
                   label="symboles")
        ax.scatter(r["points_i"], r["points_q"], s=55, marker="x",
                   color="#dc2626", linewidths=1.5, label="constellation")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
        ax.set_xlabel("I", fontsize=7)
        ax.set_ylabel("Q", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.set_title(
            f"#{carrier.get('id')}  {r['modulation']}\n"
            f"EVM={r['evm_percent']:.1f}%  CFO={r['frequency_offset_hz']:.1f} Hz  "
            f"phi={r['carrier_phase_rad']:+.2f} rad",
            fontsize=8.5,
        )
        ax.legend(fontsize=6.5, loc="upper right")

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Constellations démodulées après correction de fréquence et de phase",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Constellations enregistrées dans {output_png}")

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
    outdir: str,
    plot_path: Optional[str],
) -> None:
    print()
    print("Démodulation terminée")
    print(f"  Porteuses traitées  : {metadata['n_carriers']:10d}")
    print(f"  Démodulées          : {metadata['n_demodulated']:10d}")
    print(f"  Échecs              : {metadata['n_failed']:10d}")
    print(f"  Répertoire symboles : {outdir}")
    print()
    if carriers:
        print(
            "  #    Modulation   Nsym      Rs (kBd)   CFO (Hz)   Phase (rad)   EVM (%)   SNR est. (dB)"
        )
        print("-" * 106)
        for carrier in carriers:
            if "demodulation_error" in carrier:
                print(f"{carrier.get('id', 0):3d}   ERREUR : {carrier['demodulation_error']}")
                continue
            meta = carrier.get("demodulation", {})
            print(
                f"{carrier.get('id', 0):3d} "
                f"{meta.get('modulation', '?'):>10s} "
                f"{meta.get('n_symbols', 0):8d}  "
                f"{meta.get('symbol_rate_hz', 0.0)/1e3:10.2f} "
                f"{meta.get('frequency_offset_hz', 0.0):10.2f} "
                f"{meta.get('carrier_phase_rad', 0.0):+12.3f} "
                f"{meta.get('evm_percent', 0.0):9.2f} "
                f"{meta.get('snr_est_db', 0.0):12.2f}"
            )
    else:
        print("  Aucune porteuse à démoduler.")
    print()
    print(f"  JSON mis à jour     : {carriers_path}")
    if plot_path:
        print(f"  Figure              : {plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Démodulation des porteuses : symboles synchronisés, décisions "
            "et chaînes de bits à partir des IQ canalises."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier carriers.json (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--outdir", default=None,
                        help=f"Répertoire de sortie (défaut : {DEFAULT_OUTDIR})")
    parser.add_argument("--sps", type=int, default=DEFAULT_SPS,
                        help=f"Échantillons par symbole pour le filtrage (défaut : {DEFAULT_SPS})")
    parser.add_argument("--span", type=int, default=DEFAULT_SPAN,
                        help=f"Demi-longueur du filtre SRRC (défaut : {DEFAULT_SPAN})")
    parser.add_argument("--cfo-search-khz", type=float, default=DEFAULT_CFO_SEARCH_KHZ,
                        help=f"Recherche CFO résiduel en kHz (défaut : {DEFAULT_CFO_SEARCH_KHZ})")
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure des constellations (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--no-plot", action="store_true",
                        help="Ne génère pas la figure")
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure")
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

        outdir = args.outdir
        if outdir is None:
            outdir = os.path.join(base_dir, DEFAULT_OUTDIR)
        elif not os.path.isabs(outdir):
            outdir = os.path.join(base_dir, outdir)
        os.makedirs(outdir, exist_ok=True)

        if not args.quiet:
            print(f"[demodulate] {len(data['carriers'])} porteuse(s) à démoduler")

        carriers, metadata = demodulate_carriers(
            data=data,
            base_dir=base_dir,
            outdir=outdir,
            sps=args.sps,
            span=args.span,
            cfo_search_hz=args.cfo_search_khz * 1e3,
            progress=not args.quiet,
        )

        update_carriers_json(carriers_path, data, carriers, metadata)

        plot_path = None
        if not args.no_plot:
            plot_path = args.plot
            if not os.path.isabs(plot_path):
                plot_path = os.path.join(base_dir, plot_path)
            try:
                plot_constellations(carriers, plot_path, show=args.show)
            except Exception as exc:
                print(f"[avertissement] Figure non générée : {exc}", file=sys.stderr)
                plot_path = None

        print_summary(carriers, metadata, carriers_path, outdir, plot_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
