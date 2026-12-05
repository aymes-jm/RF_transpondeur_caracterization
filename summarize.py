#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize.py
============

Vue d'ensemble du spectre du transpondeur et des caractéristiques mesurées
pour chaque porteuse détectée.

Le script :

  1. lit ``carriers.json`` ;
  2. reconstruit le spectre global à partir de ``signal.bin`` et
     ``signal_params.json`` (PSD de Welch) ;
  3. trace le spectre avec, pour chaque porteuse, son support fréquentiel
     coloré et une étiquette ``#id`` ; le plancher de bruit estimé par
     ``detect.py`` est superposé en **pointillés** (médiane et ondulation) ;
  4. ajoute une **vignette** par porteuse, de la même couleur que son
     support, contenant :
        - la fréquence centrale ;
        - le rythme symbole ;
        - le roll-off ;
        - la modulation ;
     et, si les symboles démodulés sont disponibles, une mini-constellation
     I/Q avec les points idéaux ;
  5. affiche la figure et l'enregistre dans ``summary.png``.

Exemple
-------
    python3 summarize.py
    python3 summarize.py --no-show
    python3 summarize.py --carriers carriers.json --output summary.png

Le module peut aussi être importé :

    from summarize import build_summary_figure
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch

try:
    from transponder import constellation_points
except Exception:  # pragma: no cover
    constellation_points = None  # type: ignore

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_OUTPUT = "summary.png"
DEFAULT_NPERSEG = 8192

MAX_THUMB_SYMBOLS = 1200
EPS = 1e-30


# ---------------------------------------------------------------------------
# Utilitaires de chemins et de lecture
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge le fichier ``carriers.json``."""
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


# ---------------------------------------------------------------------------
# Spectre global
# ---------------------------------------------------------------------------

def load_spectrum(
    data: Dict[str, Any],
    base_dir: str,
    signal_path: Optional[str] = None,
    params_path: Optional[str] = None,
    nperseg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, str, str]:
    """Reconstruit la PSD globale du transpondeur.

    Retourne ``(f_mhz, psd_db, fs, bandwidth_hz, signal_path, params_path)``.
    """
    source = data.get("source", {})
    if signal_path is None:
        signal_path = _resolve_path(
            base_dir, source.get("signal_file", "signal.bin")
        )
    else:
        signal_path = _resolve_path(base_dir, signal_path)

    if params_path is None:
        params_path = _resolve_path(
            base_dir, source.get("params_file", "signal_params.json")
        )
    else:
        params_path = _resolve_path(base_dir, params_path)

    if not signal_path or not os.path.isfile(signal_path):
        raise FileNotFoundError(f"Fichier signal introuvable : {signal_path}")
    if not params_path or not os.path.isfile(params_path):
        raise FileNotFoundError(f"Fichier de paramètres introuvable : {params_path}")

    with open(params_path, "r", encoding="utf-8") as fh:
        params = json.load(fh)

    fs = float(params["sample_rate_hz"])
    bandwidth = float(params["transponder"]["bandwidth_hz"])
    output = params.get("output", {})
    scale = float(output.get("scale", output.get("full_scale", 32767.0)))
    if scale <= 0.0:
        raise ValueError("Facteur d'échelle invalide dans signal_params.json.")

    iq = np.fromfile(signal_path, dtype="<i2")
    if iq.size == 0 or iq.size % 2:
        raise ValueError("Fichier signal vide ou nombre impair de valeurs int16.")
    x = (iq[0::2].astype(np.float64)
         + 1j * iq[1::2].astype(np.float64)) / scale

    if nperseg is None:
        nperseg = int(data.get("spectrum", {}).get("nperseg", DEFAULT_NPERSEG))
    nperseg = int(nperseg)
    nperseg = min(nperseg, x.size)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(256, nperseg)

    f, psd = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    f = f[order]
    psd = np.maximum(psd[order], EPS)

    in_band = np.abs(f) <= bandwidth / 2.0
    f_mhz = f[in_band] / 1e6
    psd_db = 10.0 * np.log10(psd[in_band])

    return f_mhz, psd_db, fs, bandwidth, signal_path, params_path


# ---------------------------------------------------------------------------
# Données des porteuses et mini-constellations
# ---------------------------------------------------------------------------

def _finite(value: Any) -> Optional[float]:
    """Retourne un float fini ou ``None``."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _fmt_freq(fc: Optional[float]) -> str:
    if fc is None:
        return "n/a"
    return f"{fc / 1e6:+9.4f} MHz"


def _fmt_rs(rs: Optional[float]) -> str:
    if rs is None or rs <= 0.0:
        return "n/a"
    if rs >= 1e6:
        return f"{rs / 1e6:8.3f} MBd"
    return f"{rs / 1e3:8.1f} kBd"


def _fmt_alpha(alpha: Optional[float]) -> str:
    if alpha is None:
        return "n/a"
    return f"{alpha:5.2f}"


def _get_constellation_points(
    modulation: Optional[str],
    demod_data: Dict[str, Any],
) -> np.ndarray:
    """Points idéaux depuis les mappings de carriers.json ou transponder."""
    if not modulation:
        return np.array([], dtype=np.complex128)
    mappings = demod_data.get("mappings", {})
    entry = mappings.get(modulation)
    if entry and entry.get("points"):
        return np.array(
            [complex(p[0], p[1]) for p in entry["points"]],
            dtype=np.complex128,
        )
    if constellation_points is not None:
        try:
            return constellation_points(modulation)
        except Exception:
            pass
    return np.array([], dtype=np.complex128)


def _load_symbol_thumbnail(
    carrier: Dict[str, Any],
    base_dir: str,
    max_symbols: int = MAX_THUMB_SYMBOLS,
) -> Optional[np.ndarray]:
    """Lit un sous-échantillon des symboles démodulés d'une porteuse."""
    demod = carrier.get("demodulation", {})
    path = demod.get("symbols_file")
    if not path:
        return None
    resolved = _resolve_path(base_dir, path)
    if not resolved or not os.path.isfile(resolved):
        return None
    z = np.fromfile(resolved, dtype="<c8")
    if z.size == 0:
        return None
    step = max(1, int(np.ceil(z.size / max_symbols)))
    return z[::step]


def _header_text_color(color: Tuple[float, float, float, float]) -> str:
    """Couleur de texte lisible sur un fond de couleur donnée."""
    r, g, b = color[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "black" if luminance > 0.58 else "white"


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _noise_floor_curve(
    data: Dict[str, Any],
    f_mhz: np.ndarray,
    psd_db: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Courbe du plancher de bruit estimé.

    Utilise la courbe sérialisée par ``detect.py`` si elle est présente.
    Sinon, la reconstitue par un filtre de percentile glissant (même
    principe que l'OS-CFAR) appliqué à la PSD affichée.
    """
    noise_floor = data.get("noise_floor", {}) or {}
    f_nf = noise_floor.get("frequency_hz")
    level = noise_floor.get("level_db")
    if f_nf and level and len(f_nf) == len(level) and len(f_nf) >= 2:
        return np.asarray(f_nf, dtype=float) / 1e6, np.asarray(level, dtype=float)

    if f_mhz.size < 8:
        return None, None
    try:
        from scipy.ndimage import percentile_filter
    except Exception:  # pragma: no cover
        return None, None

    detection = data.get("detection", {}) or {}
    window_hz = float(detection.get("window_hz", 8.0e6))
    percentile = float(detection.get("percentile", 20.0))
    df_mhz = float(np.median(np.diff(f_mhz)))
    size = max(3, int(round((window_hz / 1e6) / max(df_mhz, EPS))))
    if size % 2 == 0:
        size += 1
    if size >= psd_db.size:
        size = psd_db.size - 1 if psd_db.size % 2 == 0 else psd_db.size
    floor = percentile_filter(
        psd_db, percentile=percentile, size=max(3, size), mode="nearest"
    )
    return f_mhz, floor


def build_summary_figure(
    data: Dict[str, Any],
    base_dir: str,
    signal_path: Optional[str] = None,
    params_path: Optional[str] = None,
    nperseg: Optional[int] = None,
    show: bool = True,
):
    """Construit et retourne la figure matplotlib de synthèse.

    L'appelant est responsable de l'affichage et de la sauvegarde.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    carriers = list(data.get("carriers", []))
    carriers.sort(key=lambda c: float(c.get("center_freq_hz", 0.0)))

    f_mhz, psd_db, fs, bandwidth, signal_used, params_used = load_spectrum(
        data=data,
        base_dir=base_dir,
        signal_path=signal_path,
        params_path=params_path,
        nperseg=nperseg,
    )

    n = len(carriers)
    ncols_cards = min(n, 4 if n <= 12 else 5) if n > 0 else 1
    nrows_cards = int(np.ceil(n / ncols_cards)) if n > 0 else 1

    fig = plt.figure(figsize=(20.0, 13.0))
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[1.0, 1.28],
        hspace=0.10,
        left=0.055, right=0.985, top=0.905, bottom=0.025,
    )
    ax_spec = fig.add_subplot(gs[0])

    bw_mhz = bandwidth / 1e6
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(max(n, 1))]

    # --- Panneau spectre -------------------------------------------------
    ax_spec.plot(f_mhz, psd_db, color="#334155", lw=0.85, label="PSD Welch")
    ax_spec.set_xlim(-bw_mhz / 2.0 * 1.02, bw_mhz / 2.0 * 1.02)
    p_lo = float(np.percentile(psd_db, 1.0) - 5.0)
    p_hi = float(np.max(psd_db) + 7.0)
    ax_spec.set_ylim(p_lo, p_hi)

    # Courbe du plancher de bruit estimé (suit les ondulations du plancher).
    nf_f_mhz, nf_level_db = _noise_floor_curve(data, f_mhz, psd_db)

    ax_spec.set_xlabel("Fréquence (MHz)", fontsize=10)
    ax_spec.set_ylabel("Densité spectrale (dB/Hz)", fontsize=10)
    ax_spec.grid(alpha=0.25)
    ax_spec.tick_params(labelsize=9)
    ax_spec.set_title(
        f"Spectre du transpondeur ({bw_mhz:.0f} MHz) — "
        f"{n} porteuse(s) détectée(s)",
        fontsize=13,
        fontweight="bold",
        pad=8,
    )
    ax_spec.axvline(-bw_mhz / 2.0, color="#111827", lw=0.8, ls=":")
    ax_spec.axvline(bw_mhz / 2.0, color="#111827", lw=0.8, ls=":")

    for k, carrier in enumerate(carriers):
        color = colors[k % len(colors)]
        cid = int(carrier.get("id", k))
        fc = _finite(carrier.get("center_freq_hz"))
        if fc is None:
            continue
        bw_carrier = _finite(carrier.get("bandwidth_hz")) or 0.0
        occupied = carrier.get("occupied_band_hz")
        if occupied and len(occupied) == 2:
            lo, hi = float(occupied[0]), float(occupied[1])
        else:
            lo, hi = fc - bw_carrier / 2.0, fc + bw_carrier / 2.0
        lo_mhz, hi_mhz = lo / 1e6, hi / 1e6
        fc_mhz = fc / 1e6

        ax_spec.axvspan(lo_mhz, hi_mhz, color=color, alpha=0.14, lw=0)
        ax_spec.axvline(fc_mhz, color=color, lw=1.0, alpha=0.95)

        y_label = p_hi - 1.2 - (k % 3) * 2.0
        ax_spec.annotate(
            f"#{cid:02d}",
            xy=(fc_mhz, y_label),
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#111827",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor=(color[0], color[1], color[2], 0.16),
                edgecolor=color,
                lw=1.0,
            ),
        )

    if nf_f_mhz is not None and nf_level_db is not None:
        ax_spec.plot(
            nf_f_mhz,
            nf_level_db,
            color="#111827",
            lw=1.35,
            ls="--",
            zorder=6,
            label="Plancher de bruit estimé (OS-CFAR)",
        )
        ax_spec.legend(
            loc="lower left",
            fontsize=8,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#d1d5db",
        )

    fig.suptitle(
        "Vue d'ensemble : spectre et caractéristiques des porteuses",
        fontsize=18, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.952,
        f"Source : {os.path.basename(signal_used)}  ·  "
        f"{n} porteuse(s)  ·  "
        "les couleurs relient chaque support du spectre à sa vignette",
        ha="center", va="top",
        fontsize=10, color="#4b5563",
    )

    # --- Panneau des vignettes ------------------------------------------
    if n == 0:
        ax_empty = fig.add_subplot(gs[1])
        ax_empty.axis("off")
        ax_empty.text(
            0.5, 0.5,
            "Aucune porteuse détectée dans carriers.json",
            ha="center", va="center", fontsize=14, color="#6b7280",
        )
        return fig

    subgs = gs[1].subgridspec(
        nrows_cards, ncols_cards,
        hspace=0.20, wspace=0.10,
    )

    demod_data = data.get("demodulation", {})

    for k, carrier in enumerate(carriers):
        row, col = divmod(k, ncols_cards)
        ax = fig.add_subplot(subgs[row, col])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        color = colors[k % len(colors)]
        cid = int(carrier.get("id", k))
        fc = _finite(carrier.get("center_freq_hz"))
        modulation = carrier.get("measured_modulation") or "?"
        modulation = str(modulation)
        rs = _finite(carrier.get("measured_symbol_rate_hz"))
        alpha = _finite(carrier.get("measured_rolloff"))
        snr = _finite(carrier.get("snr_db"))
        demod = carrier.get("demodulation", {})
        evm = _finite(demod.get("evm_percent"))

        # Fond et bordure de la vignette.
        ax.add_patch(
            FancyBboxPatch(
                (0.01, 0.02), 0.98, 0.96,
                boxstyle="round,pad=0.006,rounding_size=0.04",
                facecolor=color, alpha=0.06,
                edgecolor=color, lw=1.4,
                transform=ax.transAxes, clip_on=False, zorder=0,
            )
        )
        # Bandeau d'en-tête.
        ax.add_patch(
            FancyBboxPatch(
                (0.02, 0.79), 0.96, 0.18,
                boxstyle="round,pad=0.004,rounding_size=0.03",
                facecolor=color, alpha=0.90,
                edgecolor=color, lw=0.8,
                transform=ax.transAxes, clip_on=False, zorder=2,
            )
        )
        text_color = _header_text_color(color)
        ax.text(
            0.055, 0.88,
            f"#{cid:02d}   {modulation}",
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=9.5, fontweight="bold",
            color=text_color, zorder=3,
        )

        # Mini-constellation à gauche.
        symbols = _load_symbol_thumbnail(carrier, base_dir)
        points = _get_constellation_points(modulation, demod_data)
        if symbols is not None:
            ax_c = ax.inset_axes([0.035, 0.09, 0.29, 0.62])
            ax_c.scatter(
                symbols.real, symbols.imag,
                s=2.2, alpha=0.35, color="#2563eb", linewidths=0,
            )
            if points.size:
                ax_c.scatter(
                    points.real, points.imag,
                    s=22, marker="x", color="#dc2626", linewidths=1.0,
                )
                rmax = float(np.max(np.abs(points)))
            else:
                rmax = 1.0
            amp = float(np.percentile(np.abs(symbols), 99)) if symbols.size else 1.0
            lim = min(2.2, max(1.15, 1.15 * max(rmax, amp)))
            ax_c.set_xlim(-lim, lim)
            ax_c.set_ylim(-lim, lim)
            ax_c.set_aspect("equal", adjustable="box")
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            ax_c.tick_params(length=0)
            ax_c.grid(alpha=0.20)
            for spine in ax_c.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(0.7)
            ax_c.text(
                0.03, 0.96, "IQ",
                transform=ax_c.transAxes,
                ha="left", va="top",
                fontsize=6.2, color="#6b7280",
            )
            text_x = 0.39
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (0.05, 0.16), 0.24, 0.50,
                    boxstyle="round,pad=0.01,rounding_size=0.03",
                    facecolor=color, alpha=0.10,
                    edgecolor=color, lw=0.9,
                    transform=ax.transAxes, clip_on=False, zorder=1,
                )
            )
            ax.text(
                0.17, 0.41, "IQ\nn/a",
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=7.0, color="#6b7280", zorder=3,
            )
            text_x = 0.39

        # Caractéristiques demandées.  La modulation est indiquée dans
        # l'en-tête coloré ; les trois autres valeurs sont dans le corps.
        lines = [
            ("Fc", _fmt_freq(fc)),
            ("Rs", _fmt_rs(rs)),
            ("α", _fmt_alpha(alpha)),
        ]
        y_positions = [0.68, 0.47, 0.26]
        for (label, value), y in zip(lines, y_positions):
            ax.text(
                text_x, y,
                f"{label:<4}= {value}",
                transform=ax.transAxes,
                ha="left", va="top",
                fontsize=8.4,
                family="monospace",
                color="#111827" if value != "n/a" else "#9ca3af",
                zorder=3,
            )

        extra = []
        if snr is not None:
            extra.append(f"SNR {snr:.1f} dB")
        if evm is not None:
            extra.append(f"EVM {evm:.1f} %")
        if extra:
            ax.text(
                text_x, 0.06,
                "  ·  ".join(extra),
                transform=ax.transAxes,
                ha="left", va="bottom",
                fontsize=6.8, color="#6b7280", zorder=3,
            )

    # Cases vides de la grille.
    for k in range(n, nrows_cards * ncols_cards):
        row, col = divmod(k, ncols_cards)
        ax_empty = fig.add_subplot(subgs[row, col])
        ax_empty.axis("off")

    return fig


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Affiche et sauvegarde une vue du spectre avec une vignette "
            "de caractéristiques par porteuse."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier carriers.json (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--signal", default=None,
                        help="Fichier signal global (défaut : source de carriers.json)")
    parser.add_argument("--params", default=None,
                        help="Fichier signal_params.json (défaut : source de carriers.json)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Image de sortie (défaut : {DEFAULT_OUTPUT})")
    parser.add_argument("--nperseg", type=int, default=None,
                        help=f"Longueur de segment Welch (défaut : {DEFAULT_NPERSEG})")
    parser.add_argument("--no-show", action="store_true",
                        help="N'affiche pas la figure (mode sans écran)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        carriers_path = os.path.abspath(args.carriers)
        base_dir = os.path.dirname(carriers_path)
        data = load_carriers(carriers_path)

        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(base_dir, output_path)

        # La figure est construite par build_summary_figure, qui importe
        # matplotlib et choisit le backend.
        import matplotlib

        if args.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = build_summary_figure(
            data=data,
            base_dir=base_dir,
            signal_path=args.signal,
            params_path=args.params,
            nperseg=args.nperseg,
            show=not args.no_show,
        )
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"[figure] Synthèse enregistrée dans {output_path}")

        n = len(data.get("carriers", []))
        print(f"[summarize] {n} porteuse(s) — spectre : {output_path}")

        if not args.no_show:
            try:
                plt.show()
            except Exception as exc:
                print(f"[figure] Affichage interactif indisponible : {exc}")
        plt.close(fig)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
