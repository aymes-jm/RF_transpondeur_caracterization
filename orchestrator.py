#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orchestrator.py
===============

Enchaîne les étapes du projet, de la simulation à la synthèse :

  1. ``transponder.py`` : simulation du signal et des porteuses ;
  2. ``detect.py``      : détection CFAR des supports ;
  3. ``channelize.py``  : filtrage/décimation par porteuse ;
  4. ``analyze.py``     : rythme symbole, rolloff, modulation ;
  5. ``demodulate.py``  : symboles synchronisés et bits ;
  6. ``summarize.py``   : spectre et vignettes de synthèse.

La **graine du générateur aléatoire est tirée au début** de chaque exécution
(``secrets.randbits``).  Elle est affichée, enregistrée dans le manifeste et
utilisée pour nommer le répertoire de run.  On peut la réimposer avec
``--seed`` pour rejouer exactement la même simulation.

Par défaut, chaque exécution crée un répertoire isolé :

    runs/run_<date>_seed<graine>/

ce qui évite d'écraser les fichiers du projet.  Utiliser ``--workdir .``
pour écrire dans le répertoire courant, éventuellement avec ``--clean``.

Exemples
--------
    python3 orchestrator.py
    python3 orchestrator.py --duration 0.05 --carriers 8
    python3 orchestrator.py --seed 123456789 --workdir runs/essai
    python3 orchestrator.py --workdir . --clean

Le script produit dans le répertoire de run :

  * les sorties de chaque étape (signal, JSON, figures, canaux, symboles) ;
  * ``orchestrator.log`` : journal complet de l'exécution ;
  * ``orchestrator_run.json`` : manifeste (graine, commandes, durées,
    statuts, sorties).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DURATION = 0.1
DEFAULT_FS = 50.0e6
DEFAULT_BANDWIDTH = 40.0e6

MIN_CARRIERS = 3
MAX_CARRIERS = 20

LOG_NAME = "orchestrator.log"
MANIFEST_NAME = "orchestrator_run.json"

# Fichiers/dossiers générés par le pipeline, utilisés par --clean.
GENERATED_PATHS = [
    "signal.bin",
    "signal_params.json",
    "spectrum.png",
    "carriers.json",
    "detection.png",
    "channels",
    "channels.png",
    "analysis.png",
    "cyclospectrum.png",
    "symbols",
    "constellations.png",
    "summary.png",
    LOG_NAME,
    MANIFEST_NAME,
]

# Sorties principales attendues à la fin.
REQUIRED_OUTPUTS = [
    "signal.bin",
    "signal_params.json",
    "carriers.json",
    "summary.png",
]

# Sorties optionnelles selon le nombre de porteuses.
OPTIONAL_OUTPUTS = [
    "channels",
    "symbols",
    "detection.png",
    "channels.png",
    "analysis.png",
    "cyclospectrum.png",
    "constellations.png",
]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def utc_now() -> str:
    """Date/heure UTC au format ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def draw_seed() -> int:
    """Tire une graine aléatoire sur 32 bits."""
    return int(secrets.randbits(32))


def _size_of(path: str) -> int:
    """Taille d'un fichier ou d'un répertoire en octets."""
    if os.path.isfile(path):
        try:
            return int(os.path.getsize(path))
        except OSError:
            return 0
    if os.path.isdir(path):
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += int(os.path.getsize(os.path.join(root, name)))
                except OSError:
                    pass
        return total
    return 0


def _count_files(path: str) -> int:
    if os.path.isfile(path):
        return 1
    if not os.path.isdir(path):
        return 0
    count = 0
    for _root, _dirs, files in os.walk(path):
        count += len(files)
    return count


def _describe_output(workdir: str, name: str) -> Dict[str, Any]:
    """Décrit une sortie relative au répertoire de run."""
    path = os.path.join(workdir, name)
    info: Dict[str, Any] = {
        "path": name,
        "exists": os.path.exists(path),
        "size_bytes": _size_of(path),
    }
    if os.path.isdir(path):
        info["n_files"] = _count_files(path)
    return info


def _remove_generated(workdir: str) -> None:
    """Supprime les sorties connues du pipeline dans ``workdir``."""
    for name in GENERATED_PATHS:
        path = os.path.join(workdir, name)
        if not os.path.lexists(path):
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def _write_manifest(path: str, manifest: Dict[str, Any]) -> None:
    """Écrit le manifeste de façon atomique."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _fmt_mhz(value: float) -> str:
    return f"{value / 1e6:.3f} MHz"


# ---------------------------------------------------------------------------
# Construction des commandes
# ---------------------------------------------------------------------------

def build_commands(
    seed: int,
    duration: float,
    fs: float,
    bandwidth: float,
    n_carriers: Optional[int],
    show: bool,
    modulations: Optional[str] = None,
) -> List[Tuple[str, str, str, List[str]]]:
    """Retourne la liste ``(nom, script, description, arguments)``."""
    sim_args = [
        "--duration", f"{duration:g}",
        "--fs", f"{fs:g}",
        "--bandwidth", f"{bandwidth:g}",
        "--seed", str(seed),
        "--output", "signal.bin",
        "--json", "signal_params.json",
        "--spectrum", "spectrum.png",
        "--no-show",
    ]
    if n_carriers is not None:
        sim_args.extend(["--carriers", str(n_carriers)])
    if modulations:
        sim_args.extend(["--modulations", modulations])

    detect_args = [
        "--signal", "signal.bin",
        "--params", "signal_params.json",
        "--output", "carriers.json",
        "--plot", "detection.png",
        "--no-show",
    ]

    channelize_args = [
        "--carriers", "carriers.json",
        "--signal", "signal.bin",
        "--params", "signal_params.json",
        "--outdir", "channels",
        "--plot", "channels.png",
    ]

    analyze_args = [
        "--carriers", "carriers.json",
        "--plot", "analysis.png",
        "--cyclo-plot", "cyclospectrum.png",
    ]

    demodulate_args = [
        "--carriers", "carriers.json",
        "--outdir", "symbols",
        "--plot", "constellations.png",
    ]

    summarize_args = [
        "--carriers", "carriers.json",
        "--signal", "signal.bin",
        "--params", "signal_params.json",
        "--output", "summary.png",
    ]
    if not show:
        summarize_args.append("--no-show")

    return [
        ("simulate", "transponder.py",
         "Simulation du transpondeur et du signal IQ",
         sim_args),
        ("detect", "detect.py",
         "Détection CFAR des porteuses",
         detect_args),
        ("channelize", "channelize.py",
         "Filtrage passe-bande et décimation par porteuse",
         channelize_args),
        ("analyze", "analyze.py",
         "Mesure du rythme symbole, du rolloff et de la modulation",
         analyze_args),
        ("demodulate", "demodulate.py",
         "Démodulation : symboles synchronisés et bits",
         demodulate_args),
        ("summarize", "summarize.py",
         "Synthèse : spectre et vignettes des porteuses",
         summarize_args),
    ]


# ---------------------------------------------------------------------------
# Exécution d'une étape
# ---------------------------------------------------------------------------

def run_step(
    index: int,
    total: int,
    name: str,
    script: str,
    description: str,
    step_args: List[str],
    workdir: str,
    seed: int,
    show: bool,
    quiet: bool,
    log_fh,
    manifest: Dict[str, Any],
    manifest_path: str,
) -> int:
    """Exécute une étape et met à jour le manifeste.

    Retourne le code de retour du sous-processus (0 = succès).
    """
    script_path = os.path.join(SCRIPT_DIR, script)
    command = [sys.executable, script_path] + step_args
    command_display = shlex.join(command)

    started_at = utc_now()
    t0 = time.perf_counter()

    step_record: Dict[str, Any] = {
        "index": index,
        "name": name,
        "description": description,
        "script": script,
        "command": command,
        "started_at": started_at,
        "status": "running",
        "returncode": None,
        "elapsed_s": None,
    }
    manifest["steps"].append(step_record)
    _write_manifest(manifest_path, manifest)

    header = (
        f"\n[{index}/{total}] {description}\n"
        f"      script : {script}\n"
        f"      graine : {seed}\n"
    )
    log_fh.write(header)
    log_fh.flush()
    if not quiet:
        print(header.rstrip())
    else:
        print(f"[{index}/{total}] {description}")

    env = os.environ.copy()
    # Toutes les étapes sont headless, sauf la synthèse finale si --show.
    if show and name == "summarize":
        env.pop("MPLBACKEND", None)
    else:
        env["MPLBACKEND"] = "Agg"

    log_fh.write(f"      commande : {command_display}\n")
    log_fh.flush()

    try:
        result = subprocess.run(
            command,
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        returncode = int(result.returncode)
        stdout = result.stdout or ""
        stderr = result.stderr or ""
    except Exception as exc:
        returncode = 1
        stdout = ""
        stderr = f"[orchestrator] Exception pendant l'exécution : {exc}\n"

    elapsed = time.perf_counter() - t0
    finished_at = utc_now()

    if stdout:
        log_fh.write(stdout)
        if not quiet:
            print(stdout.rstrip())
    if stderr:
        log_fh.write(stderr)
        if not quiet:
            print(stderr.rstrip(), file=sys.stderr)
    log_fh.flush()

    step_record.update({
        "finished_at": finished_at,
        "status": "success" if returncode == 0 else "failed",
        "returncode": returncode,
        "elapsed_s": round(elapsed, 3),
    })
    manifest["steps"][-1] = step_record
    _write_manifest(manifest_path, manifest)

    if returncode == 0:
        print(f"      -> OK ({elapsed:.1f} s)")
    else:
        print(f"      -> ÉCHEC (code {returncode}, {elapsed:.1f} s)")

    return returncode


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Enchaîne transponder.py, detect.py, channelize.py, analyze.py, "
            "demodulate.py et summarize.py avec une graine aléatoire."
        )
    )
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help=f"Durée simulée en secondes (défaut : {DEFAULT_DURATION})")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS,
                        help=f"Fréquence d'échantillonnage en Hz (défaut : {DEFAULT_FS:g})")
    parser.add_argument("--bandwidth", type=float, default=DEFAULT_BANDWIDTH,
                        help=f"Bande du transpondeur en Hz (défaut : {DEFAULT_BANDWIDTH:g})")
    parser.add_argument("--carriers", type=int, default=None,
                        help=(
                            "Nombre de porteuses (3 à 20). "
                            "Si absent, le simulateur en tire un au hasard."
                        ))
    parser.add_argument("--modulations", type=str, default=None,
                        help=(
                            "Liste de modulations séparées par des virgules, "
                            "parmi QPSK,OQPSK,8PSK,16QAM,16APSK,32APSK "
                            "(défaut : toutes)."
                        ))
    parser.add_argument("--seed", type=int, default=None,
                        help=(
                            "Graine imposée. Si absente, une graine aléatoire "
                            "est tirée au début."
                        ))
    parser.add_argument("--workdir", default=None,
                        help=(
                            "Répertoire de run. Par défaut : "
                            "runs/run_<date>_seed<graine>/ sous le projet."
                        ))
    parser.add_argument("--clean", action="store_true",
                        help=(
                            "Supprime les sorties générées existantes dans le "
                            "répertoire de run avant de commencer."
                        ))
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure de synthèse finale.")
    parser.add_argument("--quiet", action="store_true",
                        help="Réduit la sortie des sous-processus sur la console "
                             "(le journal reste complet).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Validation des paramètres.
    if args.duration <= 0.0:
        print("[erreur] --duration doit être positif.", file=sys.stderr)
        return 2
    if args.fs <= 0.0 or args.bandwidth <= 0.0:
        print("[erreur] --fs et --bandwidth doivent être positifs.", file=sys.stderr)
        return 2
    if args.fs <= args.bandwidth:
        print("[erreur] --fs doit être supérieur à --bandwidth.", file=sys.stderr)
        return 2
    if args.carriers is not None and not (MIN_CARRIERS <= args.carriers <= MAX_CARRIERS):
        print(
            f"[erreur] --carriers doit être compris entre {MIN_CARRIERS} "
            f"et {MAX_CARRIERS}.",
            file=sys.stderr,
        )
        return 2
    if args.seed is not None and args.seed < 0:
        print("[erreur] --seed doit être un entier positif ou nul.", file=sys.stderr)
        return 2

    # Graine : aléatoire par défaut, imposée avec --seed.
    seed_source = "cli" if args.seed is not None else "random"
    seed = int(args.seed) if args.seed is not None else draw_seed()

    # Répertoire de run.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.workdir:
        workdir = os.path.abspath(os.path.expanduser(args.workdir))
    else:
        run_name = f"run_{timestamp}_seed{seed}"
        workdir = os.path.join(SCRIPT_DIR, "runs", run_name)
        suffix = 1
        while os.path.exists(workdir):
            workdir = os.path.join(SCRIPT_DIR, "runs", f"{run_name}_{suffix}")
            suffix += 1

    try:
        os.makedirs(workdir, exist_ok=True)
    except Exception as exc:
        print(f"[erreur] Impossible de créer le répertoire {workdir} : {exc}", file=sys.stderr)
        return 1

    if args.clean:
        try:
            _remove_generated(workdir)
        except Exception as exc:
            print(f"[erreur] Nettoyage impossible dans {workdir} : {exc}", file=sys.stderr)
            return 1

    log_path = os.path.join(workdir, LOG_NAME)
    manifest_path = os.path.join(workdir, MANIFEST_NAME)

    try:
        log_fh = open(log_path, "w", encoding="utf-8")
    except Exception as exc:
        print(f"[erreur] Impossible d'ouvrir le journal {log_path} : {exc}", file=sys.stderr)
        return 1

    started_at = utc_now()
    t_start = time.perf_counter()

    manifest: Dict[str, Any] = {
        "script": "orchestrator.py",
        "version": VERSION,
        "status": "running",
        "seed": seed,
        "seed_source": seed_source,
        "started_at": started_at,
        "finished_at": None,
        "elapsed_s": None,
        "workdir": workdir,
        "script_dir": SCRIPT_DIR,
        "parameters": {
            "duration_s": float(args.duration),
            "fs_hz": float(args.fs),
            "bandwidth_hz": float(args.bandwidth),
            "carriers_requested": args.carriers,
            "modulations_requested": args.modulations,
        },
        "steps": [],
        "outputs": {},
        "warnings": [],
    }
    _write_manifest(manifest_path, manifest)

    def log_line(message: str = "", console: bool = True) -> None:
        log_fh.write(message + "\n")
        log_fh.flush()
        if console:
            print(message)

    log_line("=" * 78)
    log_line(f"orchestrator.py v{VERSION}")
    log_line(f"Début             : {started_at}")
    log_line(f"Graine            : {seed} ({'imposée' if seed_source == 'cli' else 'aléatoire'})")
    log_line(f"Répertoire de run : {workdir}")
    log_line(f"Durée             : {args.duration:g} s")
    log_line(f"Fs                : {_fmt_mhz(args.fs)}")
    log_line(f"Bande             : {_fmt_mhz(args.bandwidth)}")
    if args.carriers is None:
        log_line("Porteuses         : aléatoire 3–20 (généré par transponder.py)")
    else:
        log_line(f"Porteuses         : {args.carriers} demandée(s)")
    if args.modulations:
        log_line(f"Modulations       : {args.modulations}")
    else:
        log_line("Modulations       : toutes (QPSK, OQPSK, 8PSK, 16QAM, 16APSK, 32APSK)")
    log_line("=" * 78)

    print()
    print(f"[orchestrator] Graine {'imposée' if seed_source == 'cli' else 'aléatoire'} : {seed}")
    print(f"[orchestrator] Répertoire de run : {workdir}")
    print()

    commands = build_commands(
        seed=seed,
        duration=args.duration,
        fs=args.fs,
        bandwidth=args.bandwidth,
        n_carriers=args.carriers,
        show=args.show,
        modulations=args.modulations,
    )

    # Vérifie la présence des scripts avant de démarrer.
    missing = [
        script for _name, script, _desc, _args in commands
        if not os.path.isfile(os.path.join(SCRIPT_DIR, script))
    ]
    if missing:
        message = f"Scripts manquants dans {SCRIPT_DIR} : {', '.join(missing)}"
        log_line(f"[erreur] {message}")
        manifest["status"] = "failed"
        manifest["finished_at"] = utc_now()
        manifest["error"] = message
        _write_manifest(manifest_path, manifest)
        log_fh.close()
        print(f"[erreur] {message}", file=sys.stderr)
        return 1

    total = len(commands)
    error_code = 0

    try:
        for index, (name, script, description, step_args) in enumerate(commands, start=1):
            rc = run_step(
                index=index,
                total=total,
                name=name,
                script=script,
                description=description,
                step_args=step_args,
                workdir=workdir,
                seed=seed,
                show=args.show,
                quiet=args.quiet,
                log_fh=log_fh,
                manifest=manifest,
                manifest_path=manifest_path,
            )

            # Après la simulation, récupère le nombre réel de porteuses.
            if name == "simulate" and rc == 0:
                params = _read_json(os.path.join(workdir, "signal_params.json"))
                if params:
                    manifest["parameters"]["n_carriers_simulated"] = params.get("n_carriers")

            # Après la détection, récupère le nombre détecté.
            if name == "detect" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    manifest["parameters"]["n_carriers_detected"] = carriers_data.get("n_carriers")
                    if int(carriers_data.get("n_carriers", 0) or 0) == 0:
                        manifest["warnings"].append("Aucune porteuse détectée.")

            # Après l'analyse et la démodulation, récupère les bilans.
            if name == "analyze" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    analysis = carriers_data.get("analysis", {})
                    manifest["parameters"]["n_analyzed"] = analysis.get("n_analyzed")
            if name == "demodulate" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    demod = carriers_data.get("demodulation", {})
                    manifest["parameters"]["n_demodulated"] = demod.get("n_demodulated")

            _write_manifest(manifest_path, manifest)

            if rc != 0:
                error_code = rc
                manifest["status"] = "failed"
                manifest["error"] = f"Étape '{name}' en échec (code {rc})."
                log_line(f"\n[orchestrator] ÉCHEC à l'étape '{name}' (code {rc}).")
                break
    except KeyboardInterrupt:
        error_code = 130
        manifest["status"] = "interrupted"
        manifest["error"] = "Interruption par l'utilisateur."
        log_line("\n[orchestrator] Interrompu par l'utilisateur.")
    except Exception as exc:
        error_code = 1
        manifest["status"] = "failed"
        manifest["error"] = f"Exception dans l'orchestrateur : {exc}"
        log_line(f"\n[orchestrator] Exception : {exc}")

    finished_at = utc_now()
    total_elapsed = time.perf_counter() - t_start

    # Inventaire des sorties.
    outputs: Dict[str, Any] = {}
    for name in REQUIRED_OUTPUTS + OPTIONAL_OUTPUTS:
        outputs[name] = _describe_output(workdir, name)
    manifest["outputs"] = outputs

    if error_code == 0:
        # Vérifie les sorties indispensables.
        missing_required = [
            name for name in REQUIRED_OUTPUTS
            if not outputs.get(name, {}).get("exists")
        ]
        if missing_required:
            error_code = 1
            manifest["status"] = "failed"
            manifest["error"] = (
                "Sorties indispensables manquantes : "
                + ", ".join(missing_required)
            )
            manifest["warnings"].append(manifest["error"])
            log_line(f"\n[orchestrator] {manifest['error']}")
        else:
            manifest["status"] = "success"
    else:
        if manifest.get("status") == "running":
            manifest["status"] = "failed"

    manifest["finished_at"] = finished_at
    manifest["elapsed_s"] = round(total_elapsed, 3)
    _write_manifest(manifest_path, manifest)

    # Résumé final.
    n_sim = manifest["parameters"].get("n_carriers_simulated")
    n_det = manifest["parameters"].get("n_carriers_detected")
    n_ana = manifest["parameters"].get("n_analyzed")
    n_dem = manifest["parameters"].get("n_demodulated")

    log_line("")
    log_line("=" * 78)
    if error_code == 0:
        log_line("[orchestrator] Pipeline terminé avec succès.")
    else:
        log_line(f"[orchestrator] Pipeline terminé en échec (code {error_code}).")
    log_line(f"  Graine              : {seed} ({seed_source})")
    log_line(f"  Durée totale        : {total_elapsed:.1f} s")
    log_line(f"  Porteuses simulées  : {n_sim if n_sim is not None else '?'}")
    log_line(f"  Porteuses détectées : {n_det if n_det is not None else '?'}")
    log_line(f"  Analysées           : {n_ana if n_ana is not None else '?'}")
    log_line(f"  Démodulées          : {n_dem if n_dem is not None else '?'}")
    log_line(f"  Répertoire          : {workdir}")
    log_line(f"  Journal             : {log_path}")
    log_line(f"  Manifeste           : {manifest_path}")
    log_line(f"  Synthèse            : {os.path.join(workdir, 'summary.png')}")
    if manifest.get("warnings"):
        log_line("  Avertissements      :")
        for warning in manifest["warnings"]:
            log_line(f"    - {warning}")
    log_line("=" * 78)

    # Commande de rejeu exacte.
    replay = [
        sys.executable,
        os.path.abspath(__file__),
        "--seed", str(seed),
        "--workdir", workdir,
        "--duration", f"{args.duration:g}",
        "--fs", f"{args.fs:g}",
        "--bandwidth", f"{args.bandwidth:g}",
    ]
    if args.carriers is not None:
        replay.extend(["--carriers", str(args.carriers)])
    if args.modulations:
        replay.extend(["--modulations", args.modulations])
    replay_cmd = shlex.join(replay)
    log_line("Pour rejouer cette exécution :")
    log_line(f"  {replay_cmd}")
    log_line("")

    log_fh.close()
    return 0 if error_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
