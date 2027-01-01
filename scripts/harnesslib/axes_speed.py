"""Axe VITESSE : temps mur de fractall par cas, comparé à la baseline de la
même machine (`gaps.self_speed_ratio`)."""

from __future__ import annotations

import os

from .config import BENCH, CLI, TOML_DIR
from .guard import add_quarantine, journal_begin, journal_end, timed_runs_detail

def axis_speed(cases: list[str], width: int, height: int, runs: int,
               timeout: float, mem_limit_mb: int = 0,
               quarantined: set | None = None,
               slow_safe: set | None = None) -> dict:
    outdir = BENCH / "speed"
    outdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    quarantined = quarantined or set()
    slow_safe = slow_safe or set()
    fr_env = os.environ.copy()
    fr_env["FRACTALL_NO_AUTO_ADJUST"] = "1"
    fr_env["FRACTALL_NO_PERIOD"] = "1"
    for i, name in enumerate(cases, 1):
        toml_path = TOML_DIR / f"{name}.toml"
        entry = {"fractall_s": None, "status": "ok"}
        print(f"  [{i:>3}/{len(cases)}] speed {name:24s}", end=" ", flush=True)
        if name in quarantined:
            entry["status"] = "quarantined"
            results[name] = entry
            print("⊘ QUARANTAINE (skip — voir quarantine.json)")
            continue
        if name in slow_safe:
            # correct + memory-safe mais hors budget temps → skip SANS gap
            # robustesse (exclu des agrégats).
            entry["status"] = "slow_safe"
            results[name] = entry
            print("⊘ SLOW-SAFE (skip — correct mais hors budget, "
                  "voir slow-safe.json)")
            continue
        if not toml_path.exists():
            entry["status"] = "missing_toml"
            results[name] = entry
            print("✗ toml absent")
            continue

        fr_cmd = [str(CLI), "--toml", str(toml_path), "--width", str(width),
                  "--height", str(height), "--bailout", "25",
                  "--output", str(outdir / f"{name}.png")]
        jrec = journal_begin("speed", name,
                             {"size": f"{width}x{height}",
                              "toml": str(toml_path)})
        st_fr, det_fr = timed_runs_detail(fr_cmd, fr_env, timeout, runs,
                                          mem_limit_mb=mem_limit_mb)
        med_fr = det_fr["median"] if det_fr else None
        journal_end(jrec, st_fr, {"secs": med_fr})
        if st_fr == "ok":
            entry["fractall_s"] = round(med_fr, 4)
            entry["fractall_s_min"] = round(det_fr["min"], 4)
            entry["fractall_s_spread"] = det_fr["spread"]
        elif st_fr == "timeout":
            entry["status"] = "fractall_timeout"
        elif st_fr in ("killed_oom", "aborted", "killed"):
            entry["status"] = f"fractall_{st_fr}"
            # gourmand mémoire tué par le cap → quarantaine auto pour ne pas
            # replanter le sweep suivant ; l'incident reste dans le journal.
            if add_quarantine(name, f"{st_fr} sous cap mémoire "
                                    f"{mem_limit_mb}MB @ {width}x{height}"):
                print("⚠ tué (mémoire) → QUARANTAINE  ", end="")
        else:
            entry["status"] = "fractall_fail"

        results[name] = entry
        print(f"{entry['fractall_s']}s")

    measured = [e["fractall_s"] for e in results.values()
                if e["fractall_s"] is not None]
    return {
        "status": "ok",
        "cases": results,
        "fractall_total_s": round(sum(measured), 4),
        "n_measured": len(measured),
        "n_cases": len(cases),
        "timeouts": [n for n, e in results.items()
                     if e["status"] == "fractall_timeout"],
        "excluded_slow_safe": sorted(
            n for n, e in results.items() if e["status"] == "slow_safe"),
    }
