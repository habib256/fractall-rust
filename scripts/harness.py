#!/usr/bin/env python3
"""Scorecard orchestrator — mesure le moteur fractall (protocole HARNESS.md).

Enveloppe mince : la logique vit dans le package `scripts/harnesslib/`
(fichiers < 2000 lignes, pilier 5) :

  config.py          chemins, registres versionnés, tiers, helpers git/machine
  guard.py           garde-fou crash/mémoire (inflight, journal, quarantaine…)
  axes_speed.py      temps mur par cas, vs baseline de la machine
  axes_truth.py      axes contre la vérité GMP : quality, fuzz, goldens
  gaps.py            gaps triés + régressions vs baseline
  scorecard.py       SCORECARD.md + harness/history
  commands*.py       sous-commandes ; axes_wisdom.py : axe wisdom ; levers.py
  cli.py             argparse

  python3 scripts/harness.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harnesslib.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
