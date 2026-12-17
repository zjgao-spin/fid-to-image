#!/usr/bin/env python3
"""List and run the teaching demos.

Each run calls that demo's existing simulation. Every demo documents seed 42.

  python scripts/run_teaching_demos.py list
  python scripts/run_teaching_demos.py run fid_spectrum --seed 42
  python scripts/run_teaching_demos.py run chemical_shift_displacement --seed 42 --out /tmp/chemical_shift_check
  python scripts/run_teaching_demos.py run --all --out /tmp/teaching_demos

Without --out, a run writes that demo's directory under docs/demo_outputs/.
An unknown name exits with status 2.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fid_to_image.teaching_demos import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
