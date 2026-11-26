#!/usr/bin/env python
"""Prepare or explicitly execute the checkpointed eccentric bank workflow."""
from pathlib import Path
import os
import sys
import warnings

# This known third-party deprecation is unrelated to numerical/model failures.
warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API\..*", category=UserWarning, module=r"pykerr\.qnm")

# Match this checkout's share/ convention, including non-editable installations.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from GWSamplegen.bank_utils import main

if __name__ == '__main__':
    raise SystemExit(main())
