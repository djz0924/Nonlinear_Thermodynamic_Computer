#!/usr/bin/env python3
# Alias helper for multi-reservoir or multi-condition feature concatenation.
# Example:
#   python scripts/ensemble_feature_concat.py --out ensemble/features.csv run1/features.csv run2/features.csv run3/features.csv
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
runpy.run_path(str(Path(__file__).resolve().parent / 'merge_feature_csvs.py'), run_name='__main__')
