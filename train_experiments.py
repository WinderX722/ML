"""Recompute experiments without regenerating notebooks or reports."""
from pathlib import Path
import os, subprocess, sys
base = Path(__file__).resolve().parent
env = os.environ.copy()
env['OPENBLAS_NUM_THREADS'] = '1'
for script in ['hotel_project.py', 'verify_models.py', 'verify_inference.py', 'risk_levels.py', 'build_diagnostics.py']:
    command = [sys.executable, script] + (['--audit'] if script == 'risk_levels.py' else [])
    print('Running:', script, flush=True)
    subprocess.run(command, cwd=base, env=env, check=True)
print('Results rebuilt. Notebook and report were not overwritten.')
