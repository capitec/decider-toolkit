import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_migrations_do_not_print_the_database_password():
    done = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], cwd=BACKEND,
                          capture_output=True, text=True,
                          env={**os.environ, "DSP_DB__AUTH__PASSWORD": "hunter2-secret"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Using database: postgresql" in done.stdout
    assert "hunter2-secret" not in done.stdout + done.stderr
