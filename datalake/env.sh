# Source before running any job:  source datalake/env.sh
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export PATH="$JAVA_HOME/bin:$PATH"
# Spark workers must use the SAME interpreter as the driver or PySpark aborts
# with PYTHON_VERSION_MISMATCH (venv is 3.13, system python is 3.14).
export PYSPARK_PYTHON="$REPO/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="$REPO/.venv/bin/python"
