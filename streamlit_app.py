"""
Streamlit Cloud entry point for SplitLLM v2.0.

Streamlit Cloud looks for this file at the repo root. It ensures the local
package is importable (src/ layout) then executes the dashboard inline.

For local development, run instead:
    streamlit run src/splitllm/dashboard.py
"""
import sys
from pathlib import Path

# Ensure src/ is on the Python path so `from splitllm import ...` works
# even when the package hasn't been pip-installed first.
_repo_root = Path(__file__).resolve().parent
_src_path = _repo_root / "src"
if str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))

# Execute the dashboard inline (Streamlit Cloud runs this file as the main script).
# We read dashboard.py and exec it in this module's namespace so Streamlit
# treats this file as the entry point.
_dashboard_path = _src_path / "splitllm" / "dashboard.py"
exec(compile(_dashboard_path.read_text(), str(_dashboard_path), "exec"), {"__name__": "__main__"})
