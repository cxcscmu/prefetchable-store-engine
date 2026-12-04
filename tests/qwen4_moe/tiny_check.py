"""dmeng on the tiny random Qwen4-35B-A3B (tests/qwen4_moe/make_tiny.py) against transformers' model of the release: the
Qwen3.8-Flash-Next family's check (tests/qwen4_exp/tiny_check.py, the same code runs both models), which takes the
reference class from the folder's model_type (Qwen4MoeForCausalLM where the installed transformers has it, else
Qwen4ExpForCausalLM on the same config: see its docstring), the default router set from the manifest and the cache sizes
from the record size.

  TINY=<OUT of make_tiny.py> python tests/qwen4_moe/tiny_check.py      (python: numpy, torch, transformers)
  (DMENG_BIN, DMSERVE_BIN override the binaries, TINY_OUT the output folder)
"""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TINY_OUT", os.path.join(os.path.dirname(os.path.dirname(HERE)), "build", "tests", "qwen4_moe"))
sys.argv[0] = os.path.join(os.path.dirname(HERE), "qwen4_exp", "tiny_check.py")
runpy.run_path(sys.argv[0], run_name="__main__")
