"""Embeds results/14_dashboard_data/models.csv into run_src.py -> run.py (the file pushed to Kaggle).
Run from experiments/14_dashboard: python build.py
"""
import ast
csv = open("../../results/14_dashboard_data/models.csv", encoding="utf-8").read().strip()
src = open("run_src.py", encoding="utf-8").read().replace("__MODELS_CSV__", csv)
ast.parse(src)
open("run.py", "w", encoding="utf-8").write(src)
print("run.py built, syntax ok,", len(src), "chars")
