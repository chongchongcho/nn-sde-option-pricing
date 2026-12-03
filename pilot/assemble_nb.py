# -*- coding: utf-8 -*-
"""组装 ipynb: 合并 part1+part2 cells, 写出合法 notebook JSON"""
import json, pathlib

BASE = pathlib.Path(r"C:\Users\微软\Documents\kimi\workspace\option_300etf_project")

cells1 = json.loads((BASE / "_cells_part1.json").read_text(encoding="utf-8"))
cells2 = json.loads((BASE / "_cells_part2.json").read_text(encoding="utf-8"))
# part1 的最后三行是构建器自身语句, 不在 cell 内, 无需剔除

nb_cells = []
for ctype, src in cells1 + cells2:
    cell = {"cell_type": ctype, "metadata": {}, "source": src.splitlines(keepends=True)}
    if ctype == "code":
        cell.update({"execution_count": None, "outputs": []})
    nb_cells.append(cell)

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": nb_cells,
}
out = BASE / "option_pricing_project.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written:", out, "| cells:", len(nb_cells))
