
def count_from_grid(rows: int, cols: int) -> dict:
    total = rows*cols
    return {"count_rows": rows, "count_cols": cols, "count_total": total, "count_uncertainty": 0}
