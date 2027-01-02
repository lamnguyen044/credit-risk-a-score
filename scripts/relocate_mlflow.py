"""Đổi đường dẫn artifact trong mlflow.db sang thư mục project hiện tại.

MLflow lưu đường dẫn tuyệt đối (ví dụ file:C:/Users/.../final_project/mlruns/1). Khi copy
mlflow.db + mlruns/ sang máy khác hoặc vào Docker (/app), cần đổi lại để load được a_score@champion.

    python scripts/relocate_mlflow.py                 # về thư mục chứa scripts/
    python scripts/relocate_mlflow.py --root /app
"""
import argparse
import sqlite3
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
args = ap.parse_args()
root = Path(args.root).resolve()
new = root.as_uri()                       # file:///app hoặc file:///C:/...

con = sqlite3.connect(root / "mlflow.db")
old = con.execute("SELECT artifact_location FROM experiments WHERE name = 'a_score'").fetchone()[0]
old = old[: old.index("/mlruns")]          # phần gốc project cũ
print("Gốc cũ:", old, "-> gốc mới:", new)

if old != new:
    n = 0
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    for t in tables:
        for col in con.execute(f'PRAGMA table_info("{t}")').fetchall():
            name, ctype = col[1], (col[2] or "").upper()
            if "CHAR" in ctype or "TEXT" in ctype:
                cur = con.execute(f'UPDATE "{t}" SET "{name}" = REPLACE("{name}", ?, ?) '
                                  f'WHERE "{name}" LIKE ?', (old, new, old + "%"))
                n += cur.rowcount
    con.commit()
    print("Đã sửa", n, "giá trị")
con.close()
