#!/usr/bin/env python3
import numpy as np
from pathlib import Path

session = Path("session_20251029_014332")

print("Intrinsics 파일 내용:")
with open(session / "intrinsics_0000.txt", 'r') as f:
    for line in f:
        print(f"  {line.rstrip()}")

print("\n읽은 값 (row-major):")
with open(session / "intrinsics_0000.txt", 'r') as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
K_row = np.zeros((3, 3))
for i, line in enumerate(lines):
    values = [float(x) for x in line.split(',')]
    K_row[i] = values
print(K_row)

print("\nTranspose (column-major):")
K_col = K_row.T
print(K_col)

print("\n파라미터 추출:")
print(f"  K_col[1, 0] = {K_col[1, 0]}")
print(f"  -K_col[0, 1] = {-K_col[0, 1]}")
print(f"  K_col[0, 2] = {K_col[0, 2]}")
print(f"  K_col[1, 2] = {K_col[1, 2]}")
