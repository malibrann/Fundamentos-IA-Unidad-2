"""
generar_csv.py  -  crea puntos.csv con  y = 6.87 + 11 * cos(7.23 * x^3)

Uso:  python generar_csv.py                          (-10, 10, paso 0.001)
      python generar_csv.py 0 1 0.001 puntos.csv     (a, b, paso, archivo)
"""
import math
import sys

import numpy as np


def generar(a=-10.0, b=10.0, paso=0.001, ruta="puntos.csv"):
    n = int(round((b - a) / paso))
    x = np.round(a + paso * np.arange(n + 1), 9)
    y = 6.87 + 11 * np.cos(7.23 * x ** 3)
    dec = max(0, math.ceil(-math.log10(paso) - 1e-9))
    np.savetxt(ruta, np.column_stack([x, y]), delimiter=",", header="x,y",
               comments="", fmt=[f"%.{dec}f", "%.6f"])
    print(f"{ruta}: {len(x)} puntos en [{a}, {b}] con paso {paso}")


if __name__ == "__main__":
    args = sys.argv[1:]
    generar(float(args[0]) if len(args) > 0 else -10.0,
            float(args[1]) if len(args) > 1 else 10.0,
            float(args[2]) if len(args) > 2 else 0.001,
            args[3] if len(args) > 3 else "puntos.csv")
