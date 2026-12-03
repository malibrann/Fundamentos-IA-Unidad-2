"""
regresion_simbolica.py
----------------------
Motor evolutivo (programacion genetica) que busca una ecuacion f(x) cuya
curva pase por los puntos de un CSV. No depende de ninguna interfaz.

Operadores PROTEGIDOS (nunca producen NaN por dominio):
    a / b     -> si |b| < 1e-9 se usa +-1e-9
    sqrt(u)   -> sqrt(|u|)
    log(u)    -> log(max(|u|, 1e-9))
    exp(u)    -> exp(clip(u, -50, 50))

Uso rapido:
    from regresion_simbolica import cargar_csv, Parametros, evolucionar, a_texto
    x, y = cargar_csv("puntos.csv")
    for e in evolucionar(x, y, Parametros(poblacion=100, generaciones=200)):
        print(e.gen, e.mejor.error, a_texto(e.mejor.arbol))
        # e.fin != None  ->  es la ultima generacion

Convenciones:
  - Altura: un arbol de un solo nodo tiene altura 0 (igual que generador_aleatorio.py).
  - Los individuos NUNCA se modifican una vez creados (se copian antes de
    cruzar o mutar), asi que se pueden guardar sin clonar.
  - Mutacion: probabilidad POR NODO (0-5 %), no por individuo.
  - Para agregar un operador:  registrar("tanh", 1, np.tanh)
"""
from __future__ import annotations

import csv
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

EPS = 1e-9
INF = math.inf


# =============================================================== operadores
def _div(a, b):
    b = np.where(np.abs(b) < EPS, np.where(b < 0, -EPS, EPS), b)
    return np.divide(a, b)


def _sqrt(a):
    return np.sqrt(np.abs(a))


def _log(a):
    return np.log(np.maximum(np.abs(a), EPS))


def _exp(a):
    return np.exp(np.clip(a, -50.0, 50.0))


def _cubo(a):
    return a * a * a


BINARIOS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": _div}
UNARIOS = {"sin": np.sin, "cos": np.cos, "exp": _exp, "sqrt": _sqrt,
           "log": _log, "abs": np.abs, "^2": np.square, "^3": _cubo}
FUNCIONES = {**BINARIOS, **UNARIOS}


def registrar(nombre: str, aridad: int, funcion: Callable) -> None:
    """Agrega un operador (aridad 1 o 2) a la biblioteca."""
    if aridad == 1:
        UNARIOS[nombre] = funcion
    elif aridad == 2:
        BINARIOS[nombre] = funcion
    else:
        raise ValueError("La aridad debe ser 1 o 2.")
    FUNCIONES[nombre] = funcion


# ===================================================================== arbol
class Nodo:
    """valor: float (constante) | "x" (variable) | nombre de operador."""
    __slots__ = ("valor", "hijos")

    def __init__(self, valor, hijos=None):
        self.valor = valor
        self.hijos = hijos if hijos is not None else []

    def copiar(self) -> "Nodo":
        return Nodo(self.valor, [h.copiar() for h in self.hijos])


def altura(n: Nodo) -> int:
    return 0 if not n.hijos else 1 + max(altura(h) for h in n.hijos)


def tamano(n: Nodo) -> int:
    return 1 + sum(tamano(h) for h in n.hijos)


def a_texto(n: Nodo) -> str:
    """Texto con parentesis completos; se puede pegar en arbol.py (usa ^)."""
    v = n.valor
    if not n.hijos:
        if isinstance(v, float):
            t = f"{v:.6g}"
            return f"({t})" if v < 0 else t
        return v
    if len(n.hijos) == 2:
        return f"({a_texto(n.hijos[0])} {v} {a_texto(n.hijos[1])})"
    if v in ("^2", "^3"):
        hijo = n.hijos[0]
        interno = a_texto(hijo)
        if hijo.valor in ("^2", "^3"):
            interno = f"({interno})"
        return f"{interno}{v}"
    return f"{v}({a_texto(n.hijos[0])})"


def evaluar(n: Nodo, x):
    v = n.valor
    if not n.hijos:
        return x if v == "x" else v
    return FUNCIONES[v](*[evaluar(h, x) for h in n.hijos])


def predecir(arbol: Nodo, x: np.ndarray) -> np.ndarray:
    """f(x) para todo el arreglo x (siempre devuelve un arreglo de la misma forma)."""
    with np.errstate(all="ignore"):
        return np.broadcast_to(np.asarray(evaluar(arbol, x), dtype=float), x.shape)


# ================================================================== metricas
METRICAS = ("RMSE", "MSE", "WMSE", "1 - R²")


def metricas(y: np.ndarray, yhat: np.ndarray) -> dict:
    """RMSE, MSE, WMSE = sum|y-yh|^2 / sum|y|^2  y  R2 (como en la pizarra)."""
    if not np.all(np.isfinite(yhat)):
        return {"RMSE": INF, "MSE": INF, "WMSE": INF, "R2": -INF}
    with np.errstate(all="ignore"):
        r = y - yhat
        sse = float(np.sum(r * r))
        mse = sse / len(y)
        sy2 = float(np.sum(y * y))
        sst = float(np.sum((y - y.mean()) ** 2))
        return {"RMSE": math.sqrt(mse) if math.isfinite(mse) else INF,
                "MSE": mse,
                "WMSE": sse / sy2 if sy2 > 0 else INF,
                "R2": 1.0 - sse / sst if sst > 0 else (1.0 if sse == 0 else -INF)}


def _error_de(m: dict, metrica: str) -> float:
    v = (1.0 - m["R2"]) if metrica == "1 - R²" else m[metrica]
    return v if math.isfinite(v) else INF


class Individuo:
    """Un arbol ya evaluado: error segun la metrica elegida + todas las metricas."""
    __slots__ = ("arbol", "error", "m", "tam")

    def __init__(self, arbol: Nodo, x, y, metrica: str):
        self.arbol = arbol
        self.tam = tamano(arbol)
        self.m = metricas(y, predecir(arbol, x))
        self.error = _error_de(self.m, metrica)


# ======================================================== generacion aleatoria
def _constante(rng: random.Random, rango: float) -> float:
    return round(rng.uniform(-rango, rango), 2)


def _hoja(rng, rango) -> Nodo:
    return Nodo("x") if rng.random() < 0.5 else Nodo(_constante(rng, rango))


def generar(rng, prof_max: int, metodo: str, rango: float, nivel: int = 0) -> Nodo:
    """Arbol aleatorio. metodo 'full' (todas las ramas llegan a prof_max) o 'grow'."""
    if nivel >= prof_max:
        return _hoja(rng, rango)
    if metodo == "grow" and nivel > 0 and rng.random() < 0.3:
        return _hoja(rng, rango)
    binario = rng.random() < 0.6
    nombre = rng.choice(list(BINARIOS if binario else UNARIOS))
    return Nodo(nombre, [generar(rng, prof_max, metodo, rango, nivel + 1)
                         for _ in range(2 if binario else 1)])


# ==================================================================== cruza
def _listar(raiz: Nodo):
    """[(nodo, padre, indice_en_padre, profundidad)] en preorden."""
    res = []

    def rec(n, padre, idx, prof):
        res.append((n, padre, idx, prof))
        for i, h in enumerate(n.hijos):
            rec(h, n, i, prof + 1)

    rec(raiz, None, -1, 0)
    return res


def _elegir(lista, rng):
    """80 % de las veces elige un nodo interno (operador), si hay."""
    internos = [t for t in lista if t[0].hijos]
    if internos and rng.random() < 0.8:
        return rng.choice(internos)
    return rng.choice(lista)


def cruzar(a: Nodo, b: Nodo, prof_max: int, rng, intentos: int = 10):
    """Cruza de subarboles. Devuelve dos hijos nuevos con altura <= prof_max."""
    a, b = a.copiar(), b.copiar()
    la, lb = _listar(a), _listar(b)
    for _ in range(intentos):
        na, pa, ia, da = _elegir(la, rng)
        nb, pb, ib, db = _elegir(lb, rng)
        if da + altura(nb) <= prof_max and db + altura(na) <= prof_max:
            if pa is None:
                a = nb
            else:
                pa.hijos[ia] = nb
            if pb is None:
                b = na
            else:
                pb.hijos[ib] = na
            break
    return a, b


# ================================================================ mutacion
def _perturbar(v: float, rng) -> float:
    """Ajuste gaussiano con escala aleatoria entre 1e-5 y 1 (x magnitud)."""
    return v + rng.gauss(0, 1) * 10 ** rng.uniform(-5, 0) * max(1.0, abs(v))


def mutar(n: Nodo, p: float, prof_max: int, rng, rango: float, nivel: int = 0) -> Nodo:
    """Muta CADA nodo con probabilidad p (0-1). Trabaja sobre una copia."""
    if rng.random() < p:
        r = rng.random()
        if not n.hijos:
            if isinstance(n.valor, float):
                if r < 0.7:
                    n.valor = _perturbar(n.valor, rng)
                elif r < 0.9:
                    n.valor = _constante(rng, rango)
                else:
                    return Nodo("x")
            elif r < 0.6:
                return Nodo(_constante(rng, rango))
            else:
                return generar(rng, min(2, prof_max - nivel), "grow", rango)
        else:
            if r < 0.75:                                   # cambia el operador
                grupo = BINARIOS if len(n.hijos) == 2 else UNARIOS
                otros = [o for o in grupo if o != n.valor]
                if otros:
                    n.valor = rng.choice(otros)
            else:                                          # reemplaza el subarbol
                return generar(rng, min(3, prof_max - nivel), "grow", rango)
    for i, h in enumerate(n.hijos):
        n.hijos[i] = mutar(h, p, prof_max, rng, rango, nivel + 1)
    return n


# ================================================================== evolucion
@dataclass
class Parametros:
    poblacion: int = 100
    generaciones: int = 200
    profundidad: int = 6          # altura maxima del arbol
    elitismo: float = 5.0         # % de mejores que pasan intactos
    mutacion: float = 2.0         # % de probabilidad por nodo (0-5)
    cruza: float = 80.0           # % de parejas que se cruzan
    error: float = 0.01           # se detiene si el mejor error <= este valor
    metrica: str = "RMSE"         # RMSE | MSE | WMSE | 1 - R²
    torneo: int = 3
    semilla: int | None = None

    def validar(self) -> None:
        if self.poblacion < 2:
            raise ValueError("La poblacion debe ser al menos 2.")
        if self.generaciones < 0:
            raise ValueError("Las generaciones no pueden ser negativas.")
        if self.profundidad < 1:
            raise ValueError("La profundidad maxima debe ser al menos 1.")
        for nombre in ("elitismo", "mutacion", "cruza"):
            if not 0 <= getattr(self, nombre) <= 100:
                raise ValueError(f"{nombre} debe estar entre 0 y 100 %.")
        if self.metrica not in METRICAS:
            raise ValueError(f"Metrica desconocida: {self.metrica}")
        if self.torneo < 1:
            raise ValueError("El torneo debe ser al menos 1.")


@dataclass
class Estado:
    gen: int
    mejor: Individuo
    error_mediano: float          # mediana de la poblacion (solo errores finitos)
    validos: int                  # individuos con error finito
    segundos: float
    fin: str | None = None        # motivo de parada (None = sigue)


def cargar_csv(ruta: str):
    """Lee columnas x,y (con o sin encabezado; separador , ; o tabulador)."""
    xs, ys = [], []
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        lineas = f.read().splitlines()
    primera = next((l for l in lineas if l.strip()), "")
    sep = ";" if ";" in primera else "\t" if "\t" in primera else ","
    for fila in csv.reader(lineas, delimiter=sep):
        try:
            xs.append(float(fila[0].replace(",", ".")))
            ys.append(float(fila[1].replace(",", ".")))
        except (ValueError, IndexError):
            continue                                       # encabezado o fila invalida
    if len(xs) < 3:
        raise ValueError("El CSV necesita al menos 3 filas numericas con columnas x,y.")
    x, y = np.array(xs), np.array(ys)
    orden = np.argsort(x, kind="stable")
    return x[orden], y[orden]


def evolucionar(x, y, p: Parametros, detener: Callable[[], bool] | None = None) -> Iterator[Estado]:
    """Generador: produce un Estado por generacion (la 0 es la poblacion inicial)."""
    p.validar()
    rng = random.Random(p.semilla)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rango = max(10.0, float(math.ceil(np.max(np.abs(y)))))   # rango de constantes iniciales
    pm, pc = p.mutacion / 100.0, p.cruza / 100.0
    n_elite = min(p.poblacion, int(p.poblacion * p.elitismo / 100.0 + 0.5))
    if p.elitismo > 0:
        n_elite = max(1, n_elite)

    def nuevo(arbol):
        return Individuo(arbol, x, y, p.metrica)

    # Poblacion inicial: ramped half-and-half (alturas 2..max, mitad full / mitad grow)
    alturas = list(range(min(2, p.profundidad), p.profundidad + 1))
    pob = [nuevo(generar(rng, alturas[i % len(alturas)],
                         "full" if (i // len(alturas)) % 2 == 0 else "grow", rango))
           for i in range(p.poblacion)]

    def torneo():
        k = min(p.torneo, len(pob))
        return min(rng.sample(pob, k), key=lambda i: (i.error, i.tam))

    t0 = time.time()
    for gen in range(p.generaciones + 1):
        pob.sort(key=lambda i: (i.error, i.tam))
        mejor = pob[0]
        finitos = [i.error for i in pob if math.isfinite(i.error)]
        mediana = float(np.median(finitos)) if finitos else math.nan

        fin = None
        if mejor.error <= p.error:
            fin = "error objetivo alcanzado"
        elif gen >= p.generaciones:
            fin = "generaciones completadas"
        elif detener is not None and detener():
            fin = "detenido por el usuario"
        yield Estado(gen, mejor, mediana, len(finitos), time.time() - t0, fin)
        if fin:
            return

        siguiente = pob[:n_elite]                            # elitismo: pasan intactos
        while len(siguiente) < p.poblacion:
            a, b = torneo(), torneo()
            if rng.random() < pc:
                h1, h2 = cruzar(a.arbol, b.arbol, p.profundidad, rng)
            else:
                h1, h2 = a.arbol.copiar(), b.arbol.copiar()
            for h in (h1, h2):
                if len(siguiente) >= p.poblacion:
                    break
                siguiente.append(nuevo(mutar(h, pm, p.profundidad, rng, rango)))
        pob = siguiente


if __name__ == "__main__":                                   # prueba rapida
    import sys
    x, y = cargar_csv(sys.argv[1] if len(sys.argv) > 1 else "puntos.csv")
    for e in evolucionar(x, y, Parametros(generaciones=30)):
        if e.gen % 5 == 0 or e.fin:
            print(f"gen {e.gen:4d}  RMSE={e.mejor.error:.4f}  R2={e.mejor.m['R2']:.4f}  "
                  f"{a_texto(e.mejor.arbol)}")
