"""
evolutivo_qt.py  -  Interfaz (PyQt6) del motor evolutivo de regresion_simbolica.py

Ejecutar:  python evolutivo_qt.py [puntos.csv]
Instalar:  pip install PyQt6 numpy matplotlib

Flujo: cargar CSV (x,y) -> ajustar parametros -> Iniciar. Cada N generaciones se
guarda una "captura" del mejor individuo; el slider y la tabla de la derecha
permiten volver a cualquier captura (curva, arbol, ecuacion y metricas).
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QSplitter, QLabel, QDoubleSpinBox, QSpinBox, QPushButton, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QSlider,
    QProgressBar, QFileDialog, QMessageBox,
)

from regresion_simbolica import (
    METRICAS, Parametros, a_texto, altura, cargar_csv, evolucionar, predecir, tamano,
)

GRIS, ROJO, NEGRO = "#9a9a9a", "#d62728", "#111111"
COLOR_HOJA, COLOR_OPERADOR = "#d8f0d8", "#cfe2ff"        # mismos colores que arbol.py


# ================================================================ arbol
def dibujar_arbol(ax, raiz):
    pos, cont = {}, [0]

    def colocar(n, prof):                                # x = promedio de los hijos
        if not n.hijos:
            x = cont[0]
            cont[0] += 1
        else:
            xs = [colocar(h, prof + 1) for h in n.hijos]
            x = sum(xs) / len(xs)
        pos[id(n)] = (x, -prof)
        return x

    colocar(raiz, 0)
    total = tamano(raiz)
    fs = 10 if total <= 15 else 8 if total <= 31 else 6 if total <= 63 else 4.5

    def aristas(n):
        x, y = pos[id(n)]
        for h in n.hijos:
            hx, hy = pos[id(h)]
            ax.plot([x, hx], [y, hy], color="gray", lw=1, zorder=1)
            aristas(h)

    def nodos(n):
        x, y = pos[id(n)]
        etiqueta = f"{n.valor:.4g}" if isinstance(n.valor, float) else n.valor
        ax.text(x, y, etiqueta, ha="center", va="center", fontsize=fs, fontweight="bold",
                zorder=2, bbox=dict(boxstyle="round,pad=0.25", lw=0.8, ec="black",
                                    fc=COLOR_OPERADOR if n.hijos else COLOR_HOJA))
        for h in n.hijos:
            nodos(h)

    aristas(raiz)
    nodos(raiz)
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    ax.set_title(f"Árbol del mejor (altura {altura(raiz)}, {total} nodos)")
    ax.axis("off")


# =============================================================== hilo
class Trabajador(QThread):
    """Corre el motor fuera del hilo de la interfaz para que no se congele."""
    generacion = pyqtSignal(int, float, float)      # gen, mejor error, mediana
    instantanea = pyqtSignal(object)                # captura cada N generaciones
    terminado = pyqtSignal(str)

    def __init__(self, x, y, params, cada):
        super().__init__()
        self.x, self.y, self.params, self.cada = x, y, params, cada
        self._parar = False

    def parar(self):
        self._parar = True

    def run(self):
        motivo = "terminado"
        try:
            for e in evolucionar(self.x, self.y, self.params, detener=lambda: self._parar):
                self.generacion.emit(e.gen, e.mejor.error, e.error_mediano)
                if e.gen % self.cada == 0 or e.fin:
                    self.instantanea.emit({"gen": e.gen, "arbol": e.mejor.arbol,
                                           "m": e.mejor.m, "error": e.mejor.error})
                if e.fin:
                    motivo = e.fin
        except Exception as ex:                      # muestra el error en la ventana
            motivo = f"error: {ex}"
        self.terminado.emit(motivo)


# ============================================================ ventana
class Ventana(QMainWindow):
    def __init__(self, ruta=None):
        super().__init__()
        self.setWindowTitle("Regresión simbólica evolutiva")
        self.resize(1450, 880)

        self.x = self.y = None
        self.ylim = (-1.0, 1.0)
        self.hilo = None
        self.snaps = []                              # capturas del mejor individuo
        self.h_gen, self.h_mejor, self.h_med = [], [], []
        self.metrica, self.total = "RMSE", 0

        # ---------- parametros
        self.b_csv = QPushButton("Cargar CSV…")
        self.b_csv.clicked.connect(self.elegir_csv)
        self.lbl_csv = QLabel("Sin datos: carga un CSV con columnas x,y")
        self.b_inicio = QPushButton("▶ Iniciar")
        self.b_inicio.setEnabled(False)
        self.b_inicio.clicked.connect(self.iniciar)
        self.b_stop = QPushButton("■ Detener")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(lambda: self.hilo and self.hilo.parar())

        self.sp_pob = self._int(2, 5000, 100, "Individuos por generación")
        self.sp_gen = self._int(1, 100000, 200, "Máximo de generaciones")
        self.sp_prof = self._int(1, 12, 6, "Altura máxima del árbol (un solo nodo = 0)")
        self.sp_elit = self._dbl(0, 50, 5, 1, 1, "% de los mejores que pasan intactos a la siguiente generación")
        self.sp_cruza = self._dbl(0, 100, 80, 5, 1, "% de parejas de padres que intercambian subárboles")
        self.sp_mut = self._dbl(0, 5, 2, 0.1, 2, "Probabilidad de mutar CADA nodo (0 a 5 %)")
        self.sp_err = self._dbl(0, 1e12, 0.01, 0.01, 6, "Se detiene cuando el mejor error baja de este valor")
        self.cb_met = QComboBox()
        self.cb_met.addItems(METRICAS)
        self.cb_met.setToolTip("Métrica que se minimiza (R² se minimiza como 1 − R²)")
        self.sp_torneo = self._int(1, 50, 3, "Participantes en cada torneo de selección")
        self.sp_cada = self._int(1, 10000, 10, "Cada cuántas generaciones se guarda una captura")

        self.controles = [self.b_csv, self.sp_pob, self.sp_gen, self.sp_prof, self.sp_elit,
                          self.sp_cruza, self.sp_mut, self.sp_err, self.cb_met,
                          self.sp_torneo, self.sp_cada]

        top = QHBoxLayout()
        top.addWidget(self.b_csv)
        top.addWidget(self.lbl_csv, 1)
        top.addWidget(self.b_inicio)
        top.addWidget(self.b_stop)

        campos = [("Población", self.sp_pob), ("Generaciones", self.sp_gen),
                  ("Altura máx.", self.sp_prof), ("Elitismo", self.sp_elit),
                  ("Cruza", self.sp_cruza), ("Mutación", self.sp_mut),
                  ("Error objetivo", self.sp_err), ("Métrica", self.cb_met),
                  ("Torneo", self.sp_torneo), ("Captura cada", self.sp_cada)]
        grid = QGridLayout()
        for k, (texto, w) in enumerate(campos):
            fila, col = divmod(k, 5)
            grid.addWidget(QLabel(texto + ":"), fila, col * 2, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(w, fila, col * 2 + 1)
        grid.setColumnStretch(10, 1)

        # ---------- graficas
        self.fig = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasQTAgg(self.fig)
        izq = QWidget()
        li = QVBoxLayout(izq)
        li.setContentsMargins(0, 0, 0, 0)
        li.addWidget(NavigationToolbar2QT(self.canvas, self))
        li.addWidget(self.canvas, 1)

        # ---------- historial de capturas
        self.tabla = QTableWidget(0, 4)
        self.tabla.setHorizontalHeaderLabels(["Gen", "Error", "R²", "Ecuación"])
        self.tabla.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabla.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tabla.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tabla.verticalHeader().setVisible(False)
        cab = self.tabla.horizontalHeader()
        for j in range(3):
            cab.setSectionResizeMode(j, QHeaderView.ResizeMode.ResizeToContents)
        cab.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tabla.setMinimumWidth(380)
        self.tabla.cellClicked.connect(lambda fila, _c: self.seleccionar(fila))

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(izq)
        split.addWidget(self.tabla)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 2)

        # ---------- navegacion y estado
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.seleccionar)
        self.lbl_pos = QLabel("Captura: –")
        nav = QHBoxLayout()
        nav.addWidget(self.lbl_pos)
        nav.addWidget(self.slider, 1)

        mono = "font-family: monospace; font-size: 13px;"
        self.lbl_info = QLabel("")
        self.lbl_info.setStyleSheet(mono)
        self.lbl_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_eq = QLabel("")
        self.lbl_eq.setStyleSheet(mono)
        self.lbl_eq.setWordWrap(True)
        self.lbl_eq.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.barra = QProgressBar()
        self.estado = QLabel("")

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(top)
        lay.addLayout(grid)
        lay.addWidget(split, 1)
        lay.addLayout(nav)
        lay.addWidget(self.lbl_info)
        lay.addWidget(self.lbl_eq)
        lay.addWidget(self.barra)
        lay.addWidget(self.estado)
        self.setCentralWidget(central)

        if ruta:
            self.cargar(ruta)

    # ------------------------------------------------------ utilidades
    @staticmethod
    def _int(lo, hi, valor, ayuda):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(valor)
        s.setToolTip(ayuda)
        return s

    @staticmethod
    def _dbl(lo, hi, valor, paso, dec, ayuda):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(paso)
        s.setValue(valor)
        s.setToolTip(ayuda)
        if hi <= 100:
            s.setSuffix(" %")
        return s

    def _bloquear(self, corriendo):
        for w in self.controles:
            w.setEnabled(not corriendo)
        self.b_inicio.setEnabled(not corriendo and self.x is not None)
        self.b_stop.setEnabled(corriendo)

    # ------------------------------------------------------------ CSV
    def elegir_csv(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Cargar CSV", "",
                                              "CSV (*.csv *.txt);;Todos los archivos (*)")
        if ruta:
            self.cargar(ruta)

    def cargar(self, ruta):
        try:
            x, y = cargar_csv(ruta)
        except Exception as e:
            QMessageBox.warning(self, "CSV", f"No se pudo leer el CSV:\n{e}")
            return
        self.x, self.y = x, y
        lo, hi = float(y.min()), float(y.max())
        pad = 0.15 * ((hi - lo) or 1.0)
        self.ylim = (lo - pad, hi + pad)
        self.lbl_csv.setText(f"{ruta}  ·  {len(x)} puntos  ·  x ∈ [{x[0]:g}, {x[-1]:g}]  ·  "
                             f"y ∈ [{lo:.4g}, {hi:.4g}]")
        self.limpiar()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.plot(x, y, ".", ms=1.5 if len(x) > 3000 else 4, color=GRIS)
        ax.set_ylim(*self.ylim)
        ax.grid(alpha=0.3)
        ax.set_title("Datos cargados")
        self.canvas.draw_idle()
        self.b_inicio.setEnabled(True)

    def limpiar(self):
        self.snaps.clear()
        self.h_gen.clear()
        self.h_mejor.clear()
        self.h_med.clear()
        self.tabla.setRowCount(0)
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(False)
        self.lbl_pos.setText("Captura: –")
        self.lbl_info.setText("")
        self.lbl_eq.setText("")
        self.estado.setText("")
        self.barra.setValue(0)

    # ------------------------------------------------------ ejecucion
    def iniciar(self):
        if self.x is None or (self.hilo is not None and self.hilo.isRunning()):
            return
        p = Parametros(poblacion=self.sp_pob.value(), generaciones=self.sp_gen.value(),
                       profundidad=self.sp_prof.value(), elitismo=self.sp_elit.value(),
                       mutacion=self.sp_mut.value(), cruza=self.sp_cruza.value(),
                       error=self.sp_err.value(), metrica=self.cb_met.currentText(),
                       torneo=self.sp_torneo.value())
        try:
            p.validar()
        except ValueError as e:
            QMessageBox.warning(self, "Parámetros", str(e))
            return
        self.metrica, self.total = p.metrica, p.generaciones
        self.limpiar()
        self.barra.setRange(0, max(1, p.generaciones))
        self._bloquear(True)
        self.hilo = Trabajador(self.x, self.y, p, self.sp_cada.value())
        self.hilo.generacion.connect(self.al_generacion)
        self.hilo.instantanea.connect(self.al_instantanea)
        self.hilo.terminado.connect(self.al_terminar)
        self.hilo.start()

    def al_generacion(self, gen, mejor, mediana):
        self.h_gen.append(gen)
        self.h_mejor.append(mejor)
        self.h_med.append(mediana)
        self.barra.setValue(gen)
        self.estado.setText(f"Generación {gen}/{self.total}  ·  mejor {self.metrica} = "
                            f"{mejor:.6g}  ·  mediana de la población = {mediana:.4g}")

    def al_instantanea(self, s):
        self.snaps.append(s)
        i = len(self.snaps) - 1
        textos = [str(s["gen"]), f"{s['error']:.6g}", f"{s['m']['R2']:.4f}", a_texto(s["arbol"])]
        self.tabla.insertRow(i)
        for j, t in enumerate(textos):
            it = QTableWidgetItem(t)
            if j < 3:
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it.setToolTip(textos[3])
            self.tabla.setItem(i, j, it)
        self.slider.blockSignals(True)
        self.slider.setRange(0, i)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.seleccionar(i)                          # sigue la evolucion en vivo

    def al_terminar(self, motivo):
        if self.hilo is not None:
            self.hilo.wait()
        self._bloquear(False)
        self.estado.setText(self.estado.text() + f"   —   FIN: {motivo}")

    def closeEvent(self, evento):
        if self.hilo is not None and self.hilo.isRunning():
            self.hilo.parar()
            self.hilo.wait()
        super().closeEvent(evento)

    # ----------------------------------------------------------- dibujo
    def seleccionar(self, i):
        if not self.snaps:
            return
        i = max(0, min(int(i), len(self.snaps) - 1))
        self.slider.blockSignals(True)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        self.tabla.blockSignals(True)
        self.tabla.selectRow(i)
        self.tabla.blockSignals(False)
        self.tabla.scrollToItem(self.tabla.item(i, 0))
        self.lbl_pos.setText(f"Captura {i + 1}/{len(self.snaps)}")
        self.mostrar(self.snaps[i])

    def mostrar(self, s):
        arbol, m = s["arbol"], s["m"]
        yp = np.array(predecir(arbol, self.x), dtype=float)
        yp[~np.isfinite(yp)] = np.nan

        self.fig.clear()
        gs = self.fig.add_gridspec(2, 2, width_ratios=[3, 2], height_ratios=[3, 2])
        ax1 = self.fig.add_subplot(gs[0, 0])
        ax2 = self.fig.add_subplot(gs[1, 0])
        ax3 = self.fig.add_subplot(gs[:, 1])

        # ajuste: datos del CSV vs curva del mejor individuo de esa captura
        ax1.plot(self.x, self.y, ".", ms=1.5 if len(self.x) > 3000 else 4, color=GRIS,
                 label="datos (CSV)")
        ax1.plot(self.x, yp, "-", lw=1.2, color=ROJO, label=f"mejor de la gen {s['gen']}")
        ax1.set_ylim(*self.ylim)
        ax1.grid(alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8, markerscale=5)
        ax1.set_title(f"Ajuste · gen {s['gen']} · {self.metrica} = {s['error']:.4g} · "
                      f"R² = {m['R2']:.4f}", fontsize=10)

        # convergencia: mejor y mediana de la poblacion por generacion
        g = np.array(self.h_gen)
        mejor = np.array(self.h_mejor, dtype=float)
        med = np.array(self.h_med, dtype=float)
        mejor[~np.isfinite(mejor)] = np.nan
        med[~np.isfinite(med)] = np.nan
        ax2.plot(g, med, color=GRIS, lw=1.2, label="mediana de la población")
        ax2.plot(g, mejor, color=ROJO, lw=1.8, label="mejor")
        sg = [t["gen"] for t in self.snaps if np.isfinite(t["error"])]
        se = [t["error"] for t in self.snaps if np.isfinite(t["error"])]
        ax2.plot(sg, se, "o", ms=4, color=ROJO)
        ax2.axvline(s["gen"], color=NEGRO, ls="--", lw=1)
        positivos = np.concatenate([mejor, med])
        positivos = positivos[np.isfinite(positivos)]
        if positivos.size and positivos.min() > 0:
            ax2.set_yscale("log")
        ax2.grid(alpha=0.3)
        ax2.set_xlabel("generación")
        ax2.set_ylabel(self.metrica)
        ax2.legend(loc="upper right", fontsize=8)
        ax2.set_title("Convergencia (● = capturas)", fontsize=10)

        dibujar_arbol(ax3, arbol)
        self.fig.tight_layout()
        self.canvas.draw_idle()

        self.lbl_info.setText(
            f"Gen {s['gen']}   RMSE {m['RMSE']:.6g}   MSE {m['MSE']:.6g}   "
            f"WMSE {m['WMSE']:.6g}   R² {m['R2']:.6f}")
        self.lbl_eq.setText(f"f(x) = {a_texto(arbol)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Ventana(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())
