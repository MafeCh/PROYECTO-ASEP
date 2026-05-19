"""
╔══════════════════════════════════════════════════════════════════════╗
║  ANÁLISIS DE SISTEMAS ELÉCTRICOS DE POTENCIA — PROYECTO ASEP 2026   ║
║  Escuela Colombiana de Ingeniería Julio Garavito                     ║
║                                                                      ║
║  VERSIÓN FINAL CON MÓDULO DE FALLAS SIMPLIFICADO                    ║
║                                                                      ║
║  Módulos implementados:                                              ║
║   1. Flujo de potencia    — Newton-Raphson (todos los casos)         ║
║   2. Fallas simétricas    — Selección interactiva con V_pre/V_post  ║
║   3. Despacho económico   — Integrado con re-optimización            ║
║   4. Menú interactivo     — Terminal CLI                             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import copy
import numpy as np
import pandas as pd
import os
import sys
import matplotlib
# Backend automático: prueba entornos gráficos disponibles en orden de preferencia
def _configurar_backend():
    for backend in ('TkAgg', 'Qt5Agg', 'Qt6Agg', 'WxAgg', 'Agg'):
        try:
            matplotlib.use(backend)
            import matplotlib.pyplot as _plt
            if backend != 'Agg':
                _plt.figure()
                _plt.close()
            return backend
        except Exception:
            continue
    return 'Agg'
_backend_usado = _configurar_backend()
import matplotlib.pyplot as plt

# ────────────────────────────────────────────────────────────
#  CONSTANTES GLOBALES
# ────────────────────────────────────────────────────────────
N_BUS  = 28
S_BASE = 150.0   # MVA
FREQ   = 60.0    # Hz
OMEGA  = 2 * np.pi * FREQ

LCOE_SOLAR_USD_MWH = 30.0

# Nodos de inyección solar por subcaso (base-0)
NODOS_PANEL = {'A': 8, 'B': 20, 'C': 23}
SOLAR_MW    = 100.0

# Voltajes base por nodo (kV)
VBASE_KV = [400, 400, 400, 230, 230, 230, 230, 230, 230, 230, 230, 230, 230,
            138, 138, 138, 115, 115, 115, 138, 138, 138, 138, 138, 138, 
            16.5, 16.5, 13.8]

# Parámetros de generadores extendidos
GENERADORES = {
    25: {'nombre': 'TZU(16.5)-1',  'Xdpp': 0.1782, 'Xdp': 0.24,  'Xd': 1.10,
         'Tdpp': 0.035, 'Tdp': 1.05, 'S_mach': 225,   'n_units': 2,
         'Pmin': 0,  'Pmax': 320, 'a0': 100, 'a1': 5.0,  'a2': 0.010},
    26: {'nombre': 'TZU(16.5)-2',  'Xdpp': 0.1675, 'Xdp': 0.23,  'Xd': 1.05,
         'Tdpp': 0.032, 'Tdp': 1.00, 'S_mach': 213,   'n_units': 2,
         'Pmin': 0,  'Pmax': 320, 'a0': 120, 'a1': 5.5,  'a2': 0.012},
    27: {'nombre': 'TZU(13.5)',    'Xdpp': 0.1780, 'Xdp': 0.25,  'Xd': 1.15,
         'Tdpp': 0.038, 'Tdp': 1.10, 'S_mach': 101.8, 'n_units': 2,
         'Pmin': 0,  'Pmax': 160, 'a0':  80, 'a1': 6.0,  'a2': 0.015},
}

# Nota: STN (YAR) actúa como Slack y NO se optimiza en el despacho económico

# ────────────────────────────────────────────────────────────
#  BRANCHDATA
# ────────────────────────────────────────────────────────────
BRANCHDATA = np.array([
    # ── LÍNEAS ──────────────────────────────────────────────
    [ 4,  6, 0.00288, 0.0252,  0.0004396,   494, 0,0,0.0,0,1,-360,360],
    [ 6, 13, 0.00126, 0.01180, 0.00086211, 1061, 0,0,0.0,0,1,-360,360],
    [ 6, 13, 0.00126, 0.01182, 0.00086211, 1061, 0,0,0.0,0,1,-360,360],
    [ 7,  4, 0.00145, 0.01214, 0.0001195,   494, 0,0,0.0,0,1,-360,360],
    [ 7,  4, 0.00145, 0.01209, 0.00012007,  494, 0,0,0.0,0,1,-360,360],
    [ 9, 10, 0.00600, 0.00345, 0.00001449,  433, 0,0,0.0,0,1,-360,360],
    [ 7,  8, 0.00050, 0.02125, 0.00049624,  433, 0,0,0.0,0,1,-360,360],
    [ 7,  8, 0.00050, 0.02125, 0.00049624,  433, 0,0,0.0,0,1,-360,360],
    [ 6, 12, 0.00151, 0.01264, 0.00018253,  494, 0,0,0.0,0,1,-360,360],
    [ 8, 11, 0.00211, 0.01764, 0.00025566,  494, 0,0,0.0,0,1,-360,360],
    [ 8, 11, 0.00211, 0.01764, 0.00025566,  494, 0,0,0.0,0,1,-360,360],
    [10, 11, 0.00454, 0.03793, 0.00118240,  494, 0,0,0.0,0,1,-360,360],
    [ 4,  5, 0.00182, 0.01517, 0.00018918,  494, 0,0,0.0,0,1,-360,360],
    [12, 13, 0.00392, 0.03069, 0.00154359, 1061, 0,0,0.0,0,1,-360,360],
    [12, 13, 0.00392, 0.03069, 0.00154359, 1061, 0,0,0.0,0,1,-360,360],
    [ 2,  3, 0.00089, 0.01190, 0.00516983,  876, 0,0,0.0,0,1,-360,360],
    [ 2,  3, 0.00089, 0.01188, 0.00515215,  876, 0,0,0.0,0,1,-360,360],
    [ 1,  2, 0.00894, 0.12441, 0.00000000, 1156, 0,0,0.0,0,1,-360,360],
    [ 1,  2, 0.00894, 0.12441, 0.00000000, 1156, 0,0,0.0,0,1,-360,360],
    [ 1,  2, 0.00819, 0.11670, 0.00000000, 1610, 0,0,0.0,0,1,-360,360],
    # ── TRANSFORMADORES ────────────────────────────────────
    [ 3,  4, 0.0, 0.04800, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [ 3,  4, 0.0, 0.04810, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [ 3,  4, 0.0, 0.04840, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [ 4, 21, 0.0, 0.05599, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [ 4, 21, 0.0, 0.05617, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [12, 14, 0.0, 0.03005, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [12, 15, 0.0, 0.03005, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [12, 16, 0.0, 0.05581, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [ 6, 23, 0.0, 0.03000, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [ 6, 24, 0.0, 0.02995, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [ 6, 25, 0.0, 0.02995, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [ 9, 20, 0.0, 0.05594, 0.0,  333, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.05340, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.04780, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.05010, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.05000, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.05020, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.05010, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.04330, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.04940, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11,  2, 0.0, 0.04390, 0.0,  150, 0,0,1.0,0,1,-360,360],
    [11, 17, 0.0, 0.05770, 0.0,  200, 0,0,1.0,0,1,-360,360],
    [11, 18, 0.0, 0.05752, 0.0,  200, 0,0,1.0,0,1,-360,360],
    [11, 19, 0.0, 0.05805, 0.0,  200, 0,0,1.0,0,1,-360,360],
    [13, 26, 0.0, 0.12177, 0.0,  245, 0,0,1.0,0,1,-360,360],
    [13, 26, 0.0, 0.12177, 0.0,  245, 0,0,1.0,0,1,-360,360],
    [13, 27, 0.0, 0.07023, 0.0,  240, 0,0,1.0,0,1,-360,360],
    [13, 27, 0.0, 0.07023, 0.0,  240, 0,0,1.0,0,1,-360,360],
    [13, 28, 0.0, 0.09273, 0.0,  200, 0,0,1.0,0,1,-360,360],
    [13, 28, 0.0, 0.09273, 0.0,  200, 0,0,1.0,0,1,-360,360],
    [ 5, 22, 0.0, 0.03009, 0.0,  333, 0,0,1.0,0,1,-360,360],
])

BRANCH_NAMES = [
    'PAL-CUA','PAL-TZU I','PAL-TZU II','PEO-CUA I','PEO-CUA II','PNTIG-PNTPI',
    'PNTPAL-PE0 I','PNTPAL-PE0 II','RIN-PAL','TAB-PNTPAL I','TAB-PNTPAL II',
    'TAB-PNTIG','TRI-CUA','TZU-RIN I','TZU-RIN II','TAB-CUA I','TAB-CUA II',
    'YAR-TAB I','YAR-TAB II','YAR-TAB III',
    'CUA TX-1A','CUA TX-1B','CUA TX-1C','CUA TX-1 230/138','CUA TX-2 230/138',
    'RIN TX-1','RIN TX-2','RIN TX-3','PAL TX-1','PAL TX-2','PAL TX-3',
    'PNTPI TX-1','TAB TX-1T','TAB TX-1S','TAB TX-1R','TAB TX-2T','TAB TX-2S',
    'TAB TX-2R','TAB TX-3T','TAB TX-3S','TAB TX-3R','TAB TX-1 230/115',
    'TAB TX-2 230/115','TAB TX-3 230/115','TZU TX-4','TZU TX-5','TZU TX-7',
    'TZU TX-8','TZU TX-10','TZU TX-11','TRI TX-5 230/138',
]


# ============================================================
#  CLASE SISTEMA DE POTENCIA
# ============================================================
class SistemaPotencia:

    def __init__(self):
        self._reset()

    def _reset(self):
        self.num_nodos = N_BUS
        self.Ybus   = np.zeros((N_BUS, N_BUS), dtype=complex)
        self.Zbus   = None
        self.V      = np.ones(N_BUS)
        self.delta  = np.zeros(N_BUS)
        self.P_esp  = np.zeros(N_BUS)
        self.Q_esp  = np.zeros(N_BUS)
        self.slack_buses = []
        self.pv_buses    = []
        self.pq_buses    = []
        self.nombres = [f'N{k+1}' for k in range(N_BUS)]
        self.tipos   = ['PQ'] * N_BUS
        self.ramas   = []
        self.historial_errores = []
        self.Pg_raw = np.zeros(N_BUS)
        self.Pd_raw = np.zeros(N_BUS)
        self.Qg_raw = np.zeros(N_BUS)
        self.Qd_raw = np.zeros(N_BUS)
        self.hoja_nombre = ''
        self.convergio   = False
        self.P_calc      = np.zeros(N_BUS)
        self.Q_calc      = np.zeros(N_BUS)

    # ── Ybus modelo π ─────────────────────────────────────
    def construir_ybus(self):
        self.Ybus[:] = 0j
        self.ramas = []
        for k, row in enumerate(BRANCHDATA):
            f   = int(row[0])-1;  t = int(row[1])-1
            r   = row[2];         x = row[3];  b = row[4]
            tap = row[8] if row[8] != 0.0 else 1.0
            z   = r + 1j*x
            if abs(z) < 1e-12: continue
            y      = 1.0/z
            b_half = 1j*b/2
            tm2    = abs(tap)**2
            self.Ybus[f,f] += y/tm2 + b_half
            self.Ybus[t,t] += y     + b_half
            self.Ybus[f,t] -= y/np.conj(tap)
            self.Ybus[t,f] -= y/tap
            self.ramas.append({
                'fn': f, 'tn': t, 'y': y, 'b_half': b_half, 'tap': tap,
                'nombre': BRANCH_NAMES[k] if k < len(BRANCH_NAMES) else f'B{k}',
                'tipo': 'T' if abs(r)<1e-9 else 'L',
                'rateA': row[5],
            })

    # ── Zbus para fallas simétricas ───────────────────────
    def construir_zbus_fallas(self):
        Yf = np.zeros((N_BUS, N_BUS), dtype=complex)
        for row in BRANCHDATA:
            f=int(row[0])-1; t=int(row[1])-1
            r=row[2]; x=row[3]; tap=row[8] if row[8]!=0 else 1.0
            z=r+1j*x
            if abs(z)<1e-12: continue
            y=1/z; tm2=abs(tap)**2
            Yf[f,f]+=y/tm2; Yf[t,t]+=y
            Yf[f,t]-=y/np.conj(tap); Yf[t,f]-=y/tap
        for node, g in GENERADORES.items():
            X_sys = g['Xdpp'] * S_BASE / g['S_mach']
            X_eq  = X_sys / g['n_units']
            Yf[node, node] += 1/(1j*X_eq)
        self.Zbus = np.linalg.inv(Yf)

    # ── Helpers de lectura ────────────────────────────────
    def _to_float(self, v, d=0.0):
        try:
            return 0.0 if pd.isna(v) else float(str(v).replace(',', '.'))
        except: return d

    def _detectar_cols(self, cols):
        def f(names):
            for n in names:
                for i,c in enumerate(cols):
                    if str(c).strip()==n: return i
            return None
        return {
            'barra': f(['#Barra']),   'nom':   f(['NOMBRE']),
            'tipo':  f(['TYPE']),     'pg':    f(['Pg.p.u']),
            'pd':    f(['Pd.p.u']),   'qg':    f(['Qgp.u','Qg.p.u']),
            'qd':    f(['Qd.p.u']),   'v':     f(['V [kV].p.u','V[kV].p.u']),
            'delta': f(['δ']),
        }

    def procesar_hoja_caso(self, ruta, hoja='CASO(BASE)'):
        self.hoja_nombre = hoja
        df   = pd.read_excel(ruta, sheet_name=hoja, header=0)
        cols = list(df.columns)
        cm   = self._detectar_cols(cols)

        for _, fila in df.iterrows():
            rb = fila.iloc[cm['barra']]
            if pd.isna(rb): continue
            try:
                idx  = int(float(rb))-1
                tipo = str(fila.iloc[cm['tipo']]).strip().upper()
                self.tipos[idx] = tipo
                if pd.notna(fila.iloc[cm['nom']]):
                    self.nombres[idx] = str(fila.iloc[cm['nom']]).strip()

                Pg = self._to_float(fila.iloc[cm['pg']])
                Pd = self._to_float(fila.iloc[cm['pd']])
                Qg = self._to_float(fila.iloc[cm['qg']])
                Qd = self._to_float(fila.iloc[cm['qd']])

                self.Pg_raw[idx]=Pg; self.Pd_raw[idx]=Pd
                self.Qg_raw[idx]=Qg; self.Qd_raw[idx]=Qd
                self.P_esp[idx] = Pg-Pd
                self.Q_esp[idx] = Qg-Qd

                if   'SLACK' in tipo: self.slack_buses.append(idx)
                elif 'PV'    in tipo: self.pv_buses.append(idx)
                else:                 self.pq_buses.append(idx)

                v = self._to_float(fila.iloc[cm['v']], 1.0)
                if v>0.5: self.V[idx]=v
                self.delta[idx] = np.deg2rad(self._to_float(fila.iloc[cm['delta']], 0.0))
            except: continue

    # ── Tabla de datos de entrada ────────────────────────
    def mostrar_datos_entrada(self):
        sep = "─"*72
        print(f"\n{'═'*72}")
        print(f"  DATOS DE ENTRADA — {self.hoja_nombre}")
        print(f"{'═'*72}")
        print(f"  {'N':<4} {'Nombre':<14} {'Tipo':<7} "
              f"{'Pg(pu)':>9} {'Pd(pu)':>9} {'Qg(pu)':>9} {'Qd(pu)':>9} "
              f"{'Pesp(pu)':>10} {'Qesp(pu)':>10}")
        print(f"  {sep}")

        tm = {i:'Slack' for i in self.slack_buses}
        tm.update({i:'PV'    for i in self.pv_buses})
        tm.update({i:'PQ'    for i in self.pq_buses})

        for i in range(N_BUS):
            marca = " ◀ GD" if (self.Pg_raw[i] > 0 and tm.get(i,'PQ') == 'PQ') else ""
            print(f"  {i+1:<4} {self.nombres[i]:<14} {tm.get(i,'---'):<7} "
                  f"{self.Pg_raw[i]:>9.4f} {self.Pd_raw[i]:>9.4f} "
                  f"{self.Qg_raw[i]:>9.4f} {self.Qd_raw[i]:>9.4f} "
                  f"{self.P_esp[i]:>10.4f} {self.Q_esp[i]:>10.4f}{marca}")

        print(f"  {sep}")
        print(f"  {'TOTAL':<4} {'':<14} {'':<7} "
              f"{self.Pg_raw.sum():>9.4f} {self.Pd_raw.sum():>9.4f} "
              f"{self.Qg_raw.sum():>9.4f} {self.Qd_raw.sum():>9.4f}")
        print(f"  {'─'*72}\n")

    # ── Newton-Raphson ────────────────────────────────────
    def flujo_newton_raphson(self, max_iter=50, tol=1e-5, verbose=True):
        G,B = np.real(self.Ybus), np.imag(self.Ybus)
        nA = self.pv_buses+self.pq_buses
        nV = self.pq_buses
        nAn,nVn = len(nA),len(nV)
        self.historial_errores = []

        for it in range(max_iter):
            Pc=np.zeros(N_BUS); Qc=np.zeros(N_BUS)
            for i in range(N_BUS):
                for j in range(N_BUS):
                    th=self.delta[i]-self.delta[j]
                    Pc[i]+=self.V[i]*self.V[j]*(G[i,j]*np.cos(th)+B[i,j]*np.sin(th))
                    Qc[i]+=self.V[i]*self.V[j]*(G[i,j]*np.sin(th)-B[i,j]*np.cos(th))
            dP=(self.P_esp-Pc)[nA]; dQ=(self.Q_esp-Qc)[nV]
            M=np.concatenate([dP,dQ]); err=np.max(np.abs(M))
            self.historial_errores.append(err)
            if verbose: print(f"  Iter {it:2d}: err={err:.2e}")
            if err<tol:
                if verbose: print(f"\n  ✅ Convergencia en {it} iteraciones")
                self.P_calc=Pc; self.Q_calc=Qc; self.convergio=True; return True

            J1=np.zeros((nAn,nAn)); J2=np.zeros((nAn,nVn))
            J3=np.zeros((nVn,nAn)); J4=np.zeros((nVn,nVn))
            for ii,m in enumerate(nA):
                for jj,n in enumerate(nA):
                    if m==n: J1[ii,jj]=sum(self.V[m]*self.V[k]*(-G[m,k]*np.sin(self.delta[m]-self.delta[k])+B[m,k]*np.cos(self.delta[m]-self.delta[k])) for k in range(N_BUS) if k!=m)
                    else:    J1[ii,jj]=self.V[m]*self.V[n]*(G[m,n]*np.sin(self.delta[m]-self.delta[n])-B[m,n]*np.cos(self.delta[m]-self.delta[n]))
            for ii,m in enumerate(nA):
                for jj,n in enumerate(nV):
                    if m==n: J2[ii,jj]=sum(self.V[k]*(G[m,k]*np.cos(self.delta[m]-self.delta[k])+B[m,k]*np.sin(self.delta[m]-self.delta[k])) for k in range(N_BUS) if k!=m)+2*self.V[m]*G[m,m]
                    else:    J2[ii,jj]=self.V[m]*(G[m,n]*np.cos(self.delta[m]-self.delta[n])+B[m,n]*np.sin(self.delta[m]-self.delta[n]))
            for ii,m in enumerate(nV):
                for jj,n in enumerate(nA):
                    if m==n: J3[ii,jj]=sum(self.V[m]*self.V[k]*(G[m,k]*np.cos(self.delta[m]-self.delta[k])+B[m,k]*np.sin(self.delta[m]-self.delta[k])) for k in range(N_BUS) if k!=m)
                    else:    J3[ii,jj]=self.V[m]*self.V[n]*(-G[m,n]*np.cos(self.delta[m]-self.delta[n])-B[m,n]*np.sin(self.delta[m]-self.delta[n]))
            for ii,m in enumerate(nV):
                for jj,n in enumerate(nV):
                    if m==n: J4[ii,jj]=sum(self.V[k]*(G[m,k]*np.sin(self.delta[m]-self.delta[k])-B[m,k]*np.cos(self.delta[m]-self.delta[k])) for k in range(N_BUS) if k!=m)-2*self.V[m]*B[m,m]
                    else:    J4[ii,jj]=self.V[m]*(G[m,n]*np.sin(self.delta[m]-self.delta[n])-B[m,n]*np.cos(self.delta[m]-self.delta[n]))
            J=np.block([[J1,J2],[J3,J4]])
            try: X=np.linalg.solve(J,M)
            except: print("  [X] Jacobiana singular"); return False
            dd=np.clip(X[:nAn],-0.2,0.2); dv=np.clip(X[nAn:],-0.1,0.1)
            for k,n in enumerate(nA): self.delta[n]+=dd[k]
            for k,n in enumerate(nV): self.V[n]+=dv[k]

        print("  [!] No convergió"); return False

    # ── Flujos por rama ───────────────────────────────────
    def calcular_flujos_ramas(self):
        res = []
        for r in self.ramas:
            f,t,y,bh,tap = r['fn'],r['tn'],r['y'],r['b_half'],r['tap']
            Vi=self.V[f]*np.exp(1j*self.delta[f])
            Vj=self.V[t]*np.exp(1j*self.delta[t])
            I_ft=(Vi/tap-Vj)*y + Vi/tap*(bh*2)
            I_tf=(Vj-Vi/tap)*y + Vj*(bh*2)
            Sij=Vi*np.conj(I_ft); Sji=Vj*np.conj(I_tf); Sl=Sij+Sji
            res.append({**r,
                'Pij':Sij.real*S_BASE,'Qij':Sij.imag*S_BASE,
                'Pji':Sji.real*S_BASE,'Qji':Sji.imag*S_BASE,
                'Pl':Sl.real*S_BASE,'Ql':Sl.imag*S_BASE,
                'I_pu':abs(I_ft),'Vi':abs(Vi),'Vj':abs(Vj),
                'ai':np.rad2deg(self.delta[f]),'aj':np.rad2deg(self.delta[t]),
            })
        return res

    def _calcular_P(self):
        G,B=np.real(self.Ybus),np.imag(self.Ybus)
        Pc=np.zeros(N_BUS); Qc=np.zeros(N_BUS)
        for i in range(N_BUS):
            for j in range(N_BUS):
                th=self.delta[i]-self.delta[j]
                Pc[i]+=self.V[i]*self.V[j]*(G[i,j]*np.cos(th)+B[i,j]*np.sin(th))
                Qc[i]+=self.V[i]*self.V[j]*(G[i,j]*np.sin(th)-B[i,j]*np.cos(th))
        return Pc,Qc

    # ────────────────────────────────────────────────────────
    # MÓDULO 1: RESULTADOS FLUJO DE POTENCIA
    # ────────────────────────────────────────────────────────
    def mostrar_todo(self, ruta_excel):
        sep = "═"*72
        print(f"\n{sep}")
        print(f"  RESULTADOS — FLUJO DE POTENCIA — {self.hoja_nombre}")
        print(sep)

        Pc, Qc = self._calcular_P()
        tm = {i:'Slack' for i in self.slack_buses}
        tm.update({i:'PV' for i in self.pv_buses})
        tm.update({i:'PQ' for i in self.pq_buses})

        col_hdr = (f"  {'N':<3} {'Nombre':<14} {'Tp':<6} "
                   f"{'|V|(pu)':<9} {'δ(°)':<9} "
                   f"{'Pg_calc':>9} {'Pd':>9} "
                   f"{'Qg_calc':>9} {'Qd':>9}  {'CREG'}")
        col_units = (f"  {'':3} {'':14} {'':6} "
                     f"{'':9} {'':9} "
                     f"{'(MW)':>9} {'(MW)':>9} "
                     f"{'(MVAr)':>9} {'(MVAr)':>9}")
        divider = "  " + "─"*90

        print(f"\n{col_hdr}")
        print(col_units)
        print(divider)

        fuera = []
        for i in range(N_BUS):
            v   = self.V[i]
            ang = np.rad2deg(self.delta[i])
            Pg_c  = (Pc[i] + self.Pd_raw[i]) * S_BASE
            Qg_c  = (Qc[i] + self.Qd_raw[i]) * S_BASE
            Pd_mw = self.Pd_raw[i] * S_BASE
            Qd_mv = self.Qd_raw[i] * S_BASE
            creg = "✅ OK" if 0.95 <= v <= 1.05 else "⚠️ FUERA"
            if not (0.95 <= v <= 1.05):
                fuera.append(i+1)

            print(f"  {i+1:<3} {self.nombres[i]:<14} {tm.get(i,'---'):<6} "
                  f"{v:<9.4f} {ang:<9.4f} "
                  f"{Pg_c:>9.2f} {Pd_mw:>9.2f} "
                  f"{Qg_c:>9.2f} {Qd_mv:>9.2f}  {creg}")

        print(divider)
        if fuera:
            print(f"\n  [!] Nodos fuera del rango CREG (0.95–1.05 pu): {fuera}")
        else:
            print("\n  [✅] Todos los nodos dentro del rango CREG")

        res = self.calcular_flujos_ramas()
        print(f"\n  {'Rama':<18} {'Tp':<3} {'De→A':<7} {'Pij(MW)':>9} {'Qij':>10} "
              f"{'Pji(MW)':>9} {'Pperd':>8} {'|I|(pu)':>8} {'%Rate':>7}")
        print("  " + "─"*95)
        tP = tQ = 0.0
        for r in res:
            sm  = np.sqrt(r['Pij']**2 + r['Qij']**2)
            pct = (sm/r['rateA']*100) if r['rateA']>0 else 0
            flag = " ⚠️" if pct>100 else ""
            s = f"{r['fn']+1}→{r['tn']+1}"
            print(f"  {r['nombre']:<18} {r['tipo']:<3} {s:<7} "
                  f"{r['Pij']:>+9.2f} {r['Qij']:>+10.2f} "
                  f"{r['Pji']:>+9.2f} {r['Pl']:>+8.2f} "
                  f"{r['I_pu']:>8.4f} {pct:>6.1f}%{flag}")
            tP+=r['Pl']; tQ+=r['Ql']
        print("  " + "─"*95)
        print(f"  PÉRDIDAS TOTALES   P={tP:+.2f} MW   Q={tQ:+.2f} MVAr")

        Pg_tot = sum((Pc[i]+self.Pd_raw[i])*S_BASE for i in self.slack_buses+self.pv_buses)
        Pd_tot = self.Pd_raw.sum() * S_BASE
        print(f"\n  Generación total : P = {Pg_tot:+.2f} MW")
        print(f"  Carga total      : P = {Pd_tot:+.2f} MW")
        print(f"  Pérdidas ramas   : P = {tP:+.2f} MW")
        print(f"  Balance ΔP       : {Pg_tot - Pd_tot - tP:+.4f} MW")

        self._graficar(res)

    def _graficar(self, res=None):
        plt.style.use('seaborn-v0_8-whitegrid')
        nx = np.arange(1, N_BUS+1)
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(f'Resultados — {self.hoja_nombre}', fontsize=14, fontweight='bold')

        ax = axes[0,0]
        col = ['red' if v<0.95 or v>1.05 else 'dodgerblue' for v in self.V]
        ax.bar(nx, self.V, color=col, edgecolor='black', alpha=0.85)
        ax.axhline(1.05, color='red', linestyle='--', lw=1, label='CREG ±5%')
        ax.axhline(0.95, color='red', linestyle='--', lw=1)
        ax.axhline(1.00, color='green', linestyle='-', alpha=0.3)
        ax.set_ylim(0.70, 1.12); ax.set_xticks(nx)
        ax.set_xticklabels(self.nombres, rotation=45, ha='right', fontsize=6)
        ax.set_ylabel('|V| (p.u.)'); ax.set_title('Perfil de Tensiones')
        ax.legend(fontsize=8)

        ax = axes[0,1]
        ang  = np.rad2deg(self.delta)
        col2 = ['gray' if i in self.slack_buses else 'steelblue' for i in range(N_BUS)]
        ax.bar(nx, ang, color=col2, edgecolor='black', alpha=0.85)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(nx); ax.set_xticklabels(self.nombres, rotation=45, ha='right', fontsize=6)
        ax.set_ylabel('δ (°)'); ax.set_title('Ángulos Nodales')

        if res:
            ax = axes[1,0]
            nr=[]; pct=[]
            for r in res:
                sm=np.sqrt(r['Pij']**2+r['Qij']**2)
                if r['rateA']>0: nr.append(r['nombre']); pct.append(sm/r['rateA']*100)
            if nr:
                col3=['darkred' if c>100 else 'orange' if c>80 else 'mediumseagreen' for c in pct]
                yp=np.arange(len(nr))
                ax.barh(yp, pct, color=col3, edgecolor='black')
                ax.axvline(100, color='red',    linestyle='--', lw=1, label='100%')
                ax.axvline(80,  color='orange', linestyle='--', lw=1, label='80%')
                ax.set_yticks(yp); ax.set_yticklabels(nr, fontsize=7)
                ax.set_xlabel('Cargabilidad (%)'); ax.set_title('Carga Térmica')
                ax.legend(fontsize=8)

        ax = axes[1,1]
        if self.historial_errores:
            ax.semilogy(self.historial_errores, 'o-', color='purple', lw=2)
            ax.axhline(1e-5, color='gray', linestyle='--', label='tol=1e-5')
            ax.set_xlabel('Iteración'); ax.set_ylabel('Desajuste (log)')
            ax.set_title('Convergencia NR'); ax.legend(fontsize=8)

        plt.tight_layout()
        plt.show()

    # ────────────────────────────────────────────────────────
    # MÓDULO 2: FALLAS SIMÉTRICAS SIMPLIFICADO
    # ────────────────────────────────────────────────────────
    def analisis_fallas_simplificado(self):
        """
        Análisis de fallas con selección interactiva de nodo.
        Muestra: caso crítico + selección + V_pre vs V_post
        """
        if self.Zbus is None:
            print("  [!] Construyendo Zbus para fallas...")
            self.construir_zbus_fallas()

        sep = "═"*72
        print(f"\n{sep}")
        print("  ANÁLISIS DE FALLAS SIMÉTRICAS (3φ)")
        print(sep)

        # ── PASO 1: Calcular ICC para todos los nodos ────────
        print("\n  [⚡] Calculando corrientes de cortocircuito...")
        
        resultados_todos = []
        for k in range(N_BUS):
            V0k     = self.V[k] * np.exp(1j*self.delta[k])
            Zkk     = self.Zbus[k, k]
            I_fault = V0k / Zkk
            SCC     = abs(V0k)**2 / abs(Zkk) * S_BASE
            Vb      = VBASE_KV[k] * 1e3
            Ib      = S_BASE*1e6 / (np.sqrt(3)*Vb)
            I_kA    = abs(I_fault) * Ib / 1e3
            V0      = self.V * np.exp(1j*self.delta)
            V_falla = np.array([V0[i] - self.Zbus[i,k]*I_fault for i in range(N_BUS)])

            resultados_todos.append({
                'nodo': k,
                'nombre': self.nombres[k],
                'Zkk': Zkk,
                'V0k': V0k,
                'I_fault_pu': abs(I_fault),
                'I_kA': I_kA,
                'SCC_MVA': SCC,
                'V_post': np.abs(V_falla),
            })

        # ── PASO 2: Identificar caso crítico ─────────────────
        caso_critico = max(resultados_todos, key=lambda x: x['I_kA'])
        nodo_critico = caso_critico['nodo']
        
        print(f"\n{sep}")
        print(f"  CASO CRÍTICO DEL SISTEMA")
        print(f"{sep}")
        print(f"  Barra con mayor I''cc del sistema:")
        print(f"  • Nodo          : N{nodo_critico+1} ({caso_critico['nombre']})")
        print(f"  • I''cc         : {caso_critico['I_kA']:.3f} kA")
        print(f"  • SCC (3φ)      : {caso_critico['SCC_MVA']:.2f} MVA")
        print(f"  • |Z_thévenin|  : {abs(caso_critico['Zkk']):.5f} pu")

        # ── PASO 3: Menú de selección ────────────────────────
        print(f"\n{sep}")
        print("  SELECCIONE LA BARRA A FALLAR")
        print(f"{sep}")
        print(f"  {'Nodo':<6} {'Nombre':<14} {'I''cc (kA)':>12} {'SCC (MVA)':>12}  {'Obs'}")
        print(f"  {'-'*65}")
        
        for res in resultados_todos:
            marca = " ◀ CRÍTICA" if res['nodo'] == nodo_critico else ""
            print(f"  [{res['nodo']+1:2d}]  {res['nombre']:<14} "
                  f"{res['I_kA']:>12.3f} {res['SCC_MVA']:>12.2f}{marca}")

        # ── PASO 4: Selección del usuario ────────────────────
        try:
            print(f"\n{sep}")
            entrada = input("  Ingrese número de barra (1-28) [Enter para caso crítico]: ").strip()
            
            if entrada == "":
                nodo_sel = nodo_critico
                print(f"  → Seleccionado: N{nodo_sel+1} (caso crítico)")
            else:
                nodo_sel = int(entrada) - 1
                if nodo_sel < 0 or nodo_sel >= N_BUS:
                    print("  [✗] Nodo inválido. Usando caso crítico.")
                    nodo_sel = nodo_critico
                else:
                    print(f"  → Seleccionado: N{nodo_sel+1}")
        except:
            print("  [✗] Entrada inválida. Usando caso crítico.")
            nodo_sel = nodo_critico

        resultado = resultados_todos[nodo_sel]

        # ── PASO 5: Reporte detallado ─────────────────────────
        print(f"\n{sep}")
        print(f"  ANÁLISIS DE FALLA — N{nodo_sel+1} ({resultado['nombre']})")
        print(f"{sep}")
        
        print(f"\n  PARÁMETROS DE FALLA:")
        print(f"  {'-'*65}")
        print(f"  Z_thévenin       : {resultado['Zkk']:.6f} pu")
        print(f"  |Z_th|           : {abs(resultado['Zkk']):.6f} pu")
        print(f"  ∠Z_th            : {np.angle(resultado['Zkk'], deg=True):.2f}°")
        print(f"  V_pre-falla      : {abs(resultado['V0k']):.4f} ∠{np.angle(resultado['V0k'], deg=True):.2f}° pu")
        print(f"\n  CORRIENTES DE CORTOCIRCUITO:")
        print(f"  {'-'*65}")
        print(f"  I''_cc (pu)      : {resultado['I_fault_pu']:.4f} pu")
        print(f"  I''_cc (kA)      : {resultado['I_kA']:.3f} kA")
        print(f"  SCC (3φ)         : {resultado['SCC_MVA']:.2f} MVA")

        # ── PASO 6: Tabla de tensiones ───────────────────────
        print(f"\n  PERFIL DE TENSIONES POST-FALLA:")
        print(f"  {'-'*65}")
        print(f"  {'Nodo':<6} {'Nombre':<14} {'V_pre':>10} {'V_post':>10} {'ΔV (%)':>10}")
        print(f"  {'-'*65}")
        
        violaciones = []
        for i in range(N_BUS):
            v_pre = self.V[i]
            v_post = resultado['V_post'][i]
            delta_v = (v_post - v_pre) / v_pre * 100
            
            marca = ""
            if v_post < 0.70:
                marca = " ⚠️ COLAPSO"
                violaciones.append((i+1, self.nombres[i], v_post))
            elif i == nodo_sel:
                marca = " ◀ FALLA"
            
            print(f"  {i+1:<6} {self.nombres[i]:<14} "
                  f"{v_pre:>10.4f} {v_post:>10.4f} {delta_v:>+10.2f}{marca}")

        if violaciones:
            print(f"\n  [⚠️] {len(violaciones)} nodos con colapso (V < 0.70 pu):")
            for n, nom, v in violaciones[:5]:
                print(f"       N{n} ({nom}): {v:.4f} pu")

        # ── PASO 7: Resumen ejecutivo ────────────────────────
        print(f"\n{sep}")
        print(f"  RESUMEN EJECUTIVO")
        print(f"{sep}")
        print(f"\n  NODO FALLADO:")
        print(f"    • N{nodo_sel+1} ({resultado['nombre']})")
        print(f"    • I''cc = {resultado['I_kA']:.3f} kA")
        print(f"    • SCC = {resultado['SCC_MVA']:.2f} MVA")
        
        print(f"\n  CASO CRÍTICO DEL SISTEMA:")
        print(f"    • N{nodo_critico+1} ({caso_critico['nombre']})")
        print(f"    • I''cc = {caso_critico['I_kA']:.3f} kA  ← Máxima del sistema")
        print(f"    • SCC = {caso_critico['SCC_MVA']:.2f} MVA")
        
        if nodo_sel == nodo_critico:
            print(f"\n  ✅ El nodo seleccionado ES el caso crítico del sistema")
        else:
            diff_pct = (resultado['I_kA'] / caso_critico['I_kA']) * 100
            print(f"\n  ℹ️  El nodo seleccionado tiene {diff_pct:.1f}% de la ICC crítica")

        # ── PASO 8: Gráficas ──────────────────────────────────
        self._graficar_fallas(resultado, nodo_sel, caso_critico, resultados_todos)

        return resultado, caso_critico

    def _graficar_fallas(self, resultado, nodo_sel, caso_critico, todos):
        """
        Gráfica única: Perfil V_pre vs V_post para toda la red
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        
        fig, ax = plt.subplots(figsize=(16, 7))
        
        fig.suptitle(
            f'Falla Trifásica en N{nodo_sel+1} — {resultado["nombre"]}',
            fontsize=15, fontweight='bold'
        )
        
        x = np.arange(1, N_BUS + 1)
        width = 0.35
        
        v_pre = self.V
        v_post = resultado['V_post']
        
        # Colorear barras según estado
        col_pre = []
        col_post = []
        for i in range(N_BUS):
            # Pre-falla
            if v_pre[i] < 0.95 or v_pre[i] > 1.05:
                col_pre.append('#e74c3c')  # Rojo
            else:
                col_pre.append('#3498db')  # Azul
            
            # Post-falla
            if v_post[i] < 0.70:
                col_post.append('#c0392b')  # Rojo oscuro (colapso)
            elif v_post[i] < 0.95:
                col_post.append('#e67e22')  # Naranja
            else:
                col_post.append('#27ae60')  # Verde
        
        bars1 = ax.bar(x - width/2, v_pre, width, label='Pre-falla',
                      color=col_pre, alpha=0.85, edgecolor='black', linewidth=0.8)
        bars2 = ax.bar(x + width/2, v_post, width, label='Post-falla',
                      color=col_post, alpha=0.85, edgecolor='black', linewidth=0.8)
        
        # Líneas de referencia
        ax.axhline(1.05, color='red', linestyle='--', lw=1.5, alpha=0.7, label='Límite CREG')
        ax.axhline(0.95, color='red', linestyle='--', lw=1.5, alpha=0.7)
        ax.axhline(1.00, color='gray', linestyle='-', lw=0.8, alpha=0.3)
        ax.axhline(0.70, color='darkred', linestyle=':', lw=2, alpha=0.7, label='Colapso (0.70 pu)')
        
        # Resaltar nodo fallado
        ax.axvline(nodo_sel + 1, color='#f39c12', linestyle='-.', lw=3, alpha=0.9)
        
        # Resaltar caso crítico si es diferente
        if caso_critico['nodo'] != nodo_sel:
            ax.axvline(caso_critico['nodo'] + 1, color='purple', linestyle=':', lw=2, alpha=0.6)
        
        # Marcar nodos con colapso
        for i in range(N_BUS):
            if v_post[i] < 0.70:
                ax.plot(i+1, v_post[i], 'r*', markersize=15, 
                       markeredgecolor='darkred', markeredgewidth=2)
        
        ax.set_xlabel('Nodo del Sistema', fontsize=12, fontweight='bold')
        ax.set_ylabel('Tensión (pu)', fontsize=12, fontweight='bold')
        ax.set_title('Perfil de Tensiones: Pre-Falla vs Post-Falla en Todos los Nodos', 
                    fontsize=13, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(self.nombres, rotation=45, ha='right', fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=10, loc='upper right', framealpha=0.95)
        ax.grid(axis='y', alpha=0.4, linestyle='--')
        
        # Anotación del nodo fallado
        ax.text(nodo_sel + 1, 1.08, f'N{nodo_sel+1}\nFALLA\n{resultado["I_kA"]:.2f} kA', 
               ha='center', va='bottom', fontsize=9, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='#f39c12', alpha=0.8))
        
        # Anotación del caso crítico si es diferente
        if caso_critico['nodo'] != nodo_sel:
            ax.text(caso_critico['nodo'] + 1, 1.08, f'CRÍTICA\n{caso_critico["I_kA"]:.2f} kA',
                   ha='center', va='bottom', fontsize=8, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='purple', alpha=0.6))
        
        plt.tight_layout()
        plt.show()

    # ────────────────────────────────────────────────────────
    # MÓDULO 3: DESPACHO ECONÓMICO OPTIMIZADO (SIN STN)
    # ────────────────────────────────────────────────────────
    def despacho_economico_integrado(self, solar_MW=0.0, solar_nodo=None):
        """
        Despacho económico SOLO para generadores térmicos locales (TZU).
        STN actúa como barra Slack y NO se optimiza (solo balancea).
        
        Algoritmo:
        1. Calcula demanda total = carga + pérdidas
        2. Optimiza λ* para generadores TZU (minimiza costo térmico)
        3. STN aporta el resto para cerrar balance
        4. Muestra ahorro económico
        """
        sep = "─"*72
        print(f"\n{'═'*72}")
        print(f"  DESPACHO ECONÓMICO — GENERADORES TÉRMICOS LOCALES")
        print(f"{'═'*72}")

        # ══════════════════════════════════════════════════════
        # PASO 1: DIAGNÓSTICO DEL SISTEMA
        # ══════════════════════════════════════════════════════
        Pc, Qc = self._calcular_P()
        res_flujos = self.calcular_flujos_ramas()
        perdidas_MW = sum(r['Pl'] for r in res_flujos)
        
        demanda_carga_MW = self.Pd_raw.sum() * S_BASE
        demanda_total_MW = demanda_carga_MW + perdidas_MW
        
        print(f"\n  {'═'*68}")
        print(f"  1. DIAGNÓSTICO DEL SISTEMA")
        print(f"  {'═'*68}")
        print(f"  Carga total          : {demanda_carga_MW:>10.2f} MW")
        print(f"  Pérdidas de red      : {perdidas_MW:>10.2f} MW")
        print(f"  Demanda total        : {demanda_total_MW:>10.2f} MW")
        print(f"  Solar disponible     : {solar_MW:>10.2f} MW")
        print(f"  Demanda neta térmica : {demanda_total_MW - solar_MW:>10.2f} MW")
        
        # ══════════════════════════════════════════════════════
        # PASO 2: IDENTIFICAR GENERADORES TÉRMICOS LOCALES
        # ══════════════════════════════════════════════════════
        gens_termicos = [
            {'nombre': g['nombre'], 'nodo': n, 
             'a0': g['a0'], 'a1': g['a1'], 'a2': g['a2'],
             'Pmin': g['Pmin'], 'Pmax': g['Pmax']}
            for n, g in GENERADORES.items()
        ]
        
        # Potencias actuales: se leen de Pg_raw (datos del Excel/flujo NR)
        # Pc[i]+Pd_raw[i] puede acumular error numérico; Pg_raw es la fuente canónica.
        Pg_locales_actual = {}
        for g in gens_termicos:
            Pg_locales_actual[g['nodo']] = self.Pg_raw[g['nodo']] * S_BASE
        
        # STN (nodo 0 = YAR)
        nodo_stn = 0
        Pg_stn_actual = (Pc[nodo_stn] + self.Pd_raw[nodo_stn]) * S_BASE
        
        print(f"\n  {'═'*68}")
        print(f"  2. GENERACIÓN ACTUAL (ANTES DE OPTIMIZAR)")
        print(f"  {'═'*68}")
        print(f"  {'Fuente':<25} {'Potencia':>12}   {'Rol'}")
        print(f"  {sep}")
        
        for g in gens_termicos:
            n = g['nodo']
            print(f"  {g['nombre']:<25} {Pg_locales_actual[n]:>10.2f} MW   Optimizable")
        
        print(f"  {sep}")
        print(f"  {'Subtotal TZU':<25} {sum(Pg_locales_actual.values()):>10.2f} MW")
        print(f"  {'STN (YAR - Slack)':<25} {Pg_stn_actual:>10.2f} MW   Balance")
        
        if solar_MW > 0:
            print(f"  {'Solar':<25} {solar_MW:>10.2f} MW   Sin costo")
        
        gen_actual_total = sum(Pg_locales_actual.values()) + Pg_stn_actual + solar_MW
        print(f"  {sep}")
        print(f"  {'TOTAL GENERACIÓN':<25} {gen_actual_total:>10.2f} MW")

        # ══════════════════════════════════════════════════════
        # PASO 3: OPTIMIZACIÓN λ* (SOLO GENERADORES TZU)
        # ══════════════════════════════════════════════════════
        print(f"\n  {'═'*68}")
        print(f"  3. OPTIMIZACIÓN MEDIANTE MULTIPLICADOR DE LAGRANGE")
        print(f"  {'═'*68}")

        # ── Objetivo correcto del despacho ────────────────────────────────
        # El flujo NR asigna Pg_raw a cada TZU desde el Excel.
        # Esos valores NO garantizan igualdad de costos marginales.
        # El despacho REDISTRIBUYE ese mismo total entre los TZU
        # al costo mínimo (igual costo marginal λ* para todos).
        # STN balancea la diferencia sin función de costo.
        #
        #   TARGET = Σ Pg_raw_i  (del flujo NR, en MW)
        #   Optimizar: min Σ C_i(P_i)  s.t. Σ P_i = TARGET
        #   Condición: dC_i/dP_i = λ*  ∀ i
        # ─────────────────────────────────────────────────────────────────
        P_demanda_neta = demanda_total_MW - solar_MW   # MW que TZU + STN deben cubrir
        P_tzu_max      = sum(g['Pmax'] for g in gens_termicos)
        P_tzu_min      = sum(g['Pmin'] for g in gens_termicos)

        # Pg real de cada TZU desde el flujo NR (Pg_raw del Excel, en MW)
        Pg_raw_tzu_MW = [self.Pg_raw[g['nodo']] * S_BASE for g in gens_termicos]
        target_tzu    = float(np.clip(sum(Pg_raw_tzu_MW), P_tzu_min, P_tzu_max))

        print(f"  Objetivo: redistribuir Σ Pg_raw_TZU con costos marginales iguales")
        print(f"  P_i(λ) = (λ - a1_i) / (2·a2_i)  [restringido a Pmin, Pmax]")
        print(f"  Demanda neta (sin solar)  : {P_demanda_neta:>8.2f} MW")
        print(f"  Generación TZU (Pg_raw)   : {sum(Pg_raw_tzu_MW):>8.2f} MW  ← TARGET del despacho")
        print(f"  STN cubre el resto        : {P_demanda_neta - sum(Pg_raw_tzu_MW):>8.2f} MW")

        def P_opt(g, lam):
            """Potencia óptima: condición de primer orden dC/dP = λ"""
            p = (lam - g['a1']) / (2.0 * g['a2'])
            return float(np.clip(p, g['Pmin'], g['Pmax']))

        def suma_gen_tzu(lam):
            return sum(P_opt(g, lam) for g in gens_termicos)

        # Bisección para encontrar λ* tal que Σ P_i(λ*) = target_tzu
        lam_lo, lam_hi = 0.0, 500.0
        for iteracion in range(300):
            lam_mid = (lam_lo + lam_hi) / 2.0
            if suma_gen_tzu(lam_mid) < target_tzu:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            if lam_hi - lam_lo < 1e-10:
                break

        lam_star       = (lam_lo + lam_hi) / 2.0
        Pg_tzu_optimo  = {g['nodo']: P_opt(g, lam_star) for g in gens_termicos}
        Pg_stn_optimo  = P_demanda_neta - sum(Pg_tzu_optimo.values())

        print(f"\n  ✓ Convergencia en {iteracion+1} iteraciones")
        print(f"  ✓ λ* = {lam_star:.4f} $/MWh")
        print(f"  ✓ TZU óptimo  : {sum(Pg_tzu_optimo.values()):>8.2f} MW")
        print(f"  ✓ STN balance : {Pg_stn_optimo:>8.2f} MW")

        # ══════════════════════════════════════════════════════
        # PASO 4: CÁLCULO DE COSTOS
        # ══════════════════════════════════════════════════════
        def costo(g, P):
            return g['a0'] + g['a1']*P + g['a2']*P**2

        def costo_marginal(g, P):
            return g['a1'] + 2*g['a2']*P

        costo_tzu_actual = sum(costo(g, Pg_locales_actual[g['nodo']]) 
                              for g in gens_termicos)
        costo_tzu_optimo = sum(costo(g, Pg_tzu_optimo[g['nodo']]) 
                              for g in gens_termicos)
        
        ahorro_h = costo_tzu_actual - costo_tzu_optimo
        ahorro_anual = ahorro_h * 8760

        # ══════════════════════════════════════════════════════
        # PASO 5: TABLA DE RESULTADOS
        # ══════════════════════════════════════════════════════
        print(f"\n  {'═'*68}")
        print(f"  4. RESULTADOS DEL DESPACHO ÓPTIMO")
        print(f"  {'═'*68}")
        print(f"\n  {'Generador':<18} {'Nodo':<5} "
              f"{'Actual':>9} {'Óptimo':>9} {'ΔP':>9} "
              f"{'C_actual':>10} {'C_óptimo':>10} {'λ':>8}")
        print(f"  {'':18} {'':5} {'(MW)':>9} {'(MW)':>9} {'(MW)':>9} "
              f"{'($/h)':>10} {'($/h)':>10} {'($/MWh)':>8}")
        print(f"  {sep}")
        
        for g in gens_termicos:
            n = g['nodo']
            P_act = Pg_locales_actual[n]
            P_opt = Pg_tzu_optimo[n]
            C_act = costo(g, P_act)
            C_opt = costo(g, P_opt)
            lam_g = costo_marginal(g, P_opt)
            
            print(f"  {g['nombre']:<18} {n+1:<5} "
                  f"{P_act:>9.2f} {P_opt:>9.2f} {P_opt-P_act:>+9.2f} "
                  f"{C_act:>10.2f} {C_opt:>10.2f} {lam_g:>8.4f}")
        
        print(f"  {sep}")
        print(f"  {'SUBTOTAL TZU':<18} {'':<5} "
              f"{sum(Pg_locales_actual.values()):>9.2f} "
              f"{sum(Pg_tzu_optimo.values()):>9.2f} "
              f"{sum(Pg_tzu_optimo.values())-sum(Pg_locales_actual.values()):>+9.2f} "
              f"{costo_tzu_actual:>10.2f} {costo_tzu_optimo:>10.2f} {'─':>8}")
        
        # Líneas adicionales (STN, Solar)
        print(f"\n  {'Otras fuentes (no optimizadas):':<44} {'Actual':>9} {'Óptimo':>9}")
        print(f"  {sep}")
        print(f"  {'STN (YAR - Slack)':<18} {nodo_stn+1:<5} "
              f"{Pg_stn_actual:>9.2f} {Pg_stn_optimo:>9.2f} {Pg_stn_optimo-Pg_stn_actual:>+9.2f} "
              f"{'(balance)':>10} {'(balance)':>10}")
        
        if solar_MW > 0:
            print(f"  {'Solar':<18} {solar_nodo+1 if solar_nodo else '--':<5} "
                  f"{solar_MW:>9.2f} {solar_MW:>9.2f} {0:>+9.2f} "
                  f"{'0.00':>10} {'0.00':>10}")
        
        gen_total_actual = sum(Pg_locales_actual.values()) + Pg_stn_actual + solar_MW
        gen_total_optimo = sum(Pg_tzu_optimo.values()) + Pg_stn_optimo + solar_MW
        
        print(f"  {sep}")
        print(f"  {'TOTAL SISTEMA':<18} {'':<5} "
              f"{gen_total_actual:>9.2f} {gen_total_optimo:>9.2f} "
              f"{gen_total_optimo-gen_total_actual:>+9.2f}")

        # ══════════════════════════════════════════════════════
        # PASO 6: RESUMEN ECONÓMICO
        # ══════════════════════════════════════════════════════
        print(f"\n  {'═'*68}")
        print(f"  5. AHORRO ECONÓMICO (GENERADORES TÉRMICOS)")
        print(f"  {'═'*68}")
        print(f"  Costo actual TZU       : ${costo_tzu_actual:>12,.2f} /h")
        print(f"  Costo óptimo TZU       : ${costo_tzu_optimo:>12,.2f} /h")
        print(f"  Ahorro por hora        : ${ahorro_h:>12,.2f} /h  ({ahorro_h/costo_tzu_actual*100:>+5.2f}%)")
        print(f"  Ahorro anual (8760 h)  : ${ahorro_anual:>12,.2f} /año")
        
        # Balance de potencia
        error_balance = gen_total_optimo - demanda_total_MW
        print(f"\n  {'═'*68}")
        print(f"  6. VERIFICACIÓN DEL BALANCE")
        print(f"  {'═'*68}")
        print(f"  Generación total óptima: {gen_total_optimo:>10.2f} MW")
        print(f"  Demanda total          : {demanda_total_MW:>10.2f} MW")
        print(f"  Error de balance       : {error_balance:>+10.4f} MW  {'✓ OK' if abs(error_balance)<0.01 else '⚠️ REVISAR'}")
        
        # ══════════════════════════════════════════════════════
        # PASO 7: IMPACTO DE LA GENERACIÓN SOLAR (si aplica)
        # ══════════════════════════════════════════════════════
        if solar_MW > 0:
            # Con solar, el STN reduce su generación en ~solar_MW MW.
            # El ahorro real es el combustible que el STN deja de quemar.
            # TZU no cambia su despacho óptimo (mismo Pg_raw del Excel),
            # pero el sistema importa menos del STN.
            delta_stn = Pg_stn_optimo - Pg_stn_actual   # STN reduce (< 0 es bueno)

            print(f"\n  {'═'*68}")
            print(f"  7. IMPACTO DE LA GENERACIÓN SOLAR")
            print(f"  {'═'*68}")
            print(f"  {'Concepto':<45} {'Valor':>10}   {'Unidad'}")
            print(f"  {sep}")
            print(f"  {'Solar inyectada al sistema':<45} {solar_MW:>10.2f}   MW")
            print(f"  {'Reducción de importación STN':<45} {-delta_stn:>+10.2f}   MW")
            print(f"  {'STN antes del despacho solar':<45} {Pg_stn_actual:>10.2f}   MW")
            print(f"  {'STN después del despacho solar':<45} {Pg_stn_optimo:>10.2f}   MW")
            print(f"  {sep}")
            # El despacho TZU no cambia, pero STN aporta menos:
            # ahorro = lo que STN habría costado si no hubiera solar
            # Usamos precio de oportunidad implícito del STN
            precio_oportunidad_STN = 65.0  # $/MWh (precio spot típico Colombia)
            ahorro_stn_h  = (-delta_stn) * precio_oportunidad_STN
            ahorro_stn_yr = ahorro_stn_h * 8760
            print(f"  {'Precio oportunidad STN':<45} {precio_oportunidad_STN:>10.2f}   $/MWh")
            print(f"  {'Ahorro por reducir importación STN':<45} {ahorro_stn_h:>+10.2f}   $/h")
            print(f"  {'Ahorro anual estimado':<45} {ahorro_stn_yr:>+10,.2f}   $/año")
            print(f"\n  💡 Use la opción [6] del menú para ver la comparación completa BASE vs SOLAR.")
        
        # ══════════════════════════════════════════════════════
        # RETORNAR RESULTADOS
        # ══════════════════════════════════════════════════════
        resultado = {
            'caso': self.hoja_nombre,
            'solar_MW': solar_MW,
            'lam_star': lam_star,
            'Pg_tzu_actual': Pg_locales_actual,
            'Pg_tzu_optimo': Pg_tzu_optimo,
            'Pg_stn_actual': Pg_stn_actual,
            'Pg_stn_optimo': Pg_stn_optimo,
            'costo_tzu_actual': costo_tzu_actual,
            'costo_tzu_optimo': costo_tzu_optimo,
            'ahorro_h': ahorro_h,
            'ahorro_anual': ahorro_anual,
            'perdidas_MW': perdidas_MW,
            'demanda_total_MW': demanda_total_MW,
        }
        
        return resultado


# ============================================================
#  FUNCIONES DE CONVENIENCIA
# ============================================================
def _calcular_demanda(s):
    """Demanda total MW del sistema."""
    return -sum(s.P_esp[i]*S_BASE for i in s.pq_buses if s.P_esp[i]<0)


def _correr_caso(ruta, hoja=None, subcaso=None, s_base_template=None, verbose=True):
    """Crea/modifica sistema y ejecuta NR."""
    if subcaso is not None:
        if s_base_template is None:
            print("  [ERROR] Se requiere s_base_template para casos Panel.")
            return None

        subcaso = subcaso.upper()
        if subcaso not in NODOS_PANEL:
            print(f"  [ERROR] Subcaso '{subcaso}' no reconocido. Use A, B o C.")
            return None

        s = copy.deepcopy(s_base_template)
        s.hoja_nombre   = f'PANEL-{subcaso}'
        s.historial_errores = []
        s.convergio     = False

        nodo_gd    = NODOS_PANEL[subcaso]
        delta_Ppu  = SOLAR_MW / S_BASE
        s.Pg_raw[nodo_gd] += delta_Ppu
        s.P_esp[nodo_gd]  += delta_Ppu

        if verbose:
            print(f"\n  [Panel-{subcaso}] +{SOLAR_MW:.0f} MW GD solar → "
                  f"nodo {nodo_gd+1} ({s.nombres[nodo_gd]})  "
                  f"[Pg: {(s.Pg_raw[nodo_gd]-delta_Ppu)*S_BASE:.2f} → "
                  f"{s.Pg_raw[nodo_gd]*S_BASE:.2f} MW]")

    else:
        s = SistemaPotencia()
        s.procesar_hoja_caso(ruta, hoja)
        s.construir_ybus()

    if verbose:
        s.mostrar_datos_entrada()
        print(f"  Newton-Raphson — {s.hoja_nombre}:")

    ok = s.flujo_newton_raphson(verbose=verbose)
    return s if ok else None



# ============================================================
#  TABLA COMPARATIVA BASE vs SOLAR
# ============================================================
def _tabla_comparacion_base_solar(r_base, r_solar):
    """
    Imprime la tabla comparativa AHORRO ECONÓMICO: BASE vs SOLAR.
    r_base  y r_solar son los dicts devueltos por despacho_economico_integrado().
    """
    sep = "─"*72
    print(f"\n{'═'*72}")
    print(f"  AHORRO ECONÓMICO: CASO BASE vs CASO SOLAR")
    print(f"{'═'*72}")

    solar_MW   = r_solar['solar_MW']
    caso_base  = r_base['caso']
    caso_solar = r_solar['caso']

    # Potencias TZU
    tzu_base   = sum(r_base['Pg_tzu_optimo'].values())
    tzu_solar  = sum(r_solar['Pg_tzu_optimo'].values())

    # Potencias STN
    stn_base   = r_base['Pg_stn_optimo']
    stn_solar  = r_solar['Pg_stn_optimo']

    # Costos óptimos TZU (no incluyen STN)
    costo_base  = r_base['costo_tzu_optimo']
    costo_solar = r_solar['costo_tzu_optimo']

    print(f"\n  {'Item':<40} {caso_base:>14} {caso_solar:>14} {'Diferencia':>12}")
    print(f"  {sep}")
    print(f"  {'Costo óptimo TZU ($/h)':<40} "
          f"{costo_base:>14,.2f} {costo_solar:>14,.2f} {costo_solar-costo_base:>+12,.2f}")
    print(f"  {'Generación TZU (MW)':<40} "
          f"{tzu_base:>14.2f} {tzu_solar:>14.2f} {tzu_solar-tzu_base:>+12.2f}")
    print(f"  {'Generación STN (MW)':<40} "
          f"{stn_base:>14.2f} {stn_solar:>14.2f} {stn_solar-stn_base:>+12.2f}")
    print(f"  {'Solar inyectada (MW)':<40} "
          f"{0.0:>14.2f} {solar_MW:>14.2f} {solar_MW:>+12.2f}")
    print(f"  {'Pérdidas totales (MW)':<40} "
          f"{r_base['perdidas_MW']:>14.2f} {r_solar['perdidas_MW']:>14.2f} "
          f"{r_solar['perdidas_MW']-r_base['perdidas_MW']:>+12.2f}")
    print(f"  {'Demanda total (MW)':<40} "
          f"{r_base['demanda_total_MW']:>14.2f} {r_solar['demanda_total_MW']:>14.2f} "
          f"{r_solar['demanda_total_MW']-r_base['demanda_total_MW']:>+12.2f}")
    print(f"  {sep}")

    ahorro_h    = costo_base - costo_solar
    ahorro_pct  = ahorro_h / costo_base * 100 if costo_base > 0 else 0
    ahorro_anual = ahorro_h * 8760

    print(f"  {'AHORRO ECONÓMICO ($/h)':<40} {costo_base:>14,.2f} {costo_solar:>14,.2f} {ahorro_h:>+12,.2f}")
    print(f"  {'AHORRO %':<40} {'─':>14} {'─':>14} {ahorro_pct:>+11.2f}%")
    print(f"  {'AHORRO ANUAL ($/año)':<40} {'─':>14} {'─':>14} {ahorro_anual:>+12,.2f}")
    print(f"\n  λ* BASE  = {r_base['lam_star']:.4f} $/MWh   |   "
          f"λ* SOLAR = {r_solar['lam_star']:.4f} $/MWh")
    print(f"  Δλ = {r_solar['lam_star']-r_base['lam_star']:>+.4f} $/MWh  "
          f"({'BAJA' if r_solar['lam_star'] < r_base['lam_star'] else 'SUBE'} "
          f"el costo marginal con solar)")
    print(f"  {'═'*72}\n")

# ============================================================
#  MENÚ INTERACTIVO
# ============================================================
def menu_principal(ruta):
    sep = "═"*60

    print("\nCargando datos del caso base...")
    s_base_template = SistemaPotencia()
    s_base_template.procesar_hoja_caso(ruta, 'CASO(BASE)')
    s_base_template.construir_ybus()

    s_base = copy.deepcopy(s_base_template)
    s_base.flujo_newton_raphson(verbose=False)
    s_base.hoja_nombre = 'CASO(BASE)'

    if not s_base.convergio:
        print("[ERROR] El caso base no convergió. Verifica el Excel.")
        return
    print("✅ Caso base listo.")

    opciones = {
        '1': 'Ver Caso Base',
        '2': 'Ver Caso con Generación Solar (PANEL A / B / C)',
        '3': 'Ver Caso Carga Alta',
        '4': 'Despacho Económico',
        '5': 'Análisis de Fallas Simétricas',
        '6': 'Comparación de todos los casos',
        '7': 'Salir',
    }

    while True:
        print(f"\n{sep}")
        print("  SISTEMA STR SIMPLIFICADO — PROYECTO ASEP 2026")
        print(sep)
        for k, v in opciones.items():
            print(f"  [{k}] {v}")
        print(sep)
        opc = input("  Seleccione una opción: ").strip()

        if opc == '1':
            print(f"\n{'═'*60}\n  CASO BASE\n{'═'*60}")
            s = _correr_caso(ruta, hoja='CASO(BASE)')
            if s: s.mostrar_todo(ruta)

        elif opc == '2':
            print("\n  Sub-caso solar:")
            print(f"  [A] PNTPI (230 kV) — nodo  9 — +{SOLAR_MW:.0f} MW")
            print(f"  [B] CUA   (138 kV) — nodo 21 — +{SOLAR_MW:.0f} MW")
            print(f"  [C] PAL   (138 kV) — nodo 24 — +{SOLAR_MW:.0f} MW")
            sub = input("  Seleccione A, B o C: ").strip().upper()
            if sub in ['A','B','C']:
                print(f"\n{'═'*60}\n  PANEL-{sub}\n{'═'*60}")
                s = _correr_caso(ruta, subcaso=sub, s_base_template=s_base_template)
                if s: s.mostrar_todo(ruta)
            else:
                print("  Opción no válida.")

        elif opc == '3':
            print(f"\n{'═'*60}\n  CASO CARGA\n{'═'*60}")
            s = _correr_caso(ruta, hoja='CASO(CARGA)')
            if s: s.mostrar_todo(ruta)

        elif opc == '4':
            print("\n  Despacho económico — seleccione caso:")
            print("  [1] Caso Base")
            print("  [2] Caso Carga (Alta Demanda)")
            print("  [3] Panel-A  (+100 MW solar → nodo  9, PNTPI 230 kV)")
            print("  [4] Panel-B  (+100 MW solar → nodo 21, CUA 138 kV)")
            print("  [5] Panel-C  (+100 MW solar → nodo 24, PAL 138 kV)")
            print("  [6] Comparación BASE vs SOLAR (A/B/C)")
            sub = input("  Opción: ").strip()

            if sub == '1':
                # Caso Base: resuelve flujo fresco, sin solar
                s = _correr_caso(ruta, hoja='CASO(BASE)', verbose=False)
                if s:
                    s.hoja_nombre = 'CASO(BASE)'
                    s.despacho_economico_integrado(solar_MW=0.0)

            elif sub == '2':
                # Caso Carga: datos propios del Excel CASO(CARGA)
                s = _correr_caso(ruta, hoja='CASO(CARGA)', verbose=False)
                if s:
                    s.despacho_economico_integrado(solar_MW=0.0)

            elif sub in ('3', '4', '5'):
                # Casos Panel: heredan base + inyectan solar en nodo correcto
                sub_map = {'3': 'A', '4': 'B', '5': 'C'}
                nodo_map = {'3': NODOS_PANEL['A'], '4': NODOS_PANEL['B'], '5': NODOS_PANEL['C']}
                sc   = sub_map[sub]
                nodo = nodo_map[sub]
                s    = _correr_caso(ruta, subcaso=sc,
                                    s_base_template=s_base_template, verbose=False)
                if s:
                    s.despacho_economico_integrado(solar_MW=SOLAR_MW, solar_nodo=nodo)

            elif sub == '6':
                # Comparación real BASE vs mejor Panel (A)
                print("\n  Calculando caso base y caso solar para comparación...")
                s_b  = _correr_caso(ruta, hoja='CASO(BASE)', verbose=False)
                s_pa = _correr_caso(ruta, subcaso='A',
                                    s_base_template=s_base_template, verbose=False)
                if s_b and s_pa:
                    r_base  = s_b.despacho_economico_integrado(solar_MW=0.0)
                    r_solar = s_pa.despacho_economico_integrado(
                        solar_MW=SOLAR_MW, solar_nodo=NODOS_PANEL['A'])
                    _tabla_comparacion_base_solar(r_base, r_solar)
            else:
                print("  Opción no válida.")

        elif opc == '5':
            print(f"\n{'═'*60}\n  FALLAS SIMÉTRICAS\n{'═'*60}")
            if s_base.Zbus is None:
                print("  Construyendo Zbus...")
                s_base.construir_zbus_fallas()
            s_base.analisis_fallas_simplificado()

        elif opc == '6':
            print("\n  Ejecutando todos los casos...")
            sistemas = []
            for hoja in ['CASO(BASE)', 'CASO(CARGA)']:
                s = _correr_caso(ruta, hoja=hoja, verbose=False)
                if s: sistemas.append(s)
            for sub in ['A','B','C']:
                s = _correr_caso(ruta, subcaso=sub,
                                s_base_template=s_base_template, verbose=False)
                if s: sistemas.append(s)

            print(f"\n{'═'*72}\n  COMPARACIÓN DE TENSIONES\n{'═'*72}")
            print(f"  {'N':<3} {'Nombre':<14} " +
                  "".join(f"{s.hoja_nombre:>12}" for s in sistemas))
            print("  " + "─"*(17+12*len(sistemas)))
            for i in range(N_BUS):
                row = (f"  {i+1:<3} {sistemas[0].nombres[i]:<14} " +
                       "".join(f"{s.V[i]:>12.4f}" for s in sistemas))
                print(row)

            plt.style.use('seaborn-v0_8-whitegrid')
            fig, ax = plt.subplots(figsize=(16, 7))
            x = np.arange(N_BUS); w = 0.8/len(sistemas)
            colors = ['dodgerblue','tomato','mediumseagreen','darkorange','purple']
            for k, (s, c) in enumerate(zip(sistemas, colors)):
                ax.bar(x+k*w-0.4+w/2, s.V, width=w, label=s.hoja_nombre,
                       color=c, alpha=0.82, edgecolor='black', lw=0.5)
            ax.axhline(1.05, color='red', linestyle='--', lw=1)
            ax.axhline(0.95, color='red', linestyle='--', lw=1, label='CREG ±5%')
            ax.set_ylim(0.65, 1.12); ax.set_xticks(x+0.4-w/2)
            ax.set_xticklabels(sistemas[0].nombres, rotation=45, ha='right', fontsize=7)
            ax.set_ylabel('|V| (p.u.)', fontsize=11)
            ax.set_title('Comparación de Tensiones — Todos los Casos',
                        fontsize=13, fontweight='bold')
            ax.legend(fontsize=9); plt.tight_layout(); plt.show()

        elif opc == '7':
            print("\n  Hasta luego. ✅\n")
            break
        else:
            print("  Opción no válida. Intente de nuevo.")


# ============================================================
#  BÚSQUEDA AUTOMÁTICA DEL EXCEL Y EJECUCIÓN PRINCIPAL
# ============================================================
def _buscar_excel():
    """
    Busca el archivo Excel del proyecto de forma automática.
    Orden de búsqueda:
      1. Mismo directorio del script (.py)
      2. Directorio desde donde se ejecuta Python (cwd)
      3. Escritorio del usuario
      4. Carpeta de Descargas del usuario
      5. Carpeta de Documentos del usuario
      6. Cualquier subdirectorio del home (búsqueda recursiva limitada)
    Acepta cualquier .xlsx que contenga "ASEP" o "asep" en el nombre.
    Si hay varios, muestra un menú para elegir.
    Si no encuentra ninguno, pide la ruta manualmente.
    """
    import glob

    # Nombre canónico y patrones alternativos
    patrones = [
        "ASEP Proyecto 1.1 (3).xlsx",
        "ASEP*.xlsx",
        "asep*.xlsx",
        "*ASEP*.xlsx",
        "*asep*.xlsx",
        "*Proyecto*ASEP*.xlsx",
    ]

    # Directorios donde buscar (en orden de prioridad)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    home       = os.path.expanduser("~")
    directorios = [
        script_dir,
        os.getcwd(),
        os.path.join(home, "Desktop"),
        os.path.join(home, "Escritorio"),
        os.path.join(home, "Downloads"),
        os.path.join(home, "Descargas"),
        os.path.join(home, "Documents"),
        os.path.join(home, "Documentos"),
        os.path.join(home, "OneDrive", "Documentos"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(home, "OneDrive", "Documentos"),
        home,
    ]

    encontrados = []

    for directorio in directorios:
        if not os.path.isdir(directorio):
            continue
        for patron in patrones:
            ruta = os.path.join(directorio, patron)
            matches = glob.glob(ruta)
            for m in matches:
                if m not in encontrados:
                    encontrados.append(m)

    # Búsqueda recursiva superficial en home (máx 2 niveles)
    if not encontrados:
        for root, dirs, files in os.walk(home):
            # Limitar profundidad
            depth = root.replace(home, "").count(os.sep)
            if depth > 2:
                dirs[:] = []
                continue
            for f in files:
                if f.lower().endswith(".xlsx") and "asep" in f.lower():
                    ruta = os.path.join(root, f)
                    if ruta not in encontrados:
                        encontrados.append(ruta)

    return encontrados


if __name__ == "__main__":
    sep = "═" * 60
    print(f"\n{sep}")
    print("  ASEP 2026 — INICIO DEL PROGRAMA")
    print(sep)

    archivos = _buscar_excel()

    if len(archivos) == 1:
        archivo = archivos[0]
        print(f"  ✅ Excel encontrado automáticamente:")
        print(f"     {archivo}")

    elif len(archivos) > 1:
        print(f"  Se encontraron {len(archivos)} archivos Excel compatibles:\n")
        for i, a in enumerate(archivos, 1):
            print(f"  [{i}] {a}")
        print()
        while True:
            try:
                sel = input("  Seleccione el número del archivo a usar: ").strip()
                idx = int(sel) - 1
                if 0 <= idx < len(archivos):
                    archivo = archivos[idx]
                    break
                print("  Número fuera de rango.")
            except (ValueError, KeyboardInterrupt):
                print("  Entrada inválida.")

    else:
        print("  ⚠️  No se encontró el archivo Excel automáticamente.")
        print("  Opciones:")
        print("   • Coloca el archivo Excel en la misma carpeta que este .py")
        print("   • O ingresa la ruta completa a continuación\n")
        while True:
            ruta_manual = input("  Ruta del archivo Excel: ").strip().strip('"\'\' ')
            if os.path.isfile(ruta_manual) and ruta_manual.lower().endswith(".xlsx"):
                archivo = ruta_manual
                break
            print(f"  ❌ Archivo no encontrado o no es .xlsx: {ruta_manual}")

    # Cambiar al directorio del Excel para que pandas encuentre las hojas
    os.chdir(os.path.dirname(os.path.abspath(archivo)))
    print(f"\n  Directorio de trabajo: {os.path.dirname(os.path.abspath(archivo))}")
    print(sep)

    menu_principal(archivo)
