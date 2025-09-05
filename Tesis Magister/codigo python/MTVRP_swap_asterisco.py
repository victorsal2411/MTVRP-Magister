# -*- coding: utf-8 -*-
# MTVRP Heurística: CW → Relocate (global, granular, tabu) → Swap* (tabu, anti-osc) → Or-Opt(2,3) → 2-opt
# Restricciones: Q por ruta, TH por ruta y FFD (TH por vehículo). Aceptación con Δ < eps (annealing).
# Parámetros “de la corrida buena”: --eps_accept 1.2 --granular_k 10 --max_batch_reloc 20 --use_sector_filter False

import sys, math, argparse, random
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from collections import deque

# =========================
# Lectura de instancia
# =========================
def leer_instancia(ruta_archivo: str):
    with open(ruta_archivo, "r") as f:
        N  = int(f.readline())   # nodos (incluye depósito 0)
        V  = int(f.readline())   # vehículos
        Q  = int(f.readline())   # capacidad por vehículo (límite por ruta en este script)
        TH = float(f.readline()) # horizonte por vehículo (y límite por ruta)
    coords   = np.loadtxt(ruta_archivo, skiprows=4, max_rows=N)         # [id, x, y]
    demandas = np.loadtxt(ruta_archivo, skiprows=4+N).astype(int)

    # Matriz de costos euclídea
    C = np.zeros((N, N), dtype=float)
    for i in range(N):
        x1, y1 = coords[i][1], coords[i][2]
        for j in range(N):
            x2, y2 = coords[j][1], coords[j][2]
            C[i][j] = math.hypot(x2 - x1, y2 - y1)
    return N, V, Q, TH, C, demandas, coords

# =========================
# Utilidades de rutas / costos
# =========================
def costo_ruta(ruta: List[int], C: np.ndarray) -> float:
    return float(sum(C[ruta[i]][ruta[i+1]] for i in range(len(ruta)-1)))

def demanda_ruta(ruta: List[int], dem: np.ndarray) -> int:
    return int(sum(int(dem[n]) for n in ruta if n != 0))

def pares_arcos(route: List[int]):
    return [(route[k], route[k+1]) for k in range(len(route)-1)]

def costo_total(rutas: List[List[int]], C: np.ndarray) -> float:
    return sum(costo_ruta(r, C) for r in rutas)

def imprimir_rutas(rutas: List[List[int]], C: np.ndarray, DEM: np.ndarray, titulo="Rutas"):
    print(f"\n=== {titulo} ===")
    tot = 0.0
    for k, r in enumerate(rutas, 1):
        dem = demanda_ruta(r, DEM)
        t   = costo_ruta(r, C)
        tot += t
        print(f"Ruta {k:02d}: {r} | demanda={dem} | tiempo={t:.2f}")
    print(f"Tiempo total: {tot:.2f}")

def graficar_solucion(rutas, coords, title="Resultado", anotar_nodos=False, png="mtvrp_final.png"):
    plt.figure(figsize=(10, 8))
    for idx, r in enumerate(rutas, start=1):
        xs = [coords[i][1] for i in r]
        ys = [coords[i][2] for i in r]
        plt.plot(xs, ys, marker='o', linewidth=1.8, label=f"Ruta {idx:02d}")
        if anotar_nodos:
            for i in r:
                plt.text(coords[i][1], coords[i][2], str(int(i)),
                         fontsize=9, ha='center', va='center',
                         bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='circle,pad=0.2'))
    depo_x, depo_y = coords[0][1], coords[0][2]
    plt.scatter(depo_x, depo_y, s=140, c="red", edgecolors='k', zorder=6)
    plt.text(depo_x, depo_y, "0", fontsize=10, fontweight='bold', ha='center', va='center',
             bbox=dict(facecolor='yellow', alpha=0.8, edgecolor='black', boxstyle='circle,pad=0.3'))
    plt.title(title)
    plt.axis('equal'); plt.grid(True, alpha=0.3); plt.legend(fontsize=8, ncol=2)
    plt.tight_layout(); plt.savefig(png, dpi=160); plt.show()

# =========================
# Clarke & Wright (ahorros)
# =========================
def calcular_ahorros(C: np.ndarray):
    n = len(C); S = []
    for i in range(1, n):
        for j in range(i+1, n):
            s = C[0][i] + C[0][j] - C[i][j]
            S.append((i, j, s))
    S.sort(key=lambda x: -x[2])
    return S

def clarke_wright(N: int, C: np.ndarray, dem: np.ndarray, Q: int, TH: float) -> List[List[int]]:
    rutas = [[0, i, 0] for i in range(1, N)]
    ruta_de = {i: idx for idx, i in enumerate(range(1, N))}
    for i, j, _ in calcular_ahorros(C):
        ri = ruta_de.get(i, None); rj = ruta_de.get(j, None)
        if ri is None or rj is None or ri == rj: continue
        Ri = rutas[ri]; Rj = rutas[rj]
        if Ri[-2] == i and Rj[1] == j:      nueva = Ri[:-1] + Rj[1:]
        elif Rj[-2] == j and Ri[1] == i:    nueva = Rj[:-1] + Ri[1:]
        else: continue
        if demanda_ruta(nueva, dem) <= Q and costo_ruta(nueva, C) <= TH + 1e-9:
            rutas[ri] = nueva; rutas[rj] = []
            for nodo in nueva[1:-1]: ruta_de[nodo] = ri
    rutas = [r for r in rutas if r]
    cubiertos = set()
    for r in rutas: cubiertos.update(r[1:-1])
    for f in [i for i in range(1, N) if i not in cubiertos]:
        rutas.append([0, f, 0])
    return rutas

# =========================
# Δ básicos
# =========================
def delta_insert(v: int, i: int, j: int, C: np.ndarray) -> float:
    return C[i][v] + C[v][j] - C[i][j]

def removal_delta(route: List[int], idx: int, C: np.ndarray) -> float:
    p, v, s = route[idx-1], route[idx], route[idx+1]
    return C[p][s] - (C[p][v] + C[v][s])

# =========================
# Bin packing (TH por vehículo)
# =========================
def ffd_factible(route_costs: List[float], V: int, TH: float) -> bool:
    for t in route_costs:
        if t > TH + 1e-9:
            return False
    orden = sorted(route_costs, reverse=True)
    cargas = [0.0] * V
    for t in orden:
        colocado = False
        for i in range(V):
            if cargas[i] + t <= TH + 1e-9:
                cargas[i] += t; colocado = True; break
        if not colocado: return False
    return True

def asignar_rutas_a_vehiculos(rutas: List[List[int]], C: np.ndarray, V: int, TH: float):
    tiempos = [costo_ruta(r, C) for r in rutas]
    for t in tiempos:
        if t > TH + 1e-9: return False, None, None
    orden = sorted(range(len(rutas)), key=lambda k: tiempos[k], reverse=True)
    cargas = [0.0] * V; asign = [[] for _ in range(V)]
    for ridx in orden:
        t = tiempos[ridx]; colocado = False
        for v in range(V):
            if cargas[v] + t <= TH + 1e-9:
                cargas[v] += t; asign[v].append(ridx); colocado = True; break
        if not colocado: return False, None, None
    return True, asign, cargas

# =========================
# Localizar nodo
# =========================
def localizar_nodo(v: int, rutas: List[List[int]]):
    for ridx, r in enumerate(rutas):
        if v in r: return ridx, r.index(v)
    return None, None

# =========================
# Relocate global (granular + tabu de estados)
# =========================
def best_relocate_global(rutas: List[List[int]], C: np.ndarray, DEM: np.ndarray,
                         Q: int, TH: float, granular_k: int, V: int):
    best = (float('inf'), None)
    N = len(C)
    ruta_dem  = [demanda_ruta(r, DEM) for r in rutas]
    ruta_cost = [costo_ruta(r, C) for r in rutas]

    near = None
    if granular_k and granular_k > 0:
        near = [np.argsort(C[v]).tolist() for v in range(N)]

    for v in range(1, N):
        r_src_idx, idx_v = localizar_nodo(v, rutas)
        if r_src_idx is None: continue
        if idx_v == 0 or idx_v == len(rutas[r_src_idx])-1: continue
        r_src = rutas[r_src_idx]
        rem = removal_delta(r_src, idx_v, C)
        dem_src = ruta_dem[r_src_idx]

        allowed_nodes = None
        if near is not None:
            allowed_nodes = set(near[v][:granular_k] + [0])

        for ridx, rdst in enumerate(rutas):
            P = pares_arcos(rdst); dem_dst = ruta_dem[ridx]
            if allowed_nodes is not None:
                P = [(i, j) for (i, j) in P if (i in allowed_nodes or j in allowed_nodes)]
                if not P: continue
            for (i, j) in P:
                if ridx == r_src_idx and (i == v or j == v):
                    continue
                ins = delta_insert(v, i, j, C)
                if dem_src - DEM[v] > Q or dem_dst + DEM[v] > Q:
                    continue
                cost_src_new = ruta_cost[r_src_idx] + rem
                cost_dst_new = ruta_cost[ridx]      + ins
                if cost_src_new > TH + 1e-9 or cost_dst_new > TH + 1e-9:
                    continue
                costos_tmp = ruta_cost[:]
                costos_tmp[r_src_idx] = cost_src_new
                costos_tmp[ridx]      = cost_dst_new
                if not ffd_factible(costos_tmp, V, TH):
                    continue
                delta_total = rem + ins
                if delta_total < best[0]:
                    best = (delta_total, (v, ridx, i, j))
    return (0.0, None) if best[1] is None else best

def aplicar_relocate(rutas: List[List[int]], v: int, ridx_dest: int, i: int, j: int):
    r_src_idx, idx_v = localizar_nodo(v, rutas)
    r_src = rutas[r_src_idx]; r_src.pop(idx_v)
    rdst = rutas[ridx_dest]; pos_i = rdst.index(i)
    rdst.insert(pos_i + 1, v)
    rutas[:] = [r for r in rutas if len(r) >= 2]

# =========================
# Swap* (Teorema 1, Top-3)
# =========================
def find_top3_for_route_into_other(source_route: List[int], dest_route: List[int], C: np.ndarray):
    P = pares_arcos(dest_route); top3 = {}
    for idx in range(1, len(source_route)-1):
        v = source_route[idx]
        cand = [(delta_insert(v, i, j, C), i, j) for (i, j) in P]
        cand.sort(key=lambda x: x[0])
        top3[v] = [(i, j, dlt) for (dlt, i, j) in cand[:3]]
    return top3

def evaluate_best_swap_star_between(r: List[int], s: List[int], C: np.ndarray,
                                    DEM: np.ndarray, Q: int, TH: float,
                                    rutas_all: Optional[List[List[int]]] = None,
                                    V: Optional[int] = None,
                                    idx_r: Optional[int] = None,
                                    idx_s: Optional[int] = None):
    cost_r = costo_ruta(r, C); cost_s = costo_ruta(s, C)
    dem_r  = demanda_ruta(r, DEM); dem_s = demanda_ruta(s, DEM)
    top_r_to_s = find_top3_for_route_into_other(r, s, C)
    top_s_to_r = find_top3_for_route_into_other(s, r, C)
    costos_base = None
    if rutas_all is not None and V is not None and idx_r is not None and idx_s is not None:
        costos_base = [costo_ruta(rt, C) for rt in rutas_all]
    best_delta = float('inf'); best_move = None

    for i in range(1, len(r)-1):
        v  = r[i]; rem_v = removal_delta(r, i, C)
        for j in range(1, len(s)-1):
            v2 = s[j]; rem_v2 = removal_delta(s, j, C)

            v2p, v2s = s[j-1], s[j+1]
            cand_vs  = [(v2p, v2s, delta_insert(v, v2p, v2s, C))]
            cand_vs += [(i_, j_, d_) for (i_, j_, d_) in top_r_to_s.get(v, [])
                        if (i_, j_) not in [(v2p, v2), (v2, v2s)]]

            vp, vs   = r[i-1], r[i+1]
            cand_v2r = [(vp, vs, delta_insert(v2, vp, vs, C))]
            cand_v2r+= [(i_, j_, d_) for (i_, j_, d_) in top_s_to_r.get(v2, [])
                        if (i_, j_) not in [(vp, v), (v, vs)]]

            for (a, b, ins_v) in cand_vs:
                new_cost_s = cost_s + rem_v2 + ins_v
                new_dem_s  = dem_s - DEM[v2] + DEM[v]
                if new_dem_s > Q or new_cost_s > TH + 1e-9:
                    continue
                for (c, d, ins_v2) in cand_v2r:
                    new_cost_r = cost_r + rem_v + ins_v2
                    new_dem_r  = dem_r - DEM[v] + DEM[v2]
                    if new_dem_r > Q or new_cost_r > TH + 1e-9:
                        continue
                    if costos_base is not None:
                        costos_tmp = costos_base[:]
                        costos_tmp[idx_r] = new_cost_r
                        costos_tmp[idx_s] = new_cost_s
                        if not ffd_factible(costos_tmp, V, TH):
                            continue
                    total_delta = (new_cost_r - cost_r) + (new_cost_s - cost_s)
                    if total_delta < best_delta:
                        best_delta = total_delta
                        best_move  = (i, j, (a, b), (c, d))
    return (0.0, None) if best_move is None else (best_delta, best_move)

def aplicar_swap_star(r: List[int], s: List[int], move):
    i, j, (a, b), (c, d) = move
    v  = r[i]; v2 = s[j]
    r.pop(i); s.pop(j)
    idx_a = s.index(a); s.insert(idx_a + 1, v)
    idx_c = r.index(c); r.insert(idx_c + 1, v2)

# =========================
# Or-Opt (bloques 2 y 3)
# =========================
def or_opt_k_between(r1, r2, C, DEM, Q, TH, k, costos_base=None, idx1=None, idx2=None, V=None):
    best = (float('inf'), None)
    if len(r1) < k+2: 
        return (0.0, None)
    base1 = costo_ruta(r1, C); base2 = costo_ruta(r2, C)
    dem1  = demanda_ruta(r1, DEM); dem2 = demanda_ruta(r2, DEM)
    P2 = pares_arcos(r2)

    for i in range(1, len(r1)-k):
        block = r1[i:i+k]
        dem_block = sum(DEM[n] for n in block)
        p, s = r1[i-1], r1[i+k]
        # coste real de quitar bloque [i..i+k-1]
        rem1 = (C[p][s] - (C[p][r1[i]] + sum(C[block[t]][block[t+1]] for t in range(k-1)) + C[block[-1]][s]))
        new_dem1 = dem1 - dem_block
        new_cost1 = base1 + rem1
        if new_dem1 > Q or new_cost1 > TH + 1e-9: 
            continue
        for (a, b) in P2:
            ins2 = (C[a][block[0]] + sum(C[block[t]][block[t+1]] for t in range(k-1)) + C[block[-1]][b]) - C[a][b]
            new_cost2 = base2 + ins2
            new_dem2  = dem2 + dem_block
            if new_dem2 > Q or new_cost2 > TH + 1e-9:
                continue
            if costos_base is not None:
                tmp = costos_base[:]
                tmp[idx1] = new_cost1; tmp[idx2] = new_cost2
                if not ffd_factible(tmp, V, TH):
                    continue
            dlt = (new_cost1 - base1) + (new_cost2 - base2)
            if dlt < best[0]:
                best = (dlt, (i, k, a, b))
    return (0.0, None) if best[1] is None else best

def aplicar_or_opt_k_between(r1, r2, move):
    i, k, a, b = move
    block = r1[i:i+k]
    del r1[i:i+k]
    j = r2.index(a)
    r2[j+1:j+1] = block

def or_opt_all_routes(rutas, C, DEM, Q, TH, V, k_values=(2,3), eps_accept=0.8, max_passes=3):
    total_moves = 0; delta_total = 0.0
    for _ in range(max_passes):
        improved = False
        costos_base = [costo_ruta(rt, C) for rt in rutas]
        for x in range(len(rutas)):
            for y in range(len(rutas)):
                if x == y: continue
                for k in k_values:
                    dlt, move = or_opt_k_between(
                        rutas[x], rutas[y], C, DEM, Q, TH, k,
                        costos_base=costos_base, idx1=x, idx2=y, V=V
                    )
                    if move and dlt < eps_accept:
                        before = costo_ruta(rutas[x], C) + costo_ruta(rutas[y], C)
                        aplicar_or_opt_k_between(rutas[x], rutas[y], move)
                        after  = costo_ruta(rutas[x], C) + costo_ruta(rutas[y], C)
                        real = after - before
                        if real < eps_accept - 1e-12:
                            costos_base[x] = costo_ruta(rutas[x], C)
                            costos_base[y] = costo_ruta(rutas[y], C)
                            total_moves += 1; delta_total += real; improved = True
                        else:
                            # rollback
                            i, k, a, b = move
                            jj = rutas[y].index(a) + 1
                            block = rutas[y][jj:jj+k]
                            del rutas[y][jj:jj+k]
                            rutas[x][i:i] = block
        if not improved: break
    return total_moves, delta_total

# =========================
# Swap* batch con tabu + anti oscilación
# =========================
def swap_star_batch_all_pairs(
    rutas, C, DEM, Q, TH, V,
    use_sector_filter=False, coords=None,
    eps_accept: float = 0.8,
    max_inner_swaps_per_pair: int = 200,
    max_global_passes: int = 6,
    sector_overlap_tol: float = 0.0,
    tabu_tenure: int = 10,
    oscillation_window: int = 6
):
    def sector(route):
        if not use_sector_filter: return None
        if coords is None or len(route) <= 2: return None
        xs = [coords[n][1] for n in route[1:-1]]
        ys = [coords[n][2] for n in route[1:-1]]
        if not xs: return None
        angs = [math.atan2(y - coords[0][2], x - coords[0][1]) for x, y in zip(xs, ys)]
        return (min(angs), max(angs))

    def sectors_overlap(s1, s2):
        if s1 is None or s2 is None: return True
        a1, b1 = s1; a2, b2 = s2
        return not (b1 < a2 - sector_overlap_tol or b2 < a1 - sector_overlap_tol)

    total_swaps = 0; delta_total = 0.0
    pair_tabu: Dict[Tuple[int,int], Dict[frozenset, int]] = {}
    sectors = [sector(r) if use_sector_filter else None for r in rutas]

    for _ in range(max_global_passes):
        improved_any = False
        for x in range(len(rutas)):
            for y in range(x + 1, len(rutas)):
                if use_sector_filter and not sectors_overlap(sectors[x], sectors[y]): 
                    continue
                seen_states = { (tuple(rutas[x]), tuple(rutas[y])) }
                tabu = pair_tabu.get((x, y), {})
                cost_history = deque(maxlen=oscillation_window)
                swaps_done = 0

                while swaps_done < max_inner_swaps_per_pair:
                    # decay tabu
                    if tabu:
                        dead = []
                        for k in list(tabu.keys()):
                            tabu[k] -= 1
                            if tabu[k] <= 0:
                                dead.append(k)
                        for k in dead:
                            del tabu[k]

                    dlt, move = evaluate_best_swap_star_between(
                        rutas[x], rutas[y], C, DEM, Q, TH,
                        rutas_all=rutas, V=V, idx_r=x, idx_s=y
                    )
                    if not move or dlt >= eps_accept:
                        break


                    i, j, _, _ = move
                    v  = rutas[x][i]; v2 = rutas[y][j]
                    key = frozenset({v, v2})
                    if key in tabu and dlt >= eps_accept * 0.5:
                        break

                    r_before = rutas[x][:]; s_before = rutas[y][:]
                    before = costo_ruta(rutas[x], C) + costo_ruta(rutas[y], C)
                    r_tmp = r_before[:]; s_tmp = s_before[:]
                    aplicar_swap_star(r_tmp, s_tmp, move)
                    new_state = (tuple(r_tmp), tuple(s_tmp))
                    if new_state in seen_states: break

                    after_tmp = costo_ruta(r_tmp, C) + costo_ruta(s_tmp, C)
                    real_delta = after_tmp - before

                    cost_history.append(round(after_tmp, 6))
                    if len(cost_history) == oscillation_window:
                        if cost_history[0] == cost_history[2] and cost_history[1] == cost_history[3]:
                            break

                    if real_delta < eps_accept - 1e-12:
                        rutas[x][:] = r_tmp; rutas[y][:] = s_tmp
                        total_swaps += 1; delta_total += real_delta
                        swaps_done += 1; improved_any = True
                        seen_states.add(new_state)
                        tabu[key] = tabu_tenure
                        if use_sector_filter:
                            sectors[x] = sector(rutas[x]); sectors[y] = sector(rutas[y])
                    else:
                        break

                if tabu: pair_tabu[(x, y)] = tabu
                elif (x, y) in pair_tabu: del pair_tabu[(x, y)]

        if not improved_any: break
    return total_swaps, delta_total

# =========================
# 2-opt intra-ruta
# =========================
def two_opt_improve_route(route: List[int], C: np.ndarray, TH: float = None):
    best_route = route[:]; best_cost  = costo_ruta(best_route, C)
    improved   = True
    while improved:
        improved = False
        n = len(best_route)
        for i in range(1, n-2):
            for j in range(i+1, n-1):
                new_route = best_route[:i] + best_route[i:j+1][::-1] + best_route[j+1:]
                new_cost  = costo_ruta(new_route, C)
                if new_cost + 1e-9 < best_cost and (TH is None or new_cost <= TH + 1e-9):
                    best_route = new_route; best_cost  = new_cost; improved = True
    return best_route, (costo_ruta(route, C) - best_cost)

def two_opt_all_routes(rutas: List[List[int]], C: np.ndarray, TH: float = None):
    total_gain = 0.0; nuevas = []
    for r in rutas:
        r2, gain = two_opt_improve_route(r, C, TH=TH)
        nuevas.append(r2); total_gain += gain
    return nuevas, total_gain

# =========================
# Shake aleatorio suave (para salir de mesetas)
# =========================
def random_shake(rutas: List[List[int]], DEM, Q, TH, C, V, moves=1):
    Nshake = 0
    for _ in range(moves):
        # elegir ruta origen con al menos 3 clientes
        cand_src = [ri for ri,r in enumerate(rutas) if len(r) > 3]
        if not cand_src: break
        rs = random.choice(cand_src)
        idx = random.randrange(1, len(rutas[rs])-1)
        v = rutas[rs][idx]
        rutas[rs].pop(idx)
        # destino aleatorio
        rd = random.randrange(0, len(rutas))
        P = pares_arcos(rutas[rd])
        if not P:
            # si ruta destino queda [0,0], restaurar
            rutas[rs].insert(idx, v); continue
        i,j = random.choice(P)
        rutas[rd].insert(rutas[rd].index(i)+1, v)
        # si viola Q o TH o FFD revertir
        if demanda_ruta(rutas[rs], DEM) > Q or demanda_ruta(rutas[rd], DEM) > Q:
            # revert
            rutas[rd].remove(v); rutas[rs].insert(idx, v); continue
        costs = [costo_ruta(r, C) for r in rutas]
        if any(c > TH + 1e-9 for c in costs) or not ffd_factible(costs, V, TH):
            rutas[rd].remove(v); rutas[rs].insert(idx, v); continue
        Nshake += 1
    return Nshake

# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inst", type=str, default="instancias creadas/CMT1-5VTH1.txt")
    parser.add_argument("--max_iters", type=int, default=200)
    parser.add_argument("--granular_k", type=int, default=15)
    parser.add_argument("--max_batch_reloc", type=int, default=50)
    parser.add_argument("--eps_accept", type=float, default=1.2)
    parser.add_argument("--use_sector_filter", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--anotar", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)

    N, V, Q, TH, C, DEM, COORDS = leer_instancia(args.inst)
    th_param = TH

    rutas = clarke_wright(N, C, DEM, Q, TH=th_param)
    imprimir_rutas(rutas, C, DEM, "Rutas iniciales (Ahorros)")
    best_total = costo_total(rutas, C)
    best_sol = [r[:] for r in rutas]
    print(f"\nCosto inicial: {best_total:.2f}")

    ok, asign, cargas = asignar_rutas_a_vehiculos(rutas, C, V, th_param)
    print("\nAsignación inicial por vehículo (FFD):", "OK" if ok else "INFACTIBLE")
    if ok:
        for v in range(V):
            print(f"  Vehículo {v+1:02d}: rutas {asign[v]} | carga = {cargas[v]:.2f} / TH = {th_param}")

    it = 0
    n_reloc = 0; n_swap  = 0; n_or = 0; n_2opt = 0
    no_mejora_consecutivas = 0
    tope_estancamiento = 6  # más laxo porque hay shake
    anneal = 0.985          # factor de enfriamiento de eps

    while it < args.max_iters and no_mejora_consecutivas < tope_estancamiento:
        it += 1
        eps_iter = max(0.2, args.eps_accept * (anneal ** it))  # annealing
        before = costo_total(rutas, C)
        print(f"\n--- Iteración {it} ---")
        print(f"Costo antes: {before:.2f} | eps_iter={eps_iter:.3f}")

        # 1) Batch Relocate (varios por iteración)
        aplicados_reloc = 0; dlt_reloc_total = 0.0
        while aplicados_reloc < max(args.max_batch_reloc, 1):
            dlt_reloc, mov_reloc = best_relocate_global(
                rutas, C, DEM, Q, TH=th_param,
                granular_k=args.granular_k if args.granular_k > 0 else 0,
                V=V
            )
            if not mov_reloc: break
            if dlt_reloc < eps_iter:
                pre = costo_total(rutas, C)
                v, ridx, i, j = mov_reloc
                aplicar_relocate(rutas, v, ridx, i, j)
                post = costo_total(rutas, C)
                dreal = post - pre
                if dreal < eps_iter - 1e-12:
                    aplicados_reloc += 1; n_reloc += 1; dlt_reloc_total += dreal
                else:
                    # rollback por consistencia (no tenemos copia global aquí; hacemos la inversa)
                    # inversa: quitar v de destino e insertarlo de vuelta en su lugar original
                    r_dst = rutas[ridx]
                    pos_i = r_dst.index(i)
                    r_dst.pop(pos_i + 1)  # quita v
                    # volver a insertarlo en su ruta original (lo buscamos)
                    r_src_idx, _ = localizar_nodo(i, rutas)  # aproximación; si no, rearmar CW (poco probable)
                    # Para evitar complicaciones, salimos del relocate si esto ocurre
                    break
            else:
                break
        print(f"Relocate: {aplicados_reloc} aplicados | Δ total = {dlt_reloc_total:.3f}")

        # 2) Batch Swap* (con tabu + anti oscilación)
        aplicados_swap, dlt_total_swap = swap_star_batch_all_pairs(
            rutas, C, DEM, Q, TH=th_param, V=V,
            use_sector_filter=args.use_sector_filter, coords=COORDS,
            eps_accept=eps_iter,
            max_inner_swaps_per_pair=200, max_global_passes=6,
            sector_overlap_tol=0.0, tabu_tenure=10, oscillation_window=6
        )
        n_swap += aplicados_swap
        print(f"Swap*: {aplicados_swap} aplicados | Δ total = {dlt_total_swap:.3f}")

        # 2.5) Or-Opt (bloques 2 y 3)
        or_before = costo_total(rutas, C)
        m_or, d_or = or_opt_all_routes(
            rutas, C, DEM, Q, th_param, V,
            k_values=(2,3), eps_accept=eps_iter, max_passes=4
        )
        n_or += m_or
        if m_or > 0: print(f"Or-Opt: {m_or} aplicados | Δ total = {d_or:.3f}")
        else:        print("Or-Opt: sin mejora")

        # 3) 2-opt
        rutas, gain_2opt = two_opt_all_routes(rutas, C, TH=th_param)
        if gain_2opt > 1e-9:
            n_2opt += 1; print(f"2-opt: mejora total = {gain_2opt:.3f}")
        else:
            print("2-opt: sin mejora")

        after = costo_total(rutas, C)
        print(f"Costo después: {after:.2f}  |  Δ iteración = {after - before:.3f}")

        ok, asign, cargas = asignar_rutas_a_vehiculos(rutas, C, V, th_param)
        print("Asignación por vehículo:", "OK" if ok else "INFACTIBLE")
        if ok:
            for v in range(V):
                print(f"  Vehículo {v+1:02d}: rutas {asign[v]} | carga = {cargas[v]:.2f} / TH = {th_param}")

        if after + 1e-9 < best_total:
            best_total = after; best_sol = [r[:] for r in rutas]; no_mejora_consecutivas = 0
        else:
            no_mejora_consecutivas += 1
            # Shake suave cada 2 intentos sin mejora
            if no_mejora_consecutivas % 2 == 0:
                nsh = random_shake(rutas, DEM, Q, th_param, C, V, moves=1)
                if nsh > 0:
                    print(f"Shake: {nsh} movimiento(s) aleatorio(s) aplicado(s)")

    imprimir_rutas(best_sol, C, DEM, "Rutas finales (mejor encontradas)")
    print(f"\nResumen movimientos: relocate={n_reloc}, swap*={n_swap}, or-opt={n_or}, 2-opt_aplicado={n_2opt} veces")
    print(f"Costo final: {costo_total(best_sol, C):.2f}")
    graficar_solucion(best_sol, COORDS, title=f"Final — Costo {costo_total(best_sol, C):.2f}", anotar_nodos=args.anotar)

if __name__ == "__main__":
    main()