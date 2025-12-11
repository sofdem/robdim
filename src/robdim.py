#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Optimal sizing of a stand-alone microgrid wind-PV-battery
Implementation of Billionnet, Costa, Poirion (2016) Robust optimal sizing of a hybrid energy stand-alone system
https://hal.archives-ouvertes.fr/hal-01413112/document

Demand and ENR production forecasts are given for 1 year at 1 hour discretization step

Robust optimization:
- deviations from nominal values allowed under a limited budget (number of days) and max amplitude
- optimize for worst-case scenario

Bilevel optimization:
- UP level = static sizing of battery/PV/Wind of minimum installation + operation cost
- LOW level = control of battery/generator of minimum operation cost to meet the fatal demand on 1 year

Benders decomposition:
1/ solve relaxed UP without opex -> get optimal size x* and LB
2/ solve LOWdual(x*) get dualopcost(x*) and UB
3/ bestUB = min(UB, bestUB) if bestUB - LB > tolerance, then STOP
4/ otherwise, add duality cut opex >= dualopcost(x) to UP and go to 1

@author: Sophie Demassey, Aurélien Havel, Dimitra Ignatiadis
"""

import gurobipy as gp
from gurobipy import GRB
import pandas as pd
import time


MAXITER = 200    # max number of iterations of the Benders method
OPTGAP = 1e-04   # max absolute tolerance between LB and UB
MAXCPU = 600     # max solution time (seconds)

# components to install (PV, wind, battery): unit cost (in euros per installed unit) and max number
comp, cost, nmax = gp.multidict({
    'p': [280, 120],
    'w': [295, 120],
    'b': [26, 700]})

# uncertainties (on solar, wind, demand): max deviation ratio [0,1] from forecast, max number of occurences (in days)
uncertain, devmax, ndevmax = gp.multidict({
    'p': [0, 0],
    'w': [0, 0],
    'd': [0.1, 100]})

# battery operational states (load, in, out): capacity (in kWh) and conversion efficiency
bstate, bcapa, beff = gp.multidict({
    'l':   [2.16, 1], 
    'in':  [0.11, 1],
    'out': [2.16, 0.85]})

# diesel generator unit cost (in euros per KWh)
gencost = 3.9

# discretized horizon:  1 year at the hourly step
hours = 24 * 365
horizon = range(hours)
# horizon_bat = Hour[0:Hours:24]
# horizon_nobat = [Hour[h] for h in range(Hours) if h % 24]

instance = pd.read_csv('../data/minessota.csv')
datanames = {"d": "LOAD", "p": "PPV", "w": "PWIND"}


def nv(k: str, t: int) -> float:
    """
    return the nominal value of time profile k at period t
    :param k: the name of the profile d:demand, p:pv, w:wind
    :param t: the period number
    :return: the nomina value of time profile k at period t
    """
    return float(instance[datanames[k]][t])


def build_upper_model() -> gp.Model:
    """
    create the upper level (relaxed) model
    UP: min_{x, z}  cost.x + z: x <= Nmax
    x(i) = number of installed units of component i (PV, Wind, Battery)
    Nmax(i) = max number of units to install of component i (PV, Wind, Battery)
    z = operational cost
    :return: the upper level model
    """
    m = gp.Model("up_sizing")
    m.params.outputflag = 0
    m._inst = m.addVars(comp, ub=nmax, vtype=GRB.INTEGER, obj=cost, name="x")  # x: number of installed components
    m._opex = m.addVar(obj=1, name="z")  # total operation cost
    m.ModelSense = GRB.MINIMIZE
    return m


# noinspection PyTypeChecker
def build_lower_model() -> gp.Model:
    """
    create the lower level model

    LOWdual: max_{u,l,b,s,c} (D-P.x).b - maxv.x(b).c + Umax.x.l: b <= C, s<=eff(in).b+c(in), s>=eff(out).b-c(out),
                                                               s(t) >= eff(s).s(t+1) - c(s,t)
                                                               sum_t u(j,t)<=Umax(j), l <= C.u, l <= b,
    b(t) = dual variable for production/demand balance at period t
    s(t) = dual variable for storage conservation at period t
    c(k, t) = dual variable for maximal battery operation k (state, in, out) at period t
    l(j, t) = linearisation term for u(j,t).b(t) on commodity j (Demand, PV, Wind)
    u(j, t) = excess ratio [0,1] vs. nominal value at period t on commodity j (Demand, PV, Wind)

    given
    D(t) = demand at period t
    C(t) = unit cost for diesel generation at period t
    P(i,t).x(i) = production at period t for commodity i (PV, Wind)
    maxv(k,t) = maximum value for battery operation k (state, in, out) at period t
    eff(k) = efficiency [0,1] of battery operation k (state, in, out)
    Umax(j) = maximum number of occurences of uncertain deviation for commodity j (PV, Wind, Demand)

    :return: the lower level dual model (without the objective that depends on UP sizing x)
    """
    m = gp.Model("low_dual_operation")
    m.params.outputflag = 0
    ubal = m.addVars(hours, ub=gencost, name="bal")  # demand/supply balance
    ucap = m.addVars(bstate, hours, name="capa")  # storage capacity
    ustor = m.addVars(hours + 1, lb=-GRB.INFINITY, name="load")  # storage load balance
    uncert = m.addVars(uncertain, hours, vtype=GRB.BINARY, name="uncert")  # uncertainty
    ulin = m.addVars(uncertain, hours, name="lin")   # linearisation ubal * uncert

    m.addConstrs((ustor[t] <= beff['in'] * ubal[t] + ucap['in', t] for t in horizon), name='bin')
    m.addConstrs((ustor[t] >= beff['out'] * ubal[t] - ucap['out', t] for t in horizon), name='bout')
    m.addConstrs((ustor[t] >= beff['l'] * ustor[t+1] - ucap['l', t] for t in horizon), name='beq')

    m.addConstrs((ulin[u, t] <= gencost * uncert[u, t] for u in uncertain for t in horizon), name='lin1')
    m.addConstrs((ulin[u, t] <= ubal[t] for u in uncertain for t in horizon), name='lin2')
    m.addConstrs((gp.quicksum(uncert[u, t] for t in horizon) <= ndevmax[u] for u in uncertain), name='devMax')

    m.addConstr(ustor[hours] == 0, name='beqH')
    m._dbal = ubal
    m._dlin = ulin
    m._dcapa = ucap
    m._uncert = uncert
    return m


def opex(px, dbal, dlin, dcapa) -> gp.LinExpr:
    """
    get the linear expression for UP duality cut / LOW objective
    (D-P.x).b + Umax.x.l - maxv.x(b).c
    :param px: component sizing (variable in UP / fixed in LOW) [(PV, Wind, Battery)]
    :param dbal: dual for demand/production balance (fixed in UP / variable in LOW) [t]
    :param dlin: linearization term (fixed in UP / variable in LOW)  [(Demand, PV, Wind), t]
    :param dcapa: dual for maximal battery operation [(state, in, out), t]
    :return: a gurobipy linear expression
    """
    return gp.quicksum((nv("d", t) - nv("p", t) * px['p'] - nv("w", t) * px['w']) * dbal[t]
                       + nv("d", t) * devmax['d'] * dlin['d', t]
                       + nv("p", t) * px['p'] * devmax['p'] * dlin['p', t]
                       + nv("w", t) * px['w'] * devmax['w'] * dlin['w', t]
                       - px['b'] * gp.quicksum(bcapa[s] * dcapa[s, t] for s in bstate) for t in horizon)


def opexobj(mup: gp.Model, mlo: gp.Model) -> gp.LinExpr:
    """
    get the linear expression for the LOW objective on variables (b,l,c) given current UP solution (x)
    (D-P.x).b + Umax.x.l - maxv.x(b).c
    :param mup: UP model
    :param mlo: LOW model
    :return: gurobipy linear objective
    """
    return opex(mup.getAttr("X", mup._inst), mlo._dbal, mlo._dlin, mlo._dcapa)


def opexctr(mup: gp.Model, mlo: gp.Model) -> gp.LinExpr:
    """
    get the linear expression for the RHS duality cut in UP on variables (x) given current LOW solution (b,l,c)
    opex >= (D-P.x).b + Umax.x.l - maxv.x(b).c
    :param mup: UP model
    :param mlo: LOW model
    :return: gurobipy linear expression
    """
    return opex(mup._inst, mlo.getAttr("X", mlo._dbal), mlo.getAttr("X", mlo._dlin), mlo.getAttr("X", mlo._dcapa))

#   - xb * (sum(params["binMax"] * alin[h] + params["boutMax"] alout[h] for h in range(0, len(Hour) - 1))
#     + sum(params["bMax"] * alpha[h] for h in Hour_notbat))


def benders(mup: gp.Model, mlo: gp.Model) -> pd.DataFrame:

    df = pd.DataFrame(columns=["obj", "dim", "op", "np", "nw", "nb", "UB", "LB", "cpu", "cpudim", "cpuop"])
    df.index.name = "it"
    df.astype({"np": int, "nw": int, "nb": int})

    LB = 0
    UB = GRB.INFINITY

    start_time = time.time()
    for k in range(MAXITER):

        print("\n********************************************************************")
        print(f"[Step {k}]")
        
        # upper level: sizing
        startup = time.time()
        mup.optimize()
        cpu_dim = time.time() - startup
        print(str(mup.getAttr("X", mup._inst)))
        
        # lower level: operation
        startlo = time.time()
        mlo.setObjective(opexobj(mup, mlo), GRB.MAXIMIZE)
        mlo.optimize()
        cpu_pil = time.time() - startlo
        if mlo.status != GRB.status.OPTIMAL:
            print("solver status" + str(mlo.status))
       
        # add optimality cut
        mup.addConstr(mup._opex >= opexctr(mup, mlo), name="Z_{}".format(k))

        objup = mup.objVal - mup._opex.x
        objlo = mlo.objVal

        LB = mup.objVal
        UB = min(UB, objup + objlo)
        cpu = time.time() - start_time

        df.loc[k] = [objup + objlo, objup, objlo,
                     int(mup._inst['p'].x), int(mup._inst['w'].x), int(mup._inst['b'].x),
                     UB, LB, cpu, cpu_dim, cpu_pil]
        print(df.loc[k])

        if UB - LB <= OPTGAP or cpu >= MAXCPU:
            break
    return df


def print_stats(df: pd.DataFrame):
    ub = df.at[df.index[-1], "UB"]
    gap = (ub - df.at[df.index[-1], "LB"]) / ub
    s = f"obj: {ub:>0.2f}, gap: {gap:.2E}%, CPU: {df.at[df.index[-1], "cpu"]:>0.2f} it: {len(df.index)}\n"
    s += f"CPU Dim avg/max: {df['cpudim'].mean():>0.2f}/{df['cpudim'].max():>0.2f}\n"
    s += f"CPU Ope avg/max: {df['cpuop'].mean():>0.2f}/{df['cpuop'].max():>0.2f}\n"
    print(s)


def saveplan(mup: gp.Model, mlo: gp.Model):

    # distribution of demand deviations

    # optimal operation of the battery from the LOW dual solution after fixing binary variables
    slp = mlo.fixed()
    slp.optimize()
    bi = pd.Series([slp.getConstrByName(f"bin[{t}]").Pi for t in horizon], name="bat_in")
    bo = pd.Series([slp.getConstrByName(f"bout[{t}]").Pi for t in horizon], name="bat_out")
    be = pd.Series([slp.getConstrByName(f"beq[{t}]").Pi for t in horizon], name="bat_state")

    # nominal/robust profiles
    npv = pd.Series(instance['PPV'] * mup._inst['p'].x, name="nom_pv")
    upv = pd.Series([mlo._uncert['p', t].x for t in horizon], name="u_pv")
    pv = pd.Series(npv * (1 + devmax['p'] * upv), name="rob_pv")
    nwi = pd.Series(instance['PWIND'] * mup._inst['w'].x, name="nom_wind")
    uwi = pd.Series([mlo._uncert['w', t].x for t in horizon], name="u_wind")
    wi = pd.Series(nwi * (1 + devmax['w'] * uwi), name="rob_wind")
    ud = pd.Series([mlo._uncert['d', t].x for t in horizon], name="u_dem")
    d = pd.Series(instance['LOAD'] * (1 + devmax['d'] * ud), name="rob_dem")
    ndf = pd.Series(instance['LOAD'] - npv - nwi, name="nom_fatal")
    df = pd.Series(d - pv - wi, name="rob_fatal")

    res = pd.concat([npv, nwi, pv, wi, instance['LOAD'], d, ud, ndf, df, be, bi, bo], axis=1)
    res.index.name = "t"
    return res


if __name__ == '__main__':

    modelup = build_upper_model()
    modellow = build_lower_model()

    dfiter = benders(modelup, modellow)
    dfplanif = saveplan(modelup, modellow)

    print("\n********************************************************************")

    print_stats(dfiter)

    # Exportation des données en CSV
    dfiter.to_csv("../out/steps_poirion_gp.csv")
    dfplanif.to_csv("../out/final_poirion_gp.csv")

