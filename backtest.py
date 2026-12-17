"""Backtest v2 · mismas reglas que la v8.6 del Excel. Se corre a mano desde GitHub (Actions → Backtest RS → Run workflow).

Para cada fecha (cada 5 sesiones, ~8 años): ¿cuánto le ganó cada acción al S&P 500 20 y 60 sesiones después?
Se compara cada modo contra la BASE (todas las que pasan el filtro base ese mismo día).
  Filtro base: Etapa 2 (Minervini) + volumen promedio 2M+ y ADR 3%+ (Jeff Sun)
  Modo 1 RS Rating 80+ (O'Neil) · Modo 2 RS Máx. 250 hoy o hace ≤5 días (IBD/Fred6724), separado en antes / con el precio
  Modo 3 Sacudida = Punto Azul v3 en las últimas 5 velas · Modo 4 Nuevas Líderes = top 3% de 1 mes (Qullamaggie)
Industrias (IBD): ranking de 6 meses → Líder (top 20%), Emergente, Pierde Fuerza, Evitar (10% peor), Neutral.
  a) ¿Rinde más el GRUPO según su estado?  b) ¿Rinde más la ACCIÓN si su industria es Líder o Emergente (alineada)?
Salida: output/backtest_modos.csv, output/backtest_industrias.csv y output/backtest_resumen.txt
Ojo: solo acciones que cotizan hoy y su industria de hoy (sesgo de supervivencia). Lo útil es la DIFERENCIA contra la base.
"""
import numpy as np, pandas as pd, time
import rs_motor as m

H_FWD = (20, 60)
PASO = 5
VOL_MIN, ADR_MIN = 2.0, 3.0            # Jeff Sun
TOP, BOT = 40 / 197, 20 / 197          # IBD: top 40 y 20 peores de 197 grupos

def preparar(px, b):
    piv = lambda c: px.pivot(index='Date', columns='Ticker', values=c).sort_index().astype('float32')
    C = piv('Close'); H = piv('High').reindex(C.index); L = piv('Low').reindex(C.index); V = piv('Volume').reindex(C.index)
    return C, H, L, V, b.reindex(C.index).ffill()

def calcular(C, H, L, V, b, clas):
    idx = np.arange(len(C))
    IDX = pd.DataFrame(np.repeat(idx[:, None], C.shape[1], 1).astype('float32'), index=C.index, columns=C.columns)
    sc = sum(w * (C / C.shift(k) - 1) for k, w in ((63, .4), (126, .2), (189, .2), (252, .2)))
    rating = np.floor(sc.rank(axis=1, pct=True) * 99.999).clip(1, 99)
    R = C.div(b, axis=0)
    nh = R >= R.shift(1).rolling(250, min_periods=120).max()
    last = pd.DataFrame(np.where(nh, idx[:, None], np.nan), index=C.index, columns=C.columns).ffill()
    dias = (IDX - last).where(lambda d: d <= 60)
    pnh = C >= C.shift(1).rolling(250, min_periods=120).max()
    s50, s150, s200 = (C.rolling(k).mean() for k in (50, 150, 200))
    lo52 = L.rolling(252, min_periods=200).min(); hi52 = H.rolling(252, min_periods=200).max()
    etapa2 = (C > s150) & (C > s200) & (s150 > s200) & (s200 > s200.shift(20)) & (s50 > s150) & (s50 > s200) & \
             (C > s50) & (C >= 1.3 * lo52) & (C >= 0.75 * hi52)
    adr = ((H / L).rolling(20).mean() - 1) * 100
    vol = V.rolling(50).mean() / 1e6
    dv = (C * V).rolling(50).mean() / 1e6
    base = etapa2 & (vol >= VOL_MIN) & (adr >= ADR_MIN)
    # Punto Azul v3
    pxmax = C.rolling(252, min_periods=252).max(); below = (pxmax - C) / pxmax * 100
    pa = (R > R.rolling(252, min_periods=252).max().shift(1)) & (below >= 3) & (below <= 15) & (C > s50) & (s50 > s50.shift(5))
    lastpa = pd.DataFrame(np.where(pa, idx[:, None], np.nan), index=C.index, columns=C.columns).ffill()
    pa_dias = IDX - lastpa
    # Qullamaggie: top 3% de 1 mes dentro de $1+ y $1.5M+/día
    qb = (C >= 1) & (dv >= 1.5)
    r1m = (C / C.shift(20) - 1).where(qb)
    top3 = r1m.rank(axis=1, pct=True) >= 0.97
    # ---- industrias: índice equiponderado diario de las acciones líquidas, ÷ SPX, ranking de 6 meses
    ind = clas.set_index('Ticker')['Industry'].reindex(C.columns)
    ok = ind.notna().values
    Cg, qg, indg = C.loc[:, ok], qb.loc[:, ok], ind[ok]
    ret = (Cg / Cg.shift(1) - 1).clip(-.5, .5).where(qg)
    gmean = ret.T.groupby(indg.values).mean().T
    gcount = ret.notna().T.groupby(indg.values).sum().T
    gidx = (1 + gmean.fillna(0)).cumprod()
    gr = gidx.div(b, axis=0)
    rs6 = (gr / gr.shift(126) - 1).where(gcount >= 5)
    puesto = rs6.rank(axis=1, ascending=False, method='min')
    n = puesto.notna().sum(axis=1)
    top = pd.DataFrame(np.repeat((n * TOP).values[:, None], puesto.shape[1], 1), index=puesto.index, columns=puesto.columns)
    bot = pd.DataFrame(np.repeat((n - n * BOT).values[:, None], puesto.shape[1], 1), index=puesto.index, columns=puesto.columns)
    p3, p6 = puesto.shift(15), puesto.shift(30)
    est = pd.DataFrame('Neutral', index=puesto.index, columns=puesto.columns)
    est = est.mask(puesto > bot, 'Evitar')
    est = est.mask((puesto > top) & ((p3 <= top) | (p6 <= top)), 'Pierde Fuerza')
    est = est.mask(puesto <= top, 'Líder')
    est = est.mask((puesto <= top) & (p6 > top), 'Emergente')
    est = est.where(puesto.notna())
    # estado de la industria de cada acción
    est_acc = est.reindex(columns=ind.values)
    est_acc.columns = C.columns
    alineada = est_acc.isin(['Líder', 'Emergente'])
    solo_lider = est_acc == 'Líder'
    modos = {
        '0 · Base (filtro base)': base,
        '1 · RS Rating 80+': base & (rating >= 80),
        '2 · RS Máx. 250 (≤5 días)': base & (dias <= 5),
        '2a · … antes que el precio': base & (dias <= 5) & ~pnh,
        '2b · … con el precio en máx.': base & (dias <= 5) & pnh,
        '3 · Sacudida (Punto Azul v3 ≤5 velas)': base & (pa_dias <= 5),
        '4 · Nuevas Líderes (top 3% 1M)': base & top3,
    }
    return modos, alineada, solo_lider, est, gr

def resumir(series, etiqueta, regimen, filas):
    for h, v in series.items():
        for reg in ('Todo', 'SPX sobre SMA200', 'SPX bajo SMA200'):
            w = v if reg == 'Todo' else v[regimen.loc[v.index.get_level_values(0)].values == reg]
            if len(w) < 30: continue
            filas.append({**etiqueta, 'Horizonte': f'{h} sesiones', 'Mercado': reg, 'Señales': len(w),
                          'Exceso_promedio_%': round(float(w.mean()), 2), 'Exceso_mediano_%': round(float(w.median()), 2),
                          'Gana_al_SPX_%': round(float((w > 0).mean() * 100), 1), 'Gana_+20%_%': round(float((w > 20).mean() * 100), 1)})

def main():
    t0 = time.time()
    m.HIST = '8y'
    tick = m.universo()
    _, b = m.benchmark()
    px, _ = m.descargar(tick)
    clas = pd.read_csv(m.OUT + 'clasificacion.csv')
    C, H, L, V, b = preparar(px, b)
    print('datos', C.shape, round((time.time() - t0) / 60, 1), 'min', flush=True)
    modos, alineada, solo_lider, est, gr = calcular(C, H, L, V, b, clas)
    fwd = {h: (C.shift(-h) / C - 1).sub(b.shift(-h) / b - 1, axis=0) * 100 for h in H_FWD}
    regimen = pd.Series(np.where(b > b.rolling(200).mean(), 'SPX sobre SMA200', 'SPX bajo SMA200'), index=C.index)
    fechas = C.index[300:-60:PASO]
    filas = []
    for nombre, mask in modos.items():
        for sub, extra in (('Todas', None), ('Industria Líder o Emergente', alineada), ('Industria solo Líder', solo_lider), ('Industria NO Líder', ~solo_lider), ('Industria NO alineada', ~alineada)):
            mk = mask.loc[fechas] if extra is None else (mask & extra).loc[fechas]
            ser = {h: fwd[h].loc[fechas].where(mk).stack().dropna() for h in H_FWD}
            resumir(ser, {'Modo': nombre, 'Industria': sub}, regimen, filas)
        print(nombre, 'ok', flush=True)
    out = pd.DataFrame(filas)
    # industrias: rendimiento del GRUPO (vs SPX) según su estado
    gfwd = {h: (gr.shift(-h) / gr - 1) * 100 for h in H_FWD}
    gfil = []
    for e in ('Líder', 'Emergente', 'Pierde Fuerza', 'Neutral', 'Evitar'):
        ser = {h: gfwd[h].loc[fechas].where(est.loc[fechas] == e).stack().dropna() for h in H_FWD}
        resumir(ser, {'Estado industria': e}, regimen, gfil)
    gout = pd.DataFrame(gfil)
    out.to_csv(m.OUT + 'backtest_modos.csv', index=False)
    gout.to_csv(m.OUT + 'backtest_industrias.csv', index=False)
    with open(m.OUT + 'backtest_resumen.txt', 'w') as fh:
        fh.write(f'Periodo {fechas[0].date()} a {fechas[-1].date()} · {C.shape[1]} acciones · cada {PASO} sesiones · '
                 f'{round((time.time() - t0) / 60, 1)} min\n\nMODOS (exceso vs SPX)\n')
        fh.write(out.to_string(index=False))
        fh.write('\n\nINDUSTRIAS (grupo vs SPX según su estado IBD)\n')
        fh.write(gout.to_string(index=False))
    print(gout.to_string(index=False))

if __name__ == '__main__':
    main()
