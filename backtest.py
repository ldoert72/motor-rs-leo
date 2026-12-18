"""Backtest v3 (+ anticipación: estiradas vs quietas) · mismas reglas que la v8.6 del Excel. Se corre a mano desde GitHub (Actions → Backtest RS → Run workflow).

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
    return modos, alineada, solo_lider, est, gr, base, rating


def anticipacion(C, H, L, V, base, rating, solo_lider, modos, b):
    """v3 · ¿Conviene comprar líderes ESTIRADAS o QUIETAS? Universo: filtro base + RS 80+ (líderes).
    Medidas con fuente: ATR múltiplo de la SMA 50 (Jeff Sun) · rango que se contrae y volumen seco (VCP Minervini,
    anticipación Stockbee) · cerca de la EMA 8/21 (surfear la media, Qullamaggie). Los CORTES los decide este backtest."""
    prev = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - prev).abs(), (L - prev).abs()))
    atr = tr.rolling(14).mean()
    s50 = C.rolling(50).mean()
    atrx = ((C - s50) / s50) / (atr / C)                      # fórmula ATRx (indicadores basados en Jeff Sun)
    rng = (H / L - 1) * 100
    contr = rng.rolling(5).mean() / rng.rolling(20).mean()    # <1 = el rango se está achicando
    vseco = V.rolling(5).mean() / V.rolling(50).mean()        # <1 = volumen seco
    e8, e21 = C.ewm(span=8, adjust=False).mean(), C.ewm(span=21, adjust=False).mean()
    d8, d21 = (C - e8) / atr, (C - e21) / atr                 # distancia en ATR (negativo = debajo)
    hi52 = C.rolling(252, min_periods=200).max(); bajo = (1 - C / hi52) * 100
    estirada_reciente = (atrx >= 4).rolling(20).max().astype(bool)
    lid = base & (rating >= 80)
    # v3b: misma idea medida con ADR (lo que el Excel puede calcular con los datos que ya recibe)
    adr = ((H / L).rolling(20).mean() - 1) * 100
    adrx = ((C - s50) / s50) / (adr / 100)
    dadr21 = (C - e21) / (C * adr / 100)
    m1, m2, m3, m4 = (modos[k] for k in ('1 · RS Rating 80+', '2 · RS Máx. 250 (≤5 días)', '3 · Sacudida (Punto Azul v3 ≤5 velas)', '4 · Nuevas Líderes (top 3% 1M)'))
    nsen = m1.astype(int) + m2.astype(int) + m3.astype(int) + m4.astype(int)
    # v4: ¿qué orden dentro de la hoja Señales? Universo = filtro base + al menos 1 de los 4 modos
    sen = base & (nsen >= 1)
    rs1m = rating - rating.shift(20)
    ema = dadr21.abs() <= 1
    # v5 · Elite Swing Traders
    def col(x): return pd.DataFrame(np.repeat(x.values[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    bhi = b.rolling(252, min_periods=200).max(); enpico = b >= bhi
    pid = enpico.cumsum(); peor = (b / bhi - 1).groupby(pid).cummin() * 100       # peor caída desde el último máximo (como la franja)
    corr, retro = col(peor <= -10), col(peor <= -5)
    mkt_est = col(((b < b.ewm(span=21, adjust=False).mean()) | (b < b.rolling(50).mean())) & ((b / bhi - 1) <= -0.05))
    e21sube = e21 > e21.shift(5)
    est_scan = base & (C > e21) & e21sube & (bajo < 10)
    Cpk = C.where(col(enpico)).ffill(); bpk = b.where(enpico).ffill()
    relpk = (C / Cpk - 1).sub(b / bpk - 1, axis=0) * 100
    resist = base & (relpk.where(base).rank(axis=1, pct=True) >= 0.8)
    hv1 = (V >= V.rolling(252, min_periods=200).max()).rolling(10).max().astype(bool)
    hve = (V >= V.expanding(min_periods=500).max()).rolling(10).max().astype(bool)
    bret = b.pct_change()
    rdia = col(bret <= -0.01) & (C >= C.shift(1)) & (V > V.rolling(50).mean())
    rdias = rdia.astype(int).rolling(20).sum()
    r90 = base & (rating >= 90)
    G = {
        'R1 · Corrección (peor caída 10%+) · Señales RS 95-99': sen & corr & (rating >= 95),
        'R2 · Corrección · Señales RS 90-94': sen & corr & (rating >= 90) & (rating < 95),
        'R3 · Corrección · Señales RS 80-89': sen & corr & (rating >= 80) & (rating < 90),
        'R4 · Retroceso o más (5%+) · Señales RS 95-99': sen & retro & (rating >= 95),
        'R5 · Retroceso o más · Señales RS 90-94': sen & retro & (rating >= 90) & (rating < 95),
        'S0 · Mercado como EST (SPX bajo 21/50 y 5%+ abajo) · filtro base': base & mkt_est,
        'S1 · Escaneo EST completo (sobre EMA21 que sube + <10% del máx.)': est_scan & mkt_est,
        'S2 · Escaneo EST sin el corte de 10%': base & (C > e21) & e21sube & mkt_est,
        'S3 · Resistió: top 20% vs SPX desde el pico (como hoja Resistieron)': resist & mkt_est,
        'S4 · Resistió + escaneo EST': resist & est_scan & mkt_est,
        'V0 · RS 90+ (filtro base)': r90,
        'V1 · RS 90+ con HV1 (vol. más alto 1 año) en 10 días': r90 & hv1,
        'V2 · RS 90+ sin HV1': r90 & ~hv1,
        'V3 · RS 90+ con HVE (vol. más alto del historial) en 10 días': r90 & hve,
        'V4 · Señales con HV1 en 10 días': sen & hv1,
        'V5 · Señales sin HV1': sen & ~hv1,
        'Q1 · Base: 1 día resistió (SPX -1%+, acción verde con volumen) en 20d': base & (rdias == 1),
        'Q2 · Base: 2+ días resistió en 20d': base & (rdias >= 2),
        'Q3 · Base: ningún día resistió en 20d, con SPX que cayó 1%+ algún día': base & (rdias == 0) & col((bret <= -0.01).rolling(20).max().astype(bool)),
        'K0 · Señales (base + 1 modo o más)': sen,
        'K1 · Señales · RS < 80': sen & (rating < 80),
        'K2 · Señales · RS 80-89': sen & (rating >= 80) & (rating < 90),
        'K3 · Señales · RS 90-94': sen & (rating >= 90) & (rating < 95),
        'K4 · Señales · RS 95-99': sen & (rating >= 95),
        'L1 · Señales · en EMA 21 (±1 ADR)': sen & ema,
        'L2 · Señales · fuera de EMA 21': sen & ~ema,
        'L3 · Señales · RS 95-99 y en EMA 21': sen & (rating >= 95) & ema,
        'L4 · Señales · RS 90-94 y en EMA 21': sen & (rating >= 90) & (rating < 95) & ema,
        'L5 · Señales · RS 80-89 y en EMA 21': sen & (rating >= 80) & (rating < 90) & ema,
        'M1 · Señales · a <5% del máx. 52s': sen & (bajo < 5),
        'M2 · Señales · 5-10% bajo el máx.': sen & (bajo >= 5) & (bajo < 10),
        'M3 · Señales · 10-15% bajo el máx.': sen & (bajo >= 10) & (bajo < 15),
        'M4 · Señales · 15-25% bajo el máx.': sen & (bajo >= 15) & (bajo < 25),
        'M5 · Señales · 25%+ bajo el máx.': sen & (bajo >= 25),
        'N1 · Señales · Estirada < 3': sen & (adrx < 3),
        'N2 · Señales · Estirada 3-6': sen & (adrx >= 3) & (adrx < 6),
        'N3 · Señales · Estirada 6-12': sen & (adrx >= 6) & (adrx < 12),
        'N4 · Señales · Estirada 12+': sen & (adrx >= 12),
        'P1 · Señales · RS bajó en el mes': sen & (rs1m < 0),
        'P2 · Señales · RS subió 0-5 en el mes': sen & (rs1m >= 0) & (rs1m <= 5),
        'P3 · Señales · RS subió 6+ en el mes': sen & (rs1m > 5),
        'H1 · ADRx < 3': lid & (adrx < 3),
        'H2 · ADRx 3-5': lid & (adrx >= 3) & (adrx < 5),
        'H3 · ADRx 5-8': lid & (adrx >= 5) & (adrx < 8),
        'H4 · ADRx 8-12': lid & (adrx >= 8) & (adrx < 12),
        'H5 · ADRx 12+': lid & (adrx >= 12),
        'I1 · Precio a ±0.5 ADR de EMA 21': lid & (dadr21.abs() <= 0.5),
        'I2 · Precio a ±1 ADR de EMA 21': lid & (dadr21.abs() <= 1),
        'I3 · Precio 1-3 ADR sobre EMA 21': lid & (dadr21 > 1) & (dadr21 <= 3),
        'I4 · Precio 3+ ADR sobre EMA 21': lid & (dadr21 > 3),
        'J1 · 1 señal (de los 4 modos)': base & (nsen == 1),
        'J2 · 2 señales': base & (nsen == 2),
        'J3 · 3+ señales': base & (nsen >= 3),
        'A0 · Líderes (base + RS 80+)': lid,
        'A1 · Estirada ATRx < 2': lid & (atrx < 2),
        'A2 · Estirada ATRx 2-4': lid & (atrx >= 2) & (atrx < 4),
        'A3 · Estirada ATRx 4-7': lid & (atrx >= 4) & (atrx < 7),
        'A4 · Estirada ATRx 7-10': lid & (atrx >= 7) & (atrx < 10),
        'A5 · Estirada ATRx 10+': lid & (atrx >= 10),
        'B1 · Rango 5d/20d < 0.7 (muy apretada)': lid & (contr < 0.7),
        'B2 · Rango 5d/20d 0.7-1': lid & (contr >= 0.7) & (contr < 1),
        'B3 · Rango 5d/20d 1+ (se expande)': lid & (contr >= 1),
        'C1 · Volumen 5d/50d < 0.7 (seco)': lid & (vseco < 0.7),
        'C2 · Volumen 5d/50d 0.7-1': lid & (vseco >= 0.7) & (vseco < 1),
        'C3 · Volumen 5d/50d 1+': lid & (vseco >= 1),
        'D1 · Precio a ±0.5 ATR de EMA 8': lid & (d8.abs() <= 0.5),
        'D2 · Precio a ±1 ATR de EMA 21': lid & (d21.abs() <= 1),
        'D3 · Precio 2+ ATR sobre EMA 21': lid & (d21 >= 2),
        'E1 · Estuvo estirada (ATRx 4+ en 20d) y volvió a EMA 21': lid & estirada_reciente & (d21.abs() <= 1),
        'E2 · Estuvo estirada y volvió a EMA 8': lid & estirada_reciente & (d8.abs() <= 0.5),
        'F1 · A menos de 5% del máximo 52s': lid & (bajo < 5),
        'F2 · 5-15% bajo el máximo': lid & (bajo >= 5) & (bajo < 15),
        'F3 · 15-25% bajo el máximo': lid & (bajo >= 15) & (bajo <= 25),
        'G1 · QUIETA: rango<1 + vol<1 + ATRx<4 + a <15% del máx.': lid & (contr < 1) & (vseco < 1) & (atrx < 4) & (bajo < 15),
        'G2 · QUIETA y apretada: rango<0.7 + vol<0.7 + ATRx<4 + a <15% del máx.': lid & (contr < 0.7) & (vseco < 0.7) & (atrx < 4) & (bajo < 15),
    }
    return G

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
    modos, alineada, solo_lider, est, gr, base, rating = calcular(C, H, L, V, b, clas)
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
    # v3: anticipación (¿estiradas o quietas?)
    afil = []
    for nombre, mask in anticipacion(C, H, L, V, base, rating, solo_lider, modos, b).items():
        for sub, extra in (('Todas', None), ('Industria solo Líder', solo_lider)):
            mk = mask.loc[fechas] if extra is None else (mask & extra).loc[fechas]
            ser = {h: fwd[h].loc[fechas].where(mk).stack().dropna() for h in H_FWD}
            resumir(ser, {'Grupo': nombre, 'Industria': sub}, regimen, afil)
        print(nombre, 'ok', flush=True)
    aout = pd.DataFrame(afil)
    aout.to_csv(m.OUT + 'backtest_anticipacion.csv', index=False)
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
        fh.write('\n\nANTICIPACIÓN (líderes estiradas vs quietas)\n')
        fh.write(aout.to_string(index=False))
    print(gout.to_string(index=False))

if __name__ == '__main__':
    main()
