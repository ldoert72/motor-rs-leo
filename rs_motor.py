"""Motor RS Leo v2 — calcula cada noche la fuerza relativa de todas las acciones de EE.UU., sus industrias y sectores.
Salida (carpeta output/):
  acciones.csv     una fila por acción: RS Rating, línea RS (máximos, distancias, 5/20 sesiones), ADR, EMAs, banderas de modo
  industrias.csv   una fila por industria (índice equiponderado de sus acciones líquidas)
  sectores.csv     igual, por sector
  amplitud.csv     amplitud del mercado (Stockbee, Minervini)
  v2: Etapa2 (Minervini), VolProm_M (Jeff Sun), Ret_1M y Pct_Ret_1M (Qullamaggie), PA_Dias (Punto Azul v3),
      grupos con Puesto de 6 meses hoy / hace 3 y 6 semanas (IBD) y RS_NH_1M (Jeff Sun)
  meta.json        fecha de los datos, cuántas acciones se descargaron y cuántas faltaron
No inventa datos: si una acción no tiene historia suficiente, sus columnas quedan vacías.
"""
import io, json, sys, time, datetime as dt
import numpy as np, pandas as pd, requests

BENCH = '^GSPC'                       # S&P 500 (SPX). Si falla, se usa SPY.
HIST = '2y'                           # historia descargada
LOOK = 250                            # ventana de máximos de la línea RS y del precio
OUT = 'output/'
STUDY_PRICE, STUDY_DV = 1.0, 1.5      # universo de estudio = scan base de Qullamaggie: precio $1+ y $1.5M+/día
MIN_MEMBERS = 5
UA = {'User-Agent': 'Mozilla/5.0'}

# ---------------------------------------------------------------- universo
def universo():
    url = 'https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt'
    t = pd.read_csv(io.StringIO(requests.get(url, headers=UA, timeout=60).text), sep='|')
    t = t[(t['Test Issue'] == 'N') & (t['ETF'] == 'N') & (t['Nasdaq Traded'] == 'Y')]
    t = t[t['Symbol'].astype(str).str.fullmatch(r'[A-Z]{1,5}(\.[A-Z])?')]
    name = t['Security Name'].astype(str).str.lower()
    bad = name.str.contains('warrant|right|unit|preferred|depositary share|notes due|% notes|debenture', regex=True)
    t = t[~bad]
    return sorted(t['Symbol'].str.replace('.', '-', regex=False).unique())

# ---------------------------------------------------------------- precios
def descargar(tickers):
    import yfinance as yf
    frames, faltan = [], []
    for i in range(0, len(tickers), 200):
        lote = tickers[i:i + 200]
        for intento in range(3):
            try:
                d = yf.download(lote, period=HIST, interval='1d', auto_adjust=True, group_by='ticker',
                                threads=True, progress=False)
                break
            except Exception as e:
                print('reintento', i, e); time.sleep(20 * (intento + 1)); d = None
        if d is None or d.empty:
            faltan += lote; continue
        for t in lote:
            try:
                x = d[t][['Open', 'High', 'Low', 'Close', 'Volume']].dropna(subset=['Close'])
            except KeyError:
                x = pd.DataFrame()
            if len(x) == 0: faltan.append(t); continue
            x = x.assign(Ticker=t); frames.append(x)
        print(f'{min(i + 200, len(tickers))}/{len(tickers)}', flush=True)
    px = pd.concat(frames).reset_index().rename(columns={'index': 'Date'})
    return px, faltan

def benchmark():
    import yfinance as yf
    for b in (BENCH, 'SPY'):
        try:
            s = yf.download(b, period=HIST, auto_adjust=True, progress=False)['Close'].squeeze().dropna()
            if len(s) > LOOK: return b, s
        except Exception as e: print('bench', b, e)
    raise SystemExit('Sin benchmark: no se generan resultados (no se inventan datos).')

def industrias_map(tickers):
    """Industria y sector. Se guarda en output/clasificacion.csv y solo se pide a Yahoo lo que falta (máx. 400 por noche)."""
    import yfinance as yf
    path = OUT + 'clasificacion.csv'
    try: cl = pd.read_csv(path)
    except FileNotFoundError: cl = pd.DataFrame(columns=['Ticker', 'Sector', 'Industry'])
    falta = [t for t in tickers if t not in set(cl.Ticker)][:400]
    nuevos = []
    for t in falta:
        try:
            inf = yf.Ticker(t).info
            nuevos.append({'Ticker': t, 'Sector': inf.get('sector'), 'Industry': inf.get('industry')})
        except Exception: nuevos.append({'Ticker': t, 'Sector': None, 'Industry': None})
    if nuevos: cl = pd.concat([cl, pd.DataFrame(nuevos)]).drop_duplicates('Ticker', keep='last')
    cl.to_csv(path, index=False)
    return cl

# ---------------------------------------------------------------- cálculo (puro, sin red: se puede probar)
def rs_score(c, at):
    """Fórmula IBD/Fred6724: 40% últimos 3 meses + 20% cada uno de los 3 trimestres anteriores. at = fila (negativa)."""
    n = len(c)
    out = {}
    for k, w in ((63, .4), (126, .2), (189, .2), (252, .2)):
        a, b = n + at, n + at - k
        out[k] = (c.iloc[a] / c.iloc[b] - 1) if b >= 0 else pd.Series(np.nan, index=c.columns)
    s = sum(w * out[k] for k, w in ((63, .4), (126, .2), (189, .2), (252, .2)))
    # historia corta (IPO): usar los periodos disponibles, reponderados
    wsum = sum(w * out[k].notna() for k, w in ((63, .4), (126, .2), (189, .2), (252, .2)))
    s2 = sum(w * out[k].fillna(0) for k, w in ((63, .4), (126, .2), (189, .2), (252, .2))) / wsum.replace(0, np.nan)
    return s.fillna(s2)

def percentil(score):
    r = score.rank(pct=True)
    return np.floor(r * 99.999).clip(1, 99)

QC_EXCLUIDAS = []
DIAG = {}

def calcular(px, bench, clas, bench_name):
    C = px.pivot(index='Date', columns='Ticker', values='Close').sort_index()
    H = px.pivot(index='Date', columns='Ticker', values='High').reindex(C.index)
    L = px.pivot(index='Date', columns='Ticker', values='Low').reindex(C.index)
    V = px.pivot(index='Date', columns='Ticker', values='Volume').reindex(C.index)
    # si el último día lo tienen pocas acciones (corrida antes de la apertura o datos a medias), se descarta ese día
    cob = C.notna().sum(axis=1); ref = cob.iloc[-20:].median()
    DIAG['cobertura_ultimos'] = {str(pd.Timestamp(k).date()): int(v) for k, v in cob.iloc[-4:].items()}
    while C.notna().sum(axis=1).iloc[-1] < 0.5 * ref: C, H, L, V = C.iloc[:-1], H.iloc[:-1], L.iloc[:-1], V.iloc[:-1]
    # pico de un solo día que se revierte al día siguiente = dato malo del proveedor → se borra ese día
    r = C / C.ffill().shift(1); rn = C.shift(-1) / C
    malo = ((r > 3) & (rn < 1 / 3)) | ((r < 1 / 3) & (rn > 3))
    DIAG['picos_borrados'] = int(malo.values.sum())
    C, H, L = C.mask(malo), H.mask(malo), L.mask(malo)
    b = bench.reindex(C.index).ffill()
    last = C.index[-1]
    vivos = C.columns[C.iloc[-1].notna() & (C.notna().sum() >= 60)]          # cotiza hoy y tiene 60+ sesiones
    # Control de calidad: un salto de un día de x4 o más (o caída a menos de 1/5) en el último año casi siempre es un
    # split o reverse split mal ajustado por el proveedor (ej. AATD +3,164% en 5 días). Esas acciones se excluyen.
    Cv = C[vivos].ffill().iloc[-64:]; r1 = Cv / Cv.shift(1)           # solo saltos de los últimos 3 meses
    sosp = r1.columns[((r1 > 4) | (r1 < 0.2)).any()]
    vivos = vivos.difference(sosp)
    QC_EXCLUIDAS[:] = sorted(sosp)
    C, H, L, V = C[vivos], H[vivos], L[vivos], V[vivos]
    nbar = C.notna().sum()
    Cf = C.ffill()

    res = pd.DataFrame(index=vivos)
    res['Barras'] = nbar
    res['Precio'] = Cf.iloc[-1]
    # RS Rating hoy y hace 20/60/120 sesiones (mismo método)
    for lag, col in ((0, 'RS_Rating'), (20, 'RS_Rating_20'), (60, 'RS_Rating_60'), (120, 'RS_Rating_120')):
        sc = rs_score(Cf, -1 - lag)
        ok = nbar > lag + 63
        res[col] = percentil(sc[ok]).reindex(vivos)
    # línea RS = precio / SPX
    R = Cf.div(b, axis=0)
    W = R.iloc[-(LOOK + 1):]                  # 251 filas: hoy + 250 previas
    prev_max = W.iloc[:-1].max()
    hoy = R.iloc[-1]
    enough = nbar >= 120
    res['RS_NH250'] = ((hoy >= prev_max) & enough).astype(int)
    # sesiones desde el último máximo de 250 sesiones de la línea RS (0 = hoy)
    ds = []
    arr = R.values
    for j in range(arr.shape[1]):
        col = arr[:, j]; v = ~np.isnan(col)
        if v.sum() < 120: ds.append(np.nan); continue
        best = np.nan
        for back in range(0, 61):           # se revisan los últimos 60 días
            i = len(col) - 1 - back
            win = col[max(0, i - LOOK):i]
            if np.isnan(col[i]) or np.all(np.isnan(win)): continue
            if col[i] >= np.nanmax(win): best = back; break
        ds.append(best)
    res['RS_Dias_desde_NH'] = ds
    res['RS_Dist_Max'] = (hoy / W.max() - 1) * 100                  # % bajo el máximo de 250 (incluye hoy) → ≤ 0
    res['RS_5d'] = (hoy / R.iloc[-6] - 1) * 100
    res['RS_20d'] = (hoy / R.iloc[-21] - 1) * 100
    res['Supera_SPX_5d'] = (Cf.iloc[-1] / Cf.iloc[-6] - 1 > b.iloc[-1] / b.iloc[-6] - 1).astype(int)
    res['Supera_SPX_20d'] = (Cf.iloc[-1] / Cf.iloc[-21] - 1 > b.iloc[-1] / b.iloc[-21] - 1).astype(int)
    # precio
    Hw = H.iloc[-(LOOK + 1):-1].max()
    res['Precio_NH250'] = ((Cf.iloc[-1] >= C.iloc[-(LOOK + 1):-1].max()) & enough).astype(int)
    res['Pct_Max52s'] = (Cf.iloc[-1] / H.iloc[-252:].max() - 1) * 100
    res['RS_NH_antes_precio'] = ((res.RS_NH250 == 1) & (res.Precio_NH250 == 0)).astype(int)
    # técnicos (solo filtros opcionales: no entran en el RS)
    res['ADR'] = ((H / L).iloc[-20:].mean() - 1) * 100
    res['DolarVol_M'] = (C * V).iloc[-50:].mean() / 1e6
    for n in (21, 50): res[f'EMA{n}'] = Cf.ewm(span=n, adjust=False).mean().iloc[-1]
    for n in (50, 200): res[f'SMA{n}'] = Cf.rolling(n).mean().iloc[-1]
    res['Sobre_EMA21'] = (res.Precio > res.EMA21).astype(int)
    res['Sobre_EMA50'] = (res.Precio > res.EMA50).astype(int)
    # caída del SPX: desde su máximo de 52 semanas (252 sesiones) hasta su cierre más bajo posterior
    # (definición estándar: la corrección se mide de un cierre alto a un cierre bajo posterior y termina con un nuevo máximo)
    b252 = b.iloc[-252:]; pk = b252.idxmax(); tr = b.loc[pk:].idxmin()
    dd = b.loc[tr] / b.loc[pk] - 1                     # peor caída (≤ 0)
    dd_hoy = b.iloc[-1] / b.loc[pk] - 1
    # cuánto subió/bajó cada acción del pico al mínimo del SPX, y cuánto le ganó al SPX en ese tramo
    res['Ret_desde_pico_SPX'] = (Cf.loc[tr] / Cf.loc[pk] - 1) * 100
    res['Rel_desde_pico_SPX'] = res.Ret_desde_pico_SPX - dd * 100
    # ---- v2: filtro base y modos con fuente
    # Etapa 2 = Trend Template completo de Minervini
    s50, s150, s200 = (Cf.rolling(k).mean() for k in (50, 150, 200))
    lo52 = L.ffill().rolling(252, min_periods=200).min(); hi52 = H.ffill().rolling(252, min_periods=200).max()
    c, a50, a150, a200 = Cf.iloc[-1], s50.iloc[-1], s150.iloc[-1], s200.iloc[-1]
    tt = (c > a150) & (c > a200) & (a150 > a200) & (a200 > s200.iloc[-21]) & (a50 > a150) & (a50 > a200) & \
         (c > a50) & (c >= 1.3 * lo52.iloc[-1]) & (c >= 0.75 * hi52.iloc[-1])
    res['Etapa2'] = (tt & a200.notna()).astype(int)
    # volumen promedio en acciones (Jeff Sun: avg volume > 2M)
    res['VolProm_M'] = V.iloc[-50:].mean() / 1e6
    # subida de 1 mes y su percentil (Qullamaggie: top 1-3% de 1 mes) dentro de su universo base ($1+, $1.5M+/día)
    res['Ret_1M'] = (Cf.iloc[-1] / Cf.iloc[-21] - 1) * 100
    base_q = (res.Precio >= 1) & (res.DolarVol_M >= 1.5) & res.Ret_1M.notna()
    res['Pct_Ret_1M'] = (res.Ret_1M[base_q].rank(pct=True) * 100).round(2).reindex(res.index)
    # Punto Azul v3 (indicador RS Punto Azul [Leo] v3.1): línea RS supera su máximo de 252 sesiones,
    # precio 3-15% bajo su máximo de 252 cierres, sobre su SMA 50 y la SMA 50 sube vs 5 sesiones atrás
    rs_prev = R.rolling(252, min_periods=252).max().shift(1)
    px_max = Cf.rolling(252, min_periods=252).max()
    below = (px_max - Cf) / px_max * 100
    pa = (R > rs_prev) & (below >= 3) & (below <= 15) & (Cf > s50) & (s50 > s50.shift(5))
    pa_last = pa.iloc[-61:].values[::-1]                    # fila 0 = hoy
    first = np.where(pa_last.any(axis=0), pa_last.argmax(axis=0), -1)
    res['PA_Dias'] = pd.Series(np.where(first >= 0, first, np.nan), index=pa.columns).reindex(res.index)
    # clasificación
    res = res.join(clas.set_index('Ticker')[['Sector', 'Industry']], how='left')
    res.index.name = 'Ticker'
    # v3 · Días que resistió (checklist Elite Swing Traders, validado en backtest v5): en los últimos 20 días,
    # días en que el SPX cayó 1%+ y la acción cerró plana o verde con volumen sobre su promedio de 50 días
    rdia = (b.pct_change() <= -0.01).values[:, None] & (C >= C.shift(1)) & (V > V.rolling(50).mean())
    res['Dias_resistio'] = rdia.iloc[-20:].sum().reindex(res.index).fillna(0).astype(int)
    meta = {'fecha_datos': str(pd.Timestamp(last).date()), 'benchmark': bench_name,
            'spx_pico': str(pd.Timestamp(pk).date()), 'spx_minimo': str(pd.Timestamp(tr).date()),
            'spx_peor_caida': round(float(dd) * 100, 2), 'spx_caida_hoy': round(float(dd_hoy) * 100, 2),
            'estado': ('Bajista' if dd <= -0.20 else 'Corrección' if dd <= -0.10 else 'Retroceso' if dd <= -0.05 else 'Sin caída'),
            'acciones': int(len(res))}
    # ---------------- industrias y sectores: índice equiponderado de acciones líquidas
    liq = res[(res.Precio >= STUDY_PRICE) & (res.DolarVol_M >= STUDY_DV)].index
    ret = Cf[liq].pct_change().clip(-0.5, 0.5)
    grupos = {}
    def rs6(gr, lag):
        i = len(gr) - 1 - lag
        return (gr.iloc[i] / gr.iloc[i - 126] - 1) * 100 if i - 126 >= 0 else np.nan
    for key in ('Industry', 'Sector'):
        filas = []
        for g, miembros in res.loc[liq].groupby(key).groups.items():
            m = list(miembros)
            if len(m) < MIN_MEMBERS: continue
            idx = (1 + ret[m].mean(axis=1, skipna=True).fillna(0)).cumprod()
            gr = idx / b
            gw = gr.iloc[-(LOOK + 1):]
            sub = res.loc[m]
            filas.append({key: g, 'Acciones': len(m),
                          'RS_Rating_med': sub.RS_Rating.median(), 'RS_Rating_med_20': sub.RS_Rating_20.median(),
                          'RS_5d': (gr.iloc[-1] / gr.iloc[-6] - 1) * 100, 'RS_20d': (gr.iloc[-1] / gr.iloc[-21] - 1) * 100,
                          'RS_NH250': int(gr.iloc[-1] >= gw.iloc[:-1].max()), 'RS_Dist_Max': (gr.iloc[-1] / gw.max() - 1) * 100,
                          'Pct_supera_SPX_5d': sub.Supera_SPX_5d.mean() * 100, 'Pct_supera_SPX_20d': sub.Supera_SPX_20d.mean() * 100,
                          'Pct_RS80': (sub.RS_Rating >= 80).mean() * 100, 'ADR_med': sub.ADR.median(),
                          'Rel_desde_pico_SPX': (idx.loc[tr] / idx.loc[pk] - 1 - dd) * 100,
                          'RS_6M': rs6(gr, 0), 'RS_6M_3sem': rs6(gr, 15), 'RS_6M_6sem': rs6(gr, 30),
                          'RS_NH_1M': int(gr.iloc[-1] >= gr.iloc[-21:-1].max())})
        df = pd.DataFrame(filas)
        # IBD: los grupos se ordenan por su desempeño de precio relativo de 6 meses (1 = el mejor)
        for c_, p_ in (('RS_6M', 'Puesto'), ('RS_6M_3sem', 'Puesto_3sem'), ('RS_6M_6sem', 'Puesto_6sem')):
            df[p_] = df[c_].rank(ascending=False, method='min')
        df['Grupos'] = len(df)
        grupos[key] = df.sort_values('Puesto')
    return res, grupos, meta


def amplitud(px, n=30):
    """Amplitud del mercado (acciones líquidas $5+ y $5M+/día), una fila por sesión, las últimas n.
    Stockbee (Pradeep Bonde): suben/caen 4%+ en el día CON volumen mayor que ayer (y 100k+), ratio de 10 días,
    suben/caen 25%+ en un mes (20 sesiones) y en un trimestre (65 sesiones).
    Minervini: % que cumple la plantilla de tendencia completa. Más % sobre SMA 50."""
    C = px.pivot(index='Date', columns='Ticker', values='Close').sort_index()
    H = px.pivot(index='Date', columns='Ticker', values='High').reindex(C.index)
    L = px.pivot(index='Date', columns='Ticker', values='Low').reindex(C.index)
    V = px.pivot(index='Date', columns='Ticker', values='Volume').reindex(C.index)
    liq = (C >= STUDY_PRICE) & ((C * V).rolling(50, min_periods=20).mean() / 1e6 >= STUDY_DV)
    ch1 = C / C.shift(1) - 1
    volok = (V > V.shift(1)) & (V >= 100000)
    up4 = liq & (ch1 >= 0.04) & volok
    dn4 = liq & (ch1 <= -0.04) & volok
    m20 = C / C.shift(20) - 1; m65 = C / C.shift(65) - 1
    s50, s150, s200 = (C.rolling(k, min_periods=k).mean() for k in (50, 150, 200))
    lo52 = L.rolling(252, min_periods=200).min(); hi52 = H.rolling(252, min_periods=200).max()
    tt = (C > s150) & (C > s200) & (s150 > s200) & (s200 > s200.shift(20)) & (s50 > s150) & (s50 > s200) & \
         (C > s50) & (C >= 1.3 * lo52) & (C >= 0.75 * hi52)
    hasma = s200.notna()
    nliq = liq.sum(axis=1)
    u4, d4 = up4.sum(axis=1), dn4.sum(axis=1)
    out = pd.DataFrame({
        'Universo': nliq,
        'Sube4': u4, 'Baja4': d4,
        'Ratio_4_10d': (u4.rolling(10).sum() / d4.rolling(10).sum().replace(0, np.nan)).round(2),
        'Sube25_mes': (liq & (m20 >= .25)).sum(axis=1), 'Baja25_mes': (liq & (m20 <= -.25)).sum(axis=1),
        'Sube25_trim': (liq & (m65 >= .25)).sum(axis=1), 'Baja25_trim': (liq & (m65 <= -.25)).sum(axis=1),
        'Pct_Tendencia': ((liq & tt).sum(axis=1) / (liq & hasma).sum(axis=1).replace(0, np.nan) * 100).round(1),
        'Pct_SMA50': ((liq & (C > s50)).sum(axis=1) / (liq & s50.notna()).sum(axis=1).replace(0, np.nan) * 100).round(1),
    })
    out['Ratio_trim'] = (out.Sube25_trim / out.Baja25_trim.replace(0, np.nan)).round(2)
    out = out.iloc[-n:][::-1]
    out.index = [str(pd.Timestamp(d).date()) for d in out.index]; out.index.name = 'Fecha'
    return out

def main():
    t0 = time.time()
    tick = universo(); print('universo', len(tick))
    bname, bench = benchmark()
    px, faltan = descargar(tick)
    clas = industrias_map(sorted(px.Ticker.unique()))
    res, grupos, meta = calcular(px, bench, clas, bname)
    meta.update({'universo': len(tick), 'sin_datos': len(faltan), 'minutos': round((time.time() - t0) / 60, 1),
                 'generado_utc': dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M'),
                 'excluidas_por_datos': len(QC_EXCLUIDAS), 'excluidas_ejemplos': QC_EXCLUIDAS[:30], **DIAG})
    if meta['acciones'] < 3000:
        raise SystemExit(f"Solo {meta['acciones']} acciones con datos: no se publica (los archivos de ayer quedan).")
    res.round(4).to_csv(OUT + 'acciones.csv')
    grupos['Industry'].round(3).to_csv(OUT + 'industrias.csv', index=False)
    grupos['Sector'].round(3).to_csv(OUT + 'sectores.csv', index=False)
    amplitud(px).to_csv(OUT + 'amplitud.csv')
    json.dump(meta, open(OUT + 'meta.json', 'w'), indent=1, ensure_ascii=False)
    print(meta)

if __name__ == '__main__':
    main()
