"""MMC30: receitas declarativas, revisão por evidência e memória de episódios.
Nenhum código vindo das fontes é executado. Validação estrutural não é validação semântica.
"""
import hashlib,json,math,sqlite3,time,heapq
from collections import Counter

def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def fingerprint(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
# catálogo fechado: operações são descrições de análise, não comandos externos.
CATALOG={
'identificar':((),('identidade',)), 'extrair':(('identidade',),('perfil',)),
'qualificar':(('perfil',),('qualidade',)), 'cruzar':(('qualidade',),('comparacao',)),
'revisar':(('qualidade','comparacao'),('revisao',)), 'exportar':(('revisao',),('candidato',)),
'isolamento':(('identidade',),('limite',)), 'extrair_limitado':(('identidade','limite'),('perfil',))}

def validate(steps,goal='candidato'):
    if not isinstance(steps,(list,tuple)) or len(steps)>32: return False,'formato_ou_limite'
    state=set(); seen=set()
    for s in steps:
        if not isinstance(s,str) or s not in CATALOG: return False,'operacao_desconhecida'
        if s in seen: return False,'repeticao'
        req,eff=CATALOG[s]
        if not set(req)<=state: return False,'precondicao:'+s
        seen.add(s);state.update(eff)
    return (True,'validado_estrutural') if goal in state else (False,'objetivo_ausente')

def variants(limited=False):
    """Seis variações, incluindo contraexemplos deliberados; seleção independente."""
    base=['identificar','extrair','qualificar','cruzar','revisar','exportar']
    safe=['identificar','isolamento','extrair_limitado','qualificar','cruzar','revisar','exportar']
    return [base,safe,base[::-1],base[:-1],base[:2]+base[1:],['identificar','qualificar','extrair','cruzar','revisar','exportar']]

def choose_recipe(limited=False, penalties=None):
    penalties=penalties or {}; candidates=[]
    for steps in variants(limited):
        ok,reason=validate(steps)
        if ok and limited and 'extrair_limitado' not in steps:ok,reason=False,'limite_obrigatorio'
        cost=len(steps)+sum(penalties.get(s,0) for s in steps)
        candidates.append({'passos':steps,'valido':ok,'motivo':reason,'custo':cost})
    good=[x for x in candidates if x['valido']]
    chosen=min(good,key=lambda x:(x['custo'],x['passos'])) if good else None
    return {'escolhida':chosen,'variacoes':candidates,'escopo':'planejamento declarativo; execução e semântica não comprovadas'}

def setup(db):
    db.executescript('''CREATE TABLE IF NOT EXISTS mmc30_episodios(id TEXT PRIMARY KEY, instante REAL NOT NULL, conteudo TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS mmc30_receitas(id TEXT PRIMARY KEY, conteudo TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS mmc30_falhas(id TEXT PRIMARY KEY, codigo TEXT NOT NULL, contexto TEXT NOT NULL, conteudo TEXT NOT NULL, contagem INTEGER NOT NULL);
    CREATE INDEX IF NOT EXISTS mmc30_falhas_contexto ON mmc30_falhas(contexto,codigo);
    CREATE TABLE IF NOT EXISTS mmc30_afirmacoes(id TEXT PRIMARY KEY, sujeito TEXT NOT NULL, predicado TEXT NOT NULL, valor TEXT NOT NULL, inicio REAL NOT NULL, fim REAL, fonte TEXT NOT NULL, registrado REAL NOT NULL);
    CREATE INDEX IF NOT EXISTS mmc30_afirmacoes_busca ON mmc30_afirmacoes(sujeito,predicado,inicio,fim);''')

def reflect(db,code,context,evidence):
    payload={'codigo':code,'contexto':context,'evidencia':evidence,'acao':{'duplicacao':'deduplicar fontes','extracao':'revisar adaptador e limites','grafo':'revisar identificadores e relações','receita':'revalidar pré-condições'}.get(code,'investigar contraexemplo')}
    key=fingerprint(payload)
    db.execute('INSERT INTO mmc30_falhas VALUES (?,?,?,?,1) ON CONFLICT(id) DO UPDATE SET contagem=contagem+1',(key,code,context,canonical(payload)))
    return payload

def assertion(db,subject,predicate,value,start,end,source):
    if not all(isinstance(x,str) and x.strip() for x in (subject,predicate,source)):raise ValueError('Identidade ausente')
    if type(start) not in (float,int) or not math.isfinite(start) or (end is not None and (type(end) not in (float,int) or not math.isfinite(end) or end<=start)):raise ValueError('Intervalo inválido')
    content=[subject,predicate,value,start,end,source];key=fingerprint(content)
    db.execute('INSERT OR IGNORE INTO mmc30_afirmacoes VALUES (?,?,?,?,?,?,?,?)',(key,subject,predicate,canonical(value),start,end,source,time.time()))
    return key

def at(db,subject,predicate,t):
    rows=db.execute('SELECT valor,fonte FROM mmc30_afirmacoes WHERE sujeito=? AND predicado=? AND inicio<=? AND (fim IS NULL OR fim>?) ORDER BY id',(subject,predicate,t,t)).fetchall()
    values={v for v,s in rows};return {'estado':'conflito' if len(values)>1 else 'candidato' if values else 'desconhecido','valores':[json.loads(v) for v in sorted(values)],'fontes':sorted({s for v,s in rows})}

def process(db,rows):
    counts=Counter(r['sha256'] for r in rows);recipes={};notes=[]
    limited_kinds={r['modalidade'] for r in rows if r['modalidade'] in ('imagem','audio','video','grafo','sqlite') or r['estado']!='observado'}
    with db:
        for r in rows:
            k=r['modalidade']; limited=k in limited_kinds
            if k not in recipes: recipes[k]=choose_recipe(limited)
            if r['estado']!='observado':notes.append(reflect(db,'extracao',k,{'estado':r['estado'],'fonte':r['sha256']}))
            if counts[r['sha256']]>1:notes.append(reflect(db,'duplicacao',k,{'fonte':r['sha256']}))
            if k=='grafo' and any(r['observacoes'].get(x,0)>0 for x in ('ids_duplicados','arestas_orfas','arestas_invalidas')):notes.append(reflect(db,'grafo',k,{'fonte':r['sha256']}))
            payload={'fonte':r['sha256'],'modalidade':k,'estado':r['estado'],'versao':r.get('versao'),'perfil':r['observacoes']}
            db.execute('INSERT OR IGNORE INTO mmc30_episodios VALUES (?,?,?)',(fingerprint(payload),time.time(),canonical(payload)))
        for recipe in recipes.values():
            selected=recipe['escolhida']
            if selected:db.execute('INSERT OR IGNORE INTO mmc30_receitas VALUES (?,?)',(fingerprint(selected),canonical(selected)))
    return {'receitas':recipes,'reflexoes':notes,'conhecimentos_promovidos':[]}

def export(db):
    return {'episodios':[json.loads(r[0]) for r in db.execute('SELECT conteudo FROM mmc30_episodios ORDER BY instante,id')], 'receitas':[json.loads(r[0]) for r in db.execute('SELECT conteudo FROM mmc30_receitas ORDER BY id')], 'falhas':[dict(json.loads(r[0]),ocorrencias=r[1]) for r in db.execute('SELECT conteudo,contagem FROM mmc30_falhas ORDER BY id')], 'afirmacoes':[dict(zip(('id','sujeito','predicado','valor','inicio','fim','fonte','registrado'),(*r[:3],json.loads(r[3]),*r[4:]))) for r in db.execute('SELECT * FROM mmc30_afirmacoes ORDER BY registrado,id')]}
