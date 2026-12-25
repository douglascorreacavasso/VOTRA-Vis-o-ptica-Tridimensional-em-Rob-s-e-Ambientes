"""V31: conservative symbolic models, context guards, exact trace alignment.
No external actions, no inferred causality; explicit finite input contracts.
"""
from collections import defaultdict
from fabrica import digest


def obj(d):
    if not isinstance(d,dict): raise ValueError('Objeto esperado')

def nomes(x,lim=128,vazio=False):
    if not isinstance(x,list) or len(x)>lim or (not vazio and not x) or any(not isinstance(s,str) or not 1<=len(s)<=128 for s in x): raise ValueError('Lista de nomes inválida')
    return tuple(x)

def env(d,t):
    return {'tipo':t,'versao':'31.0','evidencia_sha256':digest(d),'estado_publicacao':'candidato','politica':'somente_simulacao'}

def universo(d):
    u=nomes(d.get('fatos'),64)
    if len(u)!=len(set(u)): raise ValueError('Fatos repetidos')
    return frozenset(u)

def estado(x,u):
    if not isinstance(x,dict) or set(x)!=u or any(type(v)!=bool for v in x.values()): raise ValueError('Estado deve especificar todos os fatos booleanos; desconhecido não é falso')
    return frozenset(k for k,v in x.items() if v)

def grupos(d,parse):
    seen=set(); out=[]
    for campo in ('treino','validacao'):
        rows=d.get(campo)
        if not isinstance(rows,list) or not 1<=len(rows)<=256: raise ValueError('Treino e validação obrigatórios: 1 a 256 registros')
        group=[]
        for r in rows:
            obj(r); ident=r.get('id')
            if not isinstance(ident,str) or not 1<=len(ident)<=128 or ident in seen: raise ValueError('ID ausente ou repetido entre conjuntos')
            seen.add(ident); group.append(parse(r))
        out.append(group)
    return out

def aprender_acoes(d):
    obj(d); u=universo(d)
    def parse(r):
        a=nomes([r.get('acao')],1)[0]; pre=estado(r.get('antes'),u); ok=r.get('sucesso')
        if type(ok)!=bool: raise ValueError('Sucesso booleano obrigatório')
        pos=estado(r.get('depois'),u) if ok else None
        return a,pre,ok,pos
    tr,ho=grupos(d,parse)
    if {(a,p) for a,p,_,_ in tr}&{(a,p) for a,p,_,_ in ho}: raise ValueError('Estados da mesma ação não podem cruzar treino e validação')
    by=defaultdict(list)
    for r in tr: by[r[0]].append(r)
    modelos={}
    for a,rows in sorted(by.items()):
        succ=[(p,q) for _,p,ok,q in rows if ok]; fail=[p for _,p,ok,_ in rows if not ok]
        if not succ: continue
        req=set.intersection(*(set(p) for p,q in succ)); forbid=set.intersection(*(set(u-p) for p,q in succ)); add=set.union(*(set(q-p) for p,q in succ)); rem=set.union(*(set(p-q) for p,q in succ))
        contrad=bool(add&rem) or any(req<=p and not forbid&p for p in fail) or any((p-rem)|add != q for p,q in succ)
        modelos[a]={'requer':sorted(req),'impede':sorted(forbid),'acrescenta':sorted(add),'remove':sorted(rem),'sucessos_treino':len(succ),'falhas_treino':len(fail),'consistente':not contrad}
    resultados=[]
    for a,p,ok,q in ho:
        m=modelos.get(a); previsto=None
        if m and m['consistente'] and set(m['requer'])<=p and not set(m['impede'])&p: previsto=(p-set(m['remove']))|set(m['acrescenta'])
        status='abstencao' if previsto is None else ('correto' if ok and previsto==q else 'contraexemplo')
        resultados.append({'acao':a,'estado':status,'previsto':sorted(previsto) if previsto is not None else None})
    return {**env(d,'modelo_acoes'),'modelos':modelos,'validacao':resultados,'cobertura':sum(r['estado']!='abstencao' for r in resultados)/len(ho),'contraexemplos':sum(r['estado']=='contraexemplo' for r in resultados),'aviso':'Modelo conjuntivo empírico; não prova causalidade nem segurança fora do universo observado. Falta de cobertura implica abstenção.'}

def condicionais(d):
    obj(d); u=universo(d)
    def parse(r): return estado(r.get('contexto'),u),nomes(r.get('passos'))
    tr,ho=grupos(d,parse)
    if {p for p,s in tr}&{p for p,s in ho}: raise ValueError('Contextos de treino e validação devem ser disjuntos')
    labels={s for p,s in tr}; regras=[]
    by_context=defaultdict(set)
    for p,s in tr: by_context[p].add(s)
    if any(len(v)>1 for v in by_context.values()): raise ValueError('Mesmo contexto com procedimentos contraditórios; acrescente fatos discriminantes')
    # Enumerate simple literal guards, only train selects; conflicting guards abstain.
    for f in sorted(u):
        for v in (False,True):
            yes=[s for p,s in tr if (f in p)==v]
            if yes and len(set(yes))==1 and len(yes)<len(tr): regras.append({'fato':f,'valor':v,'passos':list(yes[0]),'suporte':len(yes)})
    def pred(p):
        opts={tuple(r['passos']) for r in regras if (r['fato'] in p)==r['valor']}
        return next(iter(opts)) if len(opts)==1 else None
    # No fabricated default when all examples agree.
    res=[{'estado':'abstencao' if (s2:=pred(p)) is None else ('correto' if s2==s else 'contraexemplo'),'previsto':list(s2) if s2 is not None else None} for p,s in ho]
    return {**env(d,'receita_condicional'),'regras':regras,'variantes_treino':len(labels),'validacao':res,'cobertura':sum(r['estado']!='abstencao' for r in res)/len(ho),'contraexemplos':sum(r['estado']=='contraexemplo' for r in res),'aviso':'Guardas de um literal; conflitos ou ausência de evidência causam abstenção. Não prova causalidade.'}

def distancia(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def conformidade(d):
    obj(d); variants=d.get('variantes'); obs=nomes(d.get('observado'),128,True)
    if not isinstance(variants,list) or not 1<=len(variants)<=128: raise ValueError('1 a 128 variantes obrigatórias')
    vs=sorted(set(nomes(v) for v in variants)); ranked=sorted((distancia(obs,v),v) for v in vs); cost,v=ranked[0]
    # full DP for closest variant; reconstruct exact edit script, with deterministic tie breaking.
    a=obs;b=v; dp=[list(range(len(b)+1))]
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1): row.append(min(dp[-1][j]+1,row[-1]+1,dp[-1][j-1]+(x!=y)))
        dp.append(row)
    edits=[];i=len(a);j=len(b)
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(a[i-1]!=b[j-1]):
            edits.append({'op':'igual' if a[i-1]==b[j-1] else 'substituir','de':a[i-1],'para':b[j-1]}); i-=1;j-=1
        elif i and dp[i][j]==dp[i-1][j]+1: edits.append({'op':'remover','de':a[i-1]});i-=1
        else: edits.append({'op':'inserir','para':b[j-1]});j-=1
    return {**env(d,'conformidade'),'distancia':cost,'variante':list(v),'edicoes':edits[::-1],'empates':sum(c==cost for c,_ in ranked),'conforme':cost==0,'aviso':'Distância de edição de sequências finitas; não implica autorização de reparo, concorrência ou causalidade.'}

def decompor(d):
    obj(d); seq=nomes(d.get('passos'),128,True); macros=d.get('sub_receitas')
    if not isinstance(macros,dict) or len(macros)>64: raise ValueError('Biblioteca de até 64 sub-receitas')
    # Separate namespace via tagged tokens. Reject cycles/unknown references even unused.
    def tokens(x):
        if not isinstance(x,list) or not 1<=len(x)<=128: raise ValueError('Sequência inválida')
        for t in x:
            if not isinstance(t,dict) or len(t)!=1 or next(iter(t)) not in ('acao','macro'): raise ValueError('Token inválido')
            nomes([next(iter(t.values()))],1)
        return x
    for k,v in macros.items(): nomes([k],1);tokens(v)
    cache={}
    def expand(k,path):
        if k in path or k not in macros: raise ValueError('Ciclo ou referência ausente')
        if k in cache:return cache[k]
        result=[]
        for t in macros[k]:
            result.extend([t['acao']] if 'acao' in t else expand(t['macro'],path|{k}))
            if len(result)>128: raise ValueError('Expansão excede 128 passos')
        cache[k]=tuple(result);return cache[k]
    for k in macros: expand(k,set())
    # DP: minimize number of top-level tokens, without changing primitive sequence.
    best=[None]*(len(seq)+1);best[-1]=[]
    for i in range(len(seq)-1,-1,-1):
        opts=[[{'acao':seq[i]}]+best[i+1]]
        for k,v in sorted(cache.items()):
            if seq[i:i+len(v)]==v: opts.append([{'macro':k}]+best[i+len(v)])
        best[i]=min(opts,key=len)
    return {**env(d,'decomposicao'),'compactado':best[0],'passos_originais':list(seq),'tokens_originais':len(seq),'tokens_compactados':len(best[0]),'aviso':'Composição exata de macros fornecidas, não descoberta causal de hierarquias.'}
