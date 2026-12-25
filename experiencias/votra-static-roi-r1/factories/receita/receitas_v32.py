"""V32: deterministic, bounded procedural models; simulation only."""
from itertools import combinations
from heapq import heappush, heappop
from receitas_v31 import obj, nomes, grupos, universo, estado
from fabrica import digest

def envelope(d,t):
    return dict(tipo=t,versao='32.0',evidencia_sha256=digest(d),estado_publicacao='candidato',politica='somente_simulacao')

def unicos(x,lim=128,vazio=False):
    s=nomes(x,lim,vazio)
    if len(s)!=len(set(s)): raise ValueError('Nomes repetidos')
    return s

def parametricas(d):
    """Infer role references from explicitly annotated demonstrations, not raw media."""
    obj(d); roles=unicos(d.get('papeis'),16)
    def parse(r):
        p=r.get('vinculos'); seq=r.get('passos')
        if not isinstance(p,dict) or set(p)!=set(roles): raise ValueError('Vínculos incompletos')
        vals=unicos([p[k] for k in roles],16)
        if not isinstance(seq,list) or not 1<=len(seq)<=128: raise ValueError('Passos inválidos')
        out=[]
        for a in seq:
            obj(a); name=nomes([a.get('acao')],1)[0]; args=nomes(a.get('args'),16,True)
            out.append((name,args))
        return tuple(vals),tuple(out)
    tr,ho=grupos(d,parse)
    if {v for v,s in tr}&{v for v,s in ho}: raise ValueError('Vínculos repetidos entre treino e validação')
    first=tr[0][1]; template=[]; consistent=True
    if any(len(s)!=len(first) or any(a!=b or len(x)!=len(y) for (a,x),(b,y) in zip(first,s)) for v,s in tr): consistent=False
    if consistent:
        for j,(name,args) in enumerate(first):
            tokens=[]
            for k,_ in enumerate(args):
                col=tuple(s[j][1][k] for v,s in tr)
                candidates=[role for i,role in enumerate(roles) if all(x==v[i] for x,(v,s) in zip(col,tr))]
                # Constant versus role is ambiguous unless role values varied in training.
                if len(set(col))>1 and len(candidates)==1: tokens.append({'papel':candidates[0]})
                elif len(set(col))==1 and not candidates: tokens.append({'literal':col[0]})
                else: consistent=False;break
            if not consistent:break
            template.append({'acao':name,'args':tokens})
    results=[]
    for v,s in ho:
        pred=None
        if consistent:
            p=dict(zip(roles,v));pred=tuple((a['acao'],tuple(p[t['papel']] if 'papel' in t else t['literal'] for t in a['args'])) for a in template)
        results.append({'estado':'abstencao' if pred is None else ('correto' if pred==s else 'contraexemplo'),'previsto':None if pred is None else [{'acao':a,'args':list(x)} for a,x in pred]})
    return {**envelope(d,'receita_parametrica'),'modelo':template if consistent else None,'validacao':results,'cobertura':sum(r['estado']!='abstencao' for r in results)/len(ho),'contraexemplos':sum(r['estado']=='contraexemplo' for r in results),'aviso':'Papéis anotados; argumentos ambíguos ou não explicados causam abstenção. Não infere tipos ou causalidade.'}

def guardas_compostas(d):
    obj(d); u=universo(d)
    if len(u)>16: raise ValueError('Até 16 fatos')
    def parse(r):
        ctx=r.get('contexto'); obj(ctx)
        if not set(ctx)<=u or any(v is not None and type(v)!=bool for v in ctx.values()): raise ValueError('Contexto parcial inválido')
        return frozenset((k,v) for k,v in ctx.items() if v is not None),nomes(r.get('passos'))
    tr,ho=grupos(d,parse)
    if {p for p,s in tr}&{p for p,s in ho}: raise ValueError('Contextos repetidos entre treino e validação')
    if len({p for p,s in tr})!=len({(p,s) for p,s in tr}): raise ValueError('Evidência contraditória')
    rules=[]
    literals=[(k,v) for k in sorted(u) for v in (False,True)]
    for n in (1,2):
        for g in combinations(literals,n):
            if len({k for k,v in g})!=n:continue
            gs=frozenset(g); matched={s for p,s in tr if gs<=p}
            if len(matched)!=1:continue
            s=next(iter(matched))
            # Unknown is not negative evidence: any compatible opposing row blocks guard.
            if any(t!=s and not any((k,not v) in p for k,v in gs) for p,t in tr):continue
            if any(old<=gs and label==s for old,label in rules):continue
            rules.append((gs,s))
    res=[]
    for p,s in ho:
        options={t for g,t in rules if g<=p}
        possible={t for g,t in rules if not any((k,not v) in p for k,v in g)}
        pred=next(iter(options)) if len(options)==1 and possible==options else None
        res.append({'estado':'abstencao' if pred is None else ('correto' if pred==s else 'contraexemplo'),'previsto':list(pred) if pred is not None else None})
    return {**envelope(d,'guardas_compostas'),'regras':[{'condicoes':dict(sorted(g)),'passos':list(s)} for g,s in rules],'validacao':res,'cobertura':sum(r['estado']!='abstencao' for r in res)/len(ho),'contraexemplos':sum(r['estado']=='contraexemplo' for r in res),'aviso':'Conjunções de até dois literais; desconhecidos não satisfazem guardas. Contextos distintos podem ainda ser correlacionados.'}

def grafo_receita(d):
    obj(d); nodes=unicos(d.get('nos'),64); ns=set(nodes); edges=d.get('arestas',[])
    if not isinstance(edges,list) or len(edges)>4096:raise ValueError('Arestas inválidas')
    deps={n:set() for n in nodes}
    for edge in edges:
        a,b=nomes(edge,2)
        if a not in ns or b not in ns or a==b:raise ValueError('Aresta inválida')
        deps[b].add(a)
    layers=[];done=set()
    while done!=ns:
        layer=sorted(n for n in ns-done if deps[n]<=done)
        if not layer:raise ValueError('Ciclo no grafo')
        layers.append(layer);done.update(layer)
    ancestors={}
    for layer in layers:
        for n in layer: ancestors[n]=deps[n].union(*(ancestors[k] for k in deps[n]))
    reduced=[[a,b] for b in sorted(ns) for a in sorted(deps[b]) if not any(a in ancestors[k] for k in deps[b]-{a})]
    return {**envelope(d,'grafo_receita'),'ordem':[n for layer in layers for n in layer],'camadas':layers,'arestas_minimas':reduced,'aviso':'Ordem parcial declarada; camadas não autorizam paralelismo físico. Causalidade não inferida.'}

def replanejar(d):
    obj(d); u=universo(d); initial=estado(d.get('atual'),u); goal=d.get('objetivo'); obj(goal)
    if not set(goal)<=u or any(type(v)!=bool for v in goal.values()):raise ValueError('Objetivo inválido')
    rows=d.get('acoes'); blocked=set(unicos(d.get('bloqueadas',[]),128,True)); cap=d.get('max_expansoes',1000)
    if type(cap)!=int or not 0<=cap<=10000 or not isinstance(rows,list) or len(rows)>128:raise ValueError('Limites inválidos')
    actions=[]; used=set()
    for a in rows:
        obj(a); name=nomes([a.get('nome')],1)[0]; cost=a.get('custo',1)
        if name in used or type(cost)!=int or not 1<=cost<=1000000:raise ValueError('Nome duplicado ou custo inválido')
        used.add(name); parts=[frozenset(unicos(a.get(k,[]),64,True)) for k in ('requer','impede','acrescenta','remove')]; p,n,add,rem=parts
        if not (p|n|add|rem)<=u or p&n or add&rem:raise ValueError('Fatos desconhecidos ou efeitos conflitantes')
        if name not in blocked:actions.append((name,cost,p,n,add,rem))
    if not blocked<=used:raise ValueError('Ação bloqueada desconhecida')
    q=[(0,(),initial)]; best={initial:0}; expanded=0
    while q:
        cost,path,s=heappop(q)
        if best[s]!=cost:continue
        if all((k in s)==v for k,v in goal.items()):
            return {**envelope(d,'replanejamento'),'estado':'plano_encontrado','passos':list(path),'custo':cost,'estado_final':{k:k in s for k in sorted(u)},'expansoes':expanded}
        if expanded>=cap:return {**envelope(d,'replanejamento'),'estado':'busca_incompleta','expansoes':expanded}
        expanded+=1
        for name,c,p,n,add,rem in actions:
            if p<=s and not n&s:
                nxt=(s-rem)|add; nc=cost+c
                if nc<best.get(nxt,float('inf')):
                    if len(best)>=50000 and nxt not in best:return {**envelope(d,'replanejamento'),'estado':'busca_incompleta','expansoes':expanded,'motivo':'limite de estados'}
                    best[nxt]=nc;heappush(q,(nc,path+(name,),nxt))
    return {**envelope(d,'replanejamento'),'estado':'sem_plano_no_modelo','expansoes':expanded}
