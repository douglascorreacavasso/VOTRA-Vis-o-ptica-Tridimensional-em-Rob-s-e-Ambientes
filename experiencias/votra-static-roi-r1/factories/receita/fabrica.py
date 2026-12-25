"""Fábrica de receitas local: contratos explícitos, catálogo e simulação sem executar código externo."""
from dataclasses import asdict
from pathlib import Path
import hashlib,json,sqlite3,time
from contextlib import closing
from mrc import MotorReceitas, Acao, aplicar

def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()

def sintetizar(dados):
    if not isinstance(dados,list) or not 3<=len(dados)<=10000: raise ValueError('Forneça de 3 a 10.000 pares')
    if any(not isinstance(p,list) or len(p)!=2 or not all(isinstance(v,str) for v in p) for p in dados): raise ValueError('Cada par deve conter entrada e saída textuais')
    h=MotorReceitas().sintetizar(dados)
    if h is None: return {'estado':'dados_insuficientes','motivo':'Ao menos três entradas distintas são necessárias.'}
    r=asdict(h); r.update(estados_explorados=h.estados_explorados,limite_atingido=h.limite_atingido,entradas_treino=h.entradas_treino,entradas_holdout=h.entradas_holdout)
    return {'tipo':'receita_textual','versao':'29.0','evidencia_sha256':digest(dados),'resultado':r,'politica':'somente_simulacao','estado_publicacao':'candidato'}

def planejar(d):
    if not isinstance(d,dict): raise ValueError('Objeto esperado')
    def fatos(v):
        if not isinstance(v,list) or len(v)>500 or any(not isinstance(i,str) or not 0<len(i)<=256 for i in v): raise ValueError('Lista de fatos inválida')
        return frozenset(v)
    rows=d.get('acoes');
    if not isinstance(rows,list) or len(rows)>500: raise ValueError('Máximo 500 ações')
    a=[]
    for x in rows:
        if not isinstance(x,dict) or not isinstance(x.get('nome'),str) or not 0<len(x['nome'])<=256: raise ValueError('Ação inválida')
        a.append(Acao(x['nome'],fatos(x.get('requer',[])),fatos(x.get('acrescenta',[])),fatos(x.get('remove',[])),x.get('custo',1),fatos(x.get('impede',[]))))
    r=MotorReceitas().planejar(fatos(d.get('inicio')),fatos(d.get('objetivo')),a,max_expansoes=10000)
    if r is None: return {'estado':'sem_plano_no_orcamento','politica':'somente_simulacao'}
    return {'tipo':'receita_simbolica','versao':'29.0','estado':r.estado,'passos':list(r.passos),'custo_total':r.custo_total,'estado_final':sorted(r.estado_final_previsto),'evidencia_sha256':digest(d),'estado_publicacao':'candidato','politica':'somente_simulacao'}

class Catalogo:
    def __init__(self,path): self.path=str(path)
    def conectar(self):
        db=sqlite3.connect(self.path,timeout=5); db.execute('CREATE TABLE IF NOT EXISTS receitas (id TEXT PRIMARY KEY, corpo TEXT NOT NULL, criado REAL NOT NULL)'); return db
    def salvar(self,r):
        if not isinstance(r,dict) or r.get('estado_publicacao')!='candidato' or r.get('politica')!='somente_simulacao': raise ValueError('Apenas candidatos de simulação podem ser catalogados')
        corpo=canonical(r); ident=digest(r)
        with closing(self.conectar()) as db, db: db.execute('INSERT OR IGNORE INTO receitas VALUES (?,?,?)',(ident,corpo,time.time()))
        return ident
    def listar(self):
        with closing(self.conectar()) as db: return [{'id':i,'receita':json.loads(c)} for i,c in db.execute('SELECT id,corpo FROM receitas ORDER BY criado DESC LIMIT 200')]
