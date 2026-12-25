# -*- coding: utf-8 -*-
"""MRE-28.1 — Motor de Regras (Claude, 11/11/2026; parte do protótipo V28 de outra IA, ampliado).

Mantido da V28: verdade em 4 valores (verdadeiro, falso, desconhecido, conflitante), precedência por camada (1 manda mais),
candidato não decide nada.
Novo:
1. indução de regra com E/OU/NÃO e EXCEÇÕES (forma SE (a E NÃO b) OU c ENTÃO sim), por busca exaustiva de termos curtos com
   conjuntos de bits (rápido) e escolha pela menor regra que explica o treino (navalha de Occam com custo por literal);
2. aguenta rótulo com erro (o modelo de IA às vezes erra): tolera uma fração de erro e devolve os casos que contrariam a regra;
3. treino e holdout separados; 'validado_holdout' só se acertar os casos inéditos;
4. autorização presa ao CONTEÚDO da regra (hash), não só ao id: regra adulterada perde a autorização (achado da auditoria V28.1)."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence


class Verdade(str, Enum):
    VERDADEIRO = 'verdadeiro'
    FALSO = 'falso'
    DESCONHECIDO = 'desconhecido'
    CONFLITANTE = 'conflitante'


@dataclass(frozen=True)
class Observacao:
    chave: str
    valor: bool | None
    fonte: str


@dataclass(frozen=True)
class Regra:
    id: str
    termos: tuple            # OU de termos; cada termo = E de literais (chave, valor_esperado)
    conclusao: str
    camada: int = 8
    estado: str = 'candidato'

    def assinatura(self):
        return hashlib.sha256(json.dumps([self.id, self.termos, self.conclusao, self.camada, self.estado], sort_keys=True).encode()).hexdigest()

    def texto(self):
        def lit(k, v):
            return k if v else f'NÃO {k}'
        partes = ['(' + ' E '.join(lit(k, v) for k, v in t) + ')' if len(t) > 1 else (lit(*t[0]) if t else 'sempre') for t in self.termos]
        return 'SE ' + (' OU '.join(partes) if partes else 'nunca') + f' ENTÃO {self.conclusao}'


def valor_fato(observacoes: Sequence[Observacao], chave: str) -> Verdade:
    valores = set()
    for o in observacoes:
        if o.valor is not None and type(o.valor) is not bool:
            raise ValueError('Observacao exige bool ou None')
        if o.chave == chave and o.valor is not None:
            valores.add(o.valor)
    if not valores:
        return Verdade.DESCONHECIDO
    if len(valores) > 1:
        return Verdade.CONFLITANTE
    return Verdade.VERDADEIRO if True in valores else Verdade.FALSO


def validar_regra(r):
    if type(r.camada) is not int or not 1 <= r.camada <= 8 or not isinstance(r.id, str) or not r.id or not isinstance(r.conclusao, str) or not r.conclusao:
        raise ValueError('Regra malformada')
    if r.estado not in ('candidato', 'validado', 'aprovado', 'publicado', 'rejeitado', 'validado_holdout'):
        raise ValueError('Estado invalido')
    if not isinstance(r.termos, tuple):
        raise ValueError('Termos devem ser tuplas imutaveis')
    for t in r.termos:
        if not isinstance(t, tuple): raise ValueError('Termo invalido')
        for l in t:
            if not isinstance(l, tuple) or len(l) != 2 or not isinstance(l[0], str) or not l[0] or type(l[1]) is not bool:
                raise ValueError('Literal invalido')


@dataclass
class HipoteseRegra:
    regra: Regra
    acerto_treino: float
    acerto_holdout: float | None
    estado: str
    contrarios: list = field(default_factory=list)
    aviso: str = 'regra induzida de exemplos; validada em casos inéditos, não provada'


class MotorRegras:
    def __init__(self, semente=11):
        self.rng = random.Random(semente)
        self.autorizadas: dict[str, str] = {}   # id -> assinatura do conteúdo autorizado

    # -------------------------------------------------------------- avaliação (V28, estendida para OU de termos)
    def avaliar(self, regra: Regra, observacoes: Sequence[Observacao]) -> Verdade:
        # Logica de Belnap: pares (evidencia positiva, negativa).
        validar_regra(regra)
        obs = tuple(observacoes)
        fatos = {}
        for o in obs:
            if not isinstance(o.chave, str) or not o.chave or (o.valor is not None and type(o.valor) is not bool):
                raise ValueError('Observacao invalida')
            if o.valor is not None:
                fatos.setdefault(o.chave, set()).add(o.valor)
        pares = []
        for termo in regra.termos:
            lits = [(v in fatos.get(k, set()), (not v) in fatos.get(k, set())) for k, v in termo]
            pares.append((all(p for p, n in lits), any(n for p, n in lits)))
        par = (any(p for p, n in pares), all(n for p, n in pares))
        return {(True,False): Verdade.VERDADEIRO, (False,True): Verdade.FALSO,
                (False,False): Verdade.DESCONHECIDO, (True,True): Verdade.CONFLITANTE}[par]

    def autorizar(self, regra: Regra):
        validar_regra(regra)
        self.autorizadas[regra.id] = regra.assinatura()

    def autorizada(self, regra: Regra) -> bool:
        return self.autorizadas.get(regra.id) == regra.assinatura()

    def decidir(self, regras: Sequence[Regra], observacoes: Sequence[Observacao], acao: str, manifesto=None) -> str:
        """Semântica da V28.1 da outra IA (incorporada em 11/11): só vale regra cujo CONTEÚDO bate com o manifesto confiável;
        o texto 'validado' sozinho não dá autoridade; proibição possível (fato desconhecido/conflitante) na mesma camada ou acima
        de uma permissão -> 'adiado'; sem nada ativo mas com ambiguidade -> 'adiado'. Fato com valor None = desconhecido."""
        man = self.autorizadas if manifesto is None else manifesto
        obs = tuple(observacoes)
        for o in obs:
            if o.valor is not None and type(o.valor) is not bool: raise ValueError('Observacao invalida')
        ativos, ambiguos = [], []
        for r in regras:
            validar_regra(r)
            if man.get(r.id) != r.assinatura() or r.estado not in ('validado', 'aprovado', 'publicado'):
                continue
            if r.conclusao not in (f'permitir:{acao}', f'proibir:{acao}'):
                continue
            v = self.avaliar(r, obs)  # fato None foi tirado de obs: a chave fica desconhecida, nunca falsa
            if v is Verdade.VERDADEIRO:
                ativos.append(r)
            elif v in (Verdade.CONFLITANTE, Verdade.DESCONHECIDO):
                ambiguos.append(r)
        if not ativos:
            return 'adiado' if ambiguos else 'sem_decisao'
        topo = min(r.camada for r in ativos)
        concl = {r.conclusao for r in ativos if r.camada == topo}
        if f'proibir:{acao}' in concl:
            return 'proibido'
        if any(r.conclusao.startswith('proibir:') and r.camada <= topo for r in ambiguos):
            return 'adiado'
        return 'permitido'

    # -------------------------------------------------------------- indução com exceções
    def _buscar(self, tr, max_literais, max_termos, custo_literal):
        """devolve a melhor regra (tupla de termos) para os exemplos tr, pela busca em feixe com custo por literal."""
        chaves = sorted(set.intersection(*(set(a) for a, _ in tr)))
        n = len(tr)
        todos = (1 << n) - 1
        bits = {}
        for k in chaves:
            b = 0
            for i, (a, _) in enumerate(tr):
                if a[k]:
                    b |= 1 << i
            bits[(k, True)] = b
            bits[(k, False)] = todos & ~b
        pos = 0
        for i, (_, r) in enumerate(tr):
            if r:
                pos |= 1 << i
        neg = todos & ~pos
        termos = []
        lits = list(bits)
        # Limite explicito para evitar explosao de combinacoes.
        import math
        if sum(math.comb(len(lits), k) for k in range(1, min(max_literais, len(lits))+1)) > 100000:
            raise ValueError('Busca excede orcamento de 100000 combinacoes; reduza atributos/literais')
        for k in range(1, max_literais + 1):
            for comb in itertools.combinations(lits, k):
                if len({c[0] for c in comb}) < k:
                    continue
                b = todos
                for c in comb:
                    b &= bits[c]
                if b & pos:
                    termos.append((comb, b))
        termos.sort(key=lambda t: (bin(t[1] & neg).count('1') - bin(t[1] & pos).count('1'), len(t[0])))
        por_cob = {}
        for t in termos:
            if t[1] not in por_cob:
                por_cob[t[1]] = t
        termos = list(por_cob.values())[:2000]

        def custo(sel):
            cob = 0
            for _, b in sel:
                cob |= b
            erros = bin((cob & neg) | (pos & ~cob)).count('1')
            return erros + custo_literal * sum(len(t) for t, _ in sel)

        melhor = ((), custo(()))
        feixe = [((), 0)]
        for _ in range(max_termos):
            novos = {}
            for sel, cob in feixe:
                for t in termos:
                    if (t[1] | cob) == cob:
                        continue
                    s2 = tuple(sorted(sel + (t,), key=lambda z: z[0]))
                    if s2 not in novos:
                        novos[s2] = custo(s2)
            if not novos:
                break
            ordem = sorted(novos.items(), key=lambda kv: kv[1])[:40]
            if ordem[0][1] < melhor[1] - 1e-12:
                melhor = ordem[0]
            feixe = []
            for s2, _ in ordem:
                cob = 0
                for _, b in s2:
                    cob |= b
                feixe.append((s2, cob))
        return tuple(tuple(sorted(t)) for t, _ in melhor[0])

    def induzir(self, exemplos: Sequence[tuple[Mapping[str, bool], bool]], conclusao='sim', frac_holdout=0.3,
                max_literais=3, max_termos=3, custo_literal=0.6, min_acerto=0.9, id_regra=None):
        """custo_literal=None: escolhe o rigor (quanto custa cada literal) por validação cruzada em 3 partes DENTRO do treino.
        Pouco rigor decora o erro do modelo; muito rigor joga fora uma exceção verdadeira. O holdout não participa da escolha."""
        if not 0 < frac_holdout < 1 or not 0 <= min_acerto <= 1 or type(max_literais) is not int or not 1 <= max_literais <= 8 or type(max_termos) is not int or not 1 <= max_termos <= 8:
            raise ValueError('Parametros invalidos')
        if custo_literal is not None and not 0 <= custo_literal < float('inf'): raise ValueError('Custo invalido')
        ex = []
        for a, r in exemplos:
            if r is not None and type(r) is not bool: raise ValueError('Rotulo invalido')
            if any(not isinstance(k,str) or not k or (v is not None and type(v) is not bool) for k,v in a.items()): raise ValueError('Atributo invalido')
            if r is not None: ex.append(({k:v for k,v in a.items() if v is not None}, r))
        if len(ex) < 6:
            return None
        # Grupos de atributos identicos nao atravessam a fronteira de treino/teste.
        grupos = {}
        for a,r in ex: grupos.setdefault(tuple(sorted(a.items())), []).append((a,r))
        gs = list(grupos.values()); self.rng.shuffle(gs)
        if len(gs) < 8:
            tr, ho = ex, []  # evidencia insuficiente para generalizacao
        else:
            corte = max(4, min(len(gs)-2, int(len(gs)*(1-frac_holdout))))
            tr = [x for g in gs[:corte] for x in g]; ho = [x for g in gs[corte:] for x in g]
        if custo_literal is None:
            opcoes = (0.25, 0.5, 0.9, 1.5)
            if len(tr) >= 18:
                erros = {}
                for cl in opcoes:
                    e = 0
                    for dobra in range(3):
                        val = tr[dobra::3]
                        fit = [z for i, z in enumerate(tr) if i % 3 != dobra]
                        f = self.funcao(Regra('cv', self._buscar(fit, max_literais, max_termos, cl), conclusao))
                        e += sum(f(a) != r for a, r in val)
                    erros[cl] = e
                custo_literal = min(opcoes, key=lambda cl: (erros[cl], -cl))  # empate -> regra mais simples
            else:
                custo_literal = 0.6
        termos = self._buscar(tr, max_literais, max_termos, custo_literal)
        regra = Regra(id_regra or 'hipotese:' + hashlib.sha256(repr((termos, conclusao)).encode()).hexdigest()[:24], termos, conclusao, 8, 'candidato')
        f = self.funcao(regra)
        acc_tr = sum(f(a) == r for a, r in tr) / len(tr)
        acc_ho = (sum(f(a) == r for a, r in ho) / len(ho)) if ho else None
        contrarios = [(a, r) for a, r in ex if f(a) != r]
        if acc_tr < min_acerto:
            estado = 'rejeitado'
        elif acc_ho is not None and acc_ho >= min_acerto and len({tuple(sorted(a.items())) for a,_ in ho}) >= 3 and all(sum(f(a)==r for a,r in ho if r is v) / max(1,sum(r is v for a,r in ho)) >= min_acerto for v in (True, False)):
            estado = 'validado_holdout'
        else:
            estado = 'candidato'
        return HipoteseRegra(regra, round(acc_tr, 4), None if acc_ho is None else round(acc_ho, 4), estado, contrarios)

    @staticmethod
    def funcao(regra: Regra):
        def f(atr):
            v = MotorRegras().avaliar(regra, [Observacao(k, v, 'atributo') for k,v in atr.items()])
            return True if v is Verdade.VERDADEIRO else False if v is Verdade.FALSO else None
        return f
