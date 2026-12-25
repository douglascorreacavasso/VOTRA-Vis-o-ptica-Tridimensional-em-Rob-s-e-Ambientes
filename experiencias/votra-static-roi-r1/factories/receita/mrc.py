# -*- coding: utf-8 -*-
"""MRC-28.1 — Motor de Receitas (Claude, 11/11/2026; parte do protótipo V28 de outra IA, ampliado).

Mantido da V28: planejador de custo mínimo (Dijkstra) sobre estados simulados; nada é executado fora da simulação.
Novo:
1. SÍNTESE de receita a partir de exemplos (entrada -> saída): procura a sequência mais curta de operações registradas que
   transforma as entradas nas saídas, com poda por equivalência observacional (duas sequências que dão o mesmo resultado em todos
   os exemplos contam como uma só) — é a "composição de procedimentos" que faltava;
2. aguenta exemplo com erro (tolerância), devolve os exemplos que contrariam a receita;
3. treino e holdout separados; receita só fica 'validado_holdout' se acertar entradas inéditas;
4. operações só de uma lista fechada (DSL): o motor nunca executa código vindo de fora."""
from __future__ import annotations

import hashlib
import heapq
import math
import itertools
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

OPS_TEXTO: dict[str, Callable[[str], str]] = {
    'inverter': lambda s: s[::-1],
    'maiusculas': lambda s: s.upper(),
    'minusculas': lambda s: s.lower(),
    'sem_vogais': lambda s: re.sub(r'[aeiouAEIOU]', '', s),
    'duplicar': lambda s: s + s,
    'primeira_ultima': lambda s: s[0] + s[-1] if s else s,
    'tres_primeiras': lambda s: s[:3],
    'capitalizar': lambda s: s[:1].upper() + s[1:].lower(),
    'sem_primeira': lambda s: s[1:],
    'sem_ultima': lambda s: s[:-1],
}


@dataclass(frozen=True)
class Acao:
    nome: str
    requer: frozenset
    acrescenta: frozenset
    remove: frozenset = frozenset()
    custo: float = 1.0
    impede: frozenset = frozenset()   # V28.1: ação proibida se algum destes fatos estiver presente


@dataclass(frozen=True)
class Receita:
    passos: tuple
    custo_total: float
    estado_final_previsto: frozenset
    estado: str = 'simulada_nao_executada'


@dataclass
class HipoteseReceita:
    passos: tuple
    acerto_treino: float
    acerto_holdout: float | None
    estado: str
    contrarios: list = field(default_factory=list)
    aviso: str = 'receita sintetizada de exemplos; validada em entradas inéditas, não provada'


def identidade_acao(a):
    return hashlib.sha256(repr((a.nome, sorted(a.requer), sorted(a.acrescenta), sorted(a.remove), a.custo, sorted(a.impede))).encode()).hexdigest()


def aplicar(passos, s, ops=OPS_TEXTO):
    for p in passos:
        s = ops[p](s)
    return s


class MotorReceitas:
    def __init__(self, ops=None, semente=13):
        self.ops = dict(OPS_TEXTO if ops is None else ops)
        self.rng = random.Random(semente)

    # -------------------------------------------------------------------- planejador V28 (mantido)
    def planejar(self, inicio: Iterable[str], objetivo: Iterable[str], acoes: Iterable[Acao], max_expansoes=1000,
                 manifesto_acoes=None, max_custo=1e9):
        """Dijkstra da V28 com as defesas da V28.1 (outra IA, incorporadas em 11/11): custo NaN/infinito/negativo, id duplicado,
        efeito contraditório e pré-condição contraditória são recusados; manifesto opcional liga a autorização ao CONTEÚDO da ação;
        o plano achado é re-executado simbolicamente antes de sair."""
        inicial, meta, acoes = frozenset(inicio), frozenset(objetivo), tuple(acoes)
        if type(max_expansoes) is not int or not (0 <= max_expansoes <= 100000):
            raise ValueError('Orçamento de estados inválido')
        if not math.isfinite(max_custo) or max_custo < 0:
            raise ValueError('Orçamento de custo inválido')
        nomes = set()
        for a in acoes:
            if not a.nome or a.nome in nomes:
                raise ValueError('Ação com identificador ausente ou duplicado')
            nomes.add(a.nome)
            if type(a.custo) not in (int, float) or not math.isfinite(a.custo) or a.custo < 0:
                raise ValueError('Custo negativo, não numérico ou não finito')
            if a.acrescenta & a.remove:
                raise ValueError('Efeito contraditório na mesma ação')
            if a.requer & a.impede:
                raise ValueError('Pré-condições contraditórias')
        if manifesto_acoes is not None:
            acoes = tuple(a for a in acoes if manifesto_acoes.get(a.nome) == identidade_acao(a))
        seq = itertools.count()
        fila = [(0.0, next(seq), inicial, ())]
        melhor = {inicial: 0.0}
        exp = 0
        while fila:
            custo, _, estado, caminho = heapq.heappop(fila)
            if custo > melhor.get(estado, float('inf')):
                continue
            if meta <= estado:
                r = Receita(caminho, custo, estado)
                if not self.validar_plano(inicial, meta, acoes, r):
                    raise AssertionError('Plano falhou na execução simbólica independente')
                return r
            exp += 1
            if exp > max_expansoes:
                return None
            for a in acoes:
                if a.requer <= estado and not (a.impede & estado):
                    nxt = (estado - a.remove) | a.acrescenta
                    c = custo + a.custo
                    if c <= max_custo and c < melhor.get(nxt, float('inf')):
                        melhor[nxt] = c
                        heapq.heappush(fila, (c, next(seq), nxt, caminho + (a.nome,)))
        return None

    @staticmethod
    def validar_plano(inicio, objetivo, acoes, plano):
        idx = {a.nome: a for a in acoes}
        st, total = frozenset(inicio), 0.0
        for p in plano.passos:
            a = idx.get(p)
            if a is None or not a.requer <= st or a.impede & st:
                return False
            st = (st - a.remove) | a.acrescenta
            total += a.custo
        return frozenset(objetivo) <= st and st == plano.estado_final_previsto and math.isclose(total, plano.custo_total, abs_tol=1e-9)

    # -------------------------------------------------------------------- síntese a partir de exemplos
    def sintetizar(self, exemplos, max_passos=4, frac_holdout=0.3, min_acerto=0.8, max_estados=200000):
        if type(max_passos) is not int or not 0 <= max_passos <= 12:
            raise ValueError('Profundidade inválida (0–12)')
        if type(max_estados) is not int or not 1 <= max_estados <= 200000:
            raise ValueError('Orçamento de estados inválido')
        if not 0 < frac_holdout < 1 or not 0 <= min_acerto <= 1:
            raise ValueError('Parâmetros de validação inválidos')
        ex = [(str(a), str(b)) for a, b in exemplos if b is not None]
        if len(ex) > 10000 or any(max(len(a), len(b)) > 16384 for a,b in ex):
            raise ValueError('Dados excedem o orçamento de entrada')
        grupos = {}
        for a,b in ex:
            grupos.setdefault(a, []).append((a,b))
        chaves = list(grupos)
        if len(chaves) < 3:
            return None
        self.rng.shuffle(chaves)
        corte = min(len(chaves)-1, max(2, int(len(chaves)*(1-frac_holdout))))
        tr = [p for k in chaves[:corte] for p in grupos[k]]
        ho = [p for k in chaves[corte:] for p in grupos[k]]
        entradas = tuple(a for a, _ in tr)
        alvo = tuple(b for _, b in tr)
        def acertos(saidas):
            return sum(s == t for s, t in zip(saidas, alvo))
        nivel = {entradas: ()}
        vistos = {entradas}
        melhor = ((), acertos(entradas))
        interrompido = False
        limite_chars = 8_000_000
        usados_chars = sum(map(len, entradas))
        for _ in range(max_passos):
            if melhor[1] == len(tr): break
            prox = {}
            for saidas, passos in nivel.items():
                for nome, f in self.ops.items():
                    if len(vistos) >= max_estados:
                        interrompido = True; break
                    nov = tuple(f(s) for s in saidas)
                    if any(not isinstance(s,str) or len(s)>65536 for s in nov):
                        continue
                    if nov in vistos: continue
                    tamanho = sum(map(len,nov))
                    if usados_chars+tamanho > limite_chars:
                        interrompido = True; break
                    usados_chars += tamanho
                    vistos.add(nov)
                    p = passos + (nome,)
                    prox[nov] = p
                    a = acertos(nov)
                    if a > melhor[1]: melhor = (p,a)
                if interrompido: break
            if interrompido or not prox: break
            nivel = prox
        passos = melhor[0]
        acc_tr = melhor[1]/len(tr)
        acc_ho = sum(aplicar(passos,a,self.ops)==b for a,b in ho)/len(ho)
        contrarios = [(a,b) for a,b in ex if aplicar(passos,a,self.ops)!=b]
        if acc_tr < min_acerto: estado = 'rejeitado'
        elif acc_ho >= min_acerto: estado = 'validado_holdout'
        else: estado = 'candidato'
        h = HipoteseReceita(passos,round(acc_tr,4),round(acc_ho,4),estado,contrarios)
        h.estados_explorados = len(vistos)
        h.limite_atingido = interrompido
        h.entradas_treino = len(chaves[:corte])
        h.entradas_holdout = len(chaves[corte:])
        if interrompido: h.aviso += '; busca limitada, sem garantia de ótimo'
        if h.entradas_holdout < 3: h.aviso += '; evidência inédita pequena'
        return h
