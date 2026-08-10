"""Módulo 6 — chunking com RegexpParser.

Critério do planejamento: "Sentença etiquetada → identificação clara dos
sintagmas nominais (ex.: (NP O/ART menino/N))."
"""

from __future__ import annotations

import pytest
from nltk import RegexpParser
from nltk.tree import Tree

from pln_didatico.chunking import (
    GRAMATICA_PADRAO,
    analisar,
    criar_parser,
    demonstrar_chunking,
    extrair_chunks,
    subarvores,
    texto_do_chunk,
)

SENTENCA = [
    ("O", "ART"),
    ("menino", "N"),
    ("leu", "V"),
    ("o", "ART"),
    ("livro", "N"),
    ("novo", "ADJ"),
    (".", "."),
]


class TestParser:
    def test_compila_a_gramatica_padrao(self):
        assert isinstance(criar_parser(), RegexpParser)

    def test_aceita_gramatica_customizada(self):
        arvore = analisar(SENTENCA, r"VP: {<V>}")
        assert [texto_do_chunk(s) for s in subarvores(arvore, "VP")] == ["leu"]


class TestSintagmasNominais:
    @pytest.fixture
    def arvore(self) -> Tree:
        return analisar(SENTENCA)

    def test_identifica_os_dois_sintagmas(self, arvore: Tree):
        assert [texto_do_chunk(s) for s in subarvores(arvore, "NP")] == [
            "O menino",
            "o livro novo",
        ]

    def test_reproduz_o_exemplo_do_planejamento(self, arvore: Tree):
        """(NP O/ART menino/N) — literalmente o critério de sucesso."""
        primeiro = subarvores(arvore, "NP")[0]
        assert primeiro.leaves() == [("O", "ART"), ("menino", "N")]

    def test_o_verbo_fica_de_fora_dos_chunks(self, arvore: Tree):
        dentro = {p for s in subarvores(arvore, "NP") for p, _ in s.leaves()}
        assert "leu" not in dentro

    def test_adjetivo_posposto_entra_no_sintagma(self, arvore: Tree):
        assert "novo" in texto_do_chunk(subarvores(arvore, "NP")[1])

    def test_raiz_da_arvore_e_s(self, arvore: Tree):
        assert arvore.label() == "S"

    def test_extrair_chunks_devolve_pares(self, arvore: Tree):
        assert extrair_chunks(arvore)[0] == [("O", "ART"), ("menino", "N")]


class TestVariacoesDeGramatica:
    @pytest.mark.parametrize(
        "sentenca, esperado",
        [
            ([("casa", "N")], ["casa"]),
            ([("a", "ART"), ("casa", "N")], ["a casa"]),
            ([("bela", "ADJ"), ("casa", "N")], ["bela casa"]),
            ([("duas", "NUM"), ("casas", "N")], ["duas casas"]),
            ([("Brasil", "NPROP")], ["Brasil"]),
            ([("casa", "N"), ("velha", "ADJ")], ["casa velha"]),
        ],
    )
    def test_padroes_aceitos_pela_gramatica(self, sentenca, esperado):
        resultado = demonstrar_chunking(sentenca)
        assert resultado.sintagmas_nominais == esperado

    def test_sintagma_preposicionado(self):
        sentenca = [("de", "PREP"), ("o", "ART"), ("livro", "N")]
        resultado = demonstrar_chunking(sentenca)
        assert resultado.sintagmas_preposicionados == ["de o livro"]

    def test_sentenca_sem_substantivo_nao_gera_np(self):
        resultado = demonstrar_chunking([("correu", "V"), ("rápido", "ADV")])
        assert resultado.sintagmas_nominais == []
        assert resultado.cobertura == 0.0


class TestResultado:
    @pytest.fixture
    def resultado(self):
        return demonstrar_chunking(SENTENCA)

    def test_guarda_a_gramatica_usada(self, resultado):
        assert resultado.gramatica == GRAMATICA_PADRAO

    def test_representacao_usa_parenteses_do_nltk(self, resultado):
        texto = resultado.representacao
        assert texto.startswith("(S")
        assert "NP" in texto and "O/ART" in texto

    def test_cobertura_e_a_fracao_dentro_de_chunks(self, resultado):
        # 5 tokens em NPs, de 7 no total
        assert resultado.cobertura == pytest.approx(5 / 7)

    def test_cobertura_de_sentenca_vazia(self):
        assert demonstrar_chunking([]).cobertura == 0.0

    def test_preserva_a_sentenca_de_entrada(self, resultado):
        assert resultado.sentenca == SENTENCA


def test_gramatica_declara_np_antes_de_pp():
    """A ordem importa: o PP consome o NP já formado."""
    linhas = [l.strip() for l in GRAMATICA_PADRAO.strip().splitlines()]
    assert linhas[0].startswith("NP:")
    assert linhas[1].startswith("PP:")
