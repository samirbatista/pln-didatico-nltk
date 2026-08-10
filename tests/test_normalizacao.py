"""Módulo 3 — stopwords e stemming RSLP.

Critério do planejamento: "Lista de verbos flexionados → redução correta ao
radical segundo as regras do RSLP."
"""

from __future__ import annotations

import pytest

from pln_didatico.normalizacao import (
    ResultadoNormalizacao,
    agrupar_por_radical,
    carregar_stopwords,
    demonstrar_normalizacao,
    radicalizar,
    remover_stopwords,
)

pytestmark = pytest.mark.usefixtures("normalizadores")


class TestStopwords:
    def test_lista_do_portugues_tem_os_suspeitos_de_sempre(self):
        lista = carregar_stopwords()
        assert {"de", "a", "o", "que", "e", "não", "uma"} <= lista

    def test_e_um_conjunto_imutavel(self):
        assert isinstance(carregar_stopwords(), frozenset)

    def test_idioma_diferente_devolve_lista_diferente(self):
        assert carregar_stopwords("english") != carregar_stopwords("portuguese")


class TestRemocao:
    def test_remove_palavras_funcionais(self):
        tokens = ["o", "menino", "de", "azul", "que", "correu"]
        assert remover_stopwords(tokens) == ["menino", "azul", "correu"]

    def test_comparacao_ignora_maiusculas(self):
        assert remover_stopwords(["O", "Menino", "DE", "azul"]) == ["Menino", "azul"]

    def test_descarta_pontuacao_e_numeros_por_padrao(self):
        assert remover_stopwords(["menino", ",", "1950", "!"]) == ["menino"]

    def test_manter_nao_alfabeticos_preserva_numeros(self):
        resultado = remover_stopwords(
            ["menino", "1950", "!"], manter_nao_alfabeticos=True
        )
        assert resultado == ["menino", "1950", "!"]

    def test_extras_ampliam_a_lista(self):
        tokens = ["nltk", "corpus", "menino"]
        assert remover_stopwords(tokens, extras=["nltk", "corpus"]) == ["menino"]

    def test_lista_vazia_continua_vazia(self):
        assert remover_stopwords([]) == []


class TestRadicalizacao:
    @pytest.mark.parametrize(
        "palavra, radical",
        [
            ("correndo", "corr"),
            ("correram", "corr"),
            ("corredor", "corr"),
            ("estudando", "estud"),
            ("estudante", "estud"),
            ("meninas", "menin"),
            ("livros", "livr"),
        ],
    )
    def test_reduz_ao_radical_esperado(self, palavra: str, radical: str):
        assert radicalizar([palavra]) == [radical]

    def test_familia_verbal_colapsa_num_radical_so(self):
        """A observação didática central do módulo."""
        assert len(set(radicalizar(["correndo", "correram", "correríamos"]))) == 1

    def test_normaliza_maiusculas_antes_de_radicalizar(self):
        assert radicalizar(["CORRENDO"]) == radicalizar(["correndo"])

    def test_preserva_a_quantidade_de_tokens(self):
        tokens = ["casa", "casas", "casebre", "gato"]
        assert len(radicalizar(tokens)) == len(tokens)


class TestAgrupamento:
    def test_agrupa_variantes_sob_o_mesmo_radical(self):
        familias = agrupar_por_radical(["correndo", "correram", "gato"])
        assert sorted(familias["corr"]) == ["correndo", "correram"]
        assert familias["gat"] == ["gato"]

    def test_nao_repete_a_mesma_palavra_na_familia(self):
        assert agrupar_por_radical(["gato", "gato", "gato"])["gat"] == ["gato"]

    def test_entrada_vazia_devolve_dicionario_vazio(self):
        assert agrupar_por_radical([]) == {}


class TestDemonstracao:
    @pytest.fixture
    def resultado(self) -> ResultadoNormalizacao:
        tokens = [
            "O", "menino", "correndo", "de", "azul", "correram",
            "e", "os", "estudantes", "estudando", "muito",
        ]
        return demonstrar_normalizacao(tokens)

    def test_preserva_os_tokens_originais(self, resultado: ResultadoNormalizacao):
        assert resultado.tokens_originais[0] == "O"
        assert resultado.tokens_minusculos[0] == "o"

    def test_stopwords_saem_da_lista_final(self, resultado: ResultadoNormalizacao):
        assert "de" not in resultado.tokens_sem_stopwords
        assert "de" in resultado.stopwords_removidas

    def test_radicais_acompanham_os_tokens_filtrados(
        self, resultado: ResultadoNormalizacao
    ):
        assert len(resultado.radicais) == len(resultado.tokens_sem_stopwords)

    def test_pares_alinham_palavra_e_radical(self, resultado: ResultadoNormalizacao):
        assert ("correndo", "corr") in resultado.pares

    def test_familias_so_guardam_grupos_de_verdade(
        self, resultado: ResultadoNormalizacao
    ):
        assert all(len(palavras) > 1 for palavras in resultado.familias.values())
        assert sorted(resultado.familias["corr"]) == ["correndo", "correram"]

    def test_taxa_de_reducao_por_stopwords(self, resultado: ResultadoNormalizacao):
        assert 0 < resultado.taxa_reducao_stopwords < 1

    def test_taxa_de_reducao_de_vocabulario(self, resultado: ResultadoNormalizacao):
        assert resultado.taxa_reducao_vocabulario > 0

    def test_extras_chegam_ate_o_filtro(self):
        resultado = demonstrar_normalizacao(["menino", "azul"], extras=["azul"])
        assert resultado.tokens_sem_stopwords == ["menino"]


class TestTaxasSemDivisaoPorZero:
    def test_entrada_vazia_zera_as_taxas(self):
        vazio = demonstrar_normalizacao([])
        assert vazio.taxa_reducao_stopwords == 0.0
        assert vazio.taxa_reducao_vocabulario == 0.0

    def test_texto_so_de_stopwords_zera_o_vocabulario(self):
        resultado = demonstrar_normalizacao(["de", "a", "o", "que"])
        assert resultado.tokens_sem_stopwords == []
        assert resultado.taxa_reducao_stopwords == 1.0
        assert resultado.taxa_reducao_vocabulario == 0.0
