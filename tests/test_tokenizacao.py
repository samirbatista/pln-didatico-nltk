"""Módulo 2 — segmentação e tokenização.

Critério do planejamento: "Parágrafo com pontuação e números → separação
correta de sentenças e lista limpa de tokens."
"""

from __future__ import annotations

import pytest

from pln_didatico.tokenizacao import (
    ResultadoTokenizacao,
    demonstrar_tokenizacao,
    segmentar_sentencas,
    tokenizar_palavras,
    tokenizar_regexp,
)

pytestmark = pytest.mark.usefixtures("punkt")


class TestSegmentacao:
    def test_separa_sentencas_por_ponto(self):
        assert segmentar_sentencas("Primeira frase. Segunda frase.") == [
            "Primeira frase.",
            "Segunda frase.",
        ]

    def test_abreviacao_nao_encerra_sentenca(self):
        """O Punkt é treinado, não é um split('.')."""
        sentencas = segmentar_sentencas("O Dr. Silva chegou cedo. Todos aplaudiram.")
        assert len(sentencas) == 2
        assert "Dr. Silva" in sentencas[0]

    def test_reconhece_interrogacao_e_exclamacao(self):
        assert len(segmentar_sentencas("Quem veio? Ninguém! Que pena.")) == 3

    @pytest.mark.parametrize("vazio", ["", "   ", "\n\t "])
    def test_texto_vazio_devolve_lista_vazia(self, vazio: str):
        assert segmentar_sentencas(vazio) == []

    def test_texto_de_exemplo_tem_multiplas_sentencas(self, texto: str):
        assert len(segmentar_sentencas(texto)) >= 10


class TestTokenizacaoDePalavras:
    def test_pontuacao_vira_token_proprio(self):
        assert tokenizar_palavras("Olá, mundo!") == ["Olá", ",", "mundo", "!"]

    def test_preserva_numero_decimal_com_virgula(self):
        assert "3,14" in tokenizar_palavras("O valor de pi é 3,14 aproximadamente.")

    def test_preserva_data_com_barras(self):
        assert "07/04/2024" in tokenizar_palavras("Aconteceu em 07/04/2024 à tarde.")


class TestTokenizacaoPorRegexp:
    def test_descarta_toda_a_pontuacao(self):
        tokens = tokenizar_regexp("Olá, mundo! Tudo bem?")
        assert tokens == ["Olá", "mundo", "Tudo", "bem"]
        assert all(token.isalnum() for token in tokens)

    def test_estilhaca_numero_decimal(self):
        """O preço de não usar modelo: 3,14 vira dois tokens."""
        assert tokenizar_regexp("pi é 3,14") == ["pi", "é", "3", "14"]

    def test_aceita_padrao_customizado(self):
        assert tokenizar_regexp("abc 123 def", padrao=r"\d+") == ["123"]

    def test_nao_precisa_de_recurso_baixado(self):
        """Regex pura: funciona mesmo sem nenhum download do NLTK."""
        assert tokenizar_regexp("uma frase qualquer") == ["uma", "frase", "qualquer"]


class TestResultado:
    @pytest.fixture
    def resultado(self, texto: str) -> ResultadoTokenizacao:
        return demonstrar_tokenizacao(texto)

    def test_reune_as_tres_estrategias(self, resultado: ResultadoTokenizacao):
        assert resultado.sentencas and resultado.palavras and resultado.palavras_regexp

    def test_regexp_produz_menos_tokens_que_word_tokenize(
        self, resultado: ResultadoTokenizacao
    ):
        assert len(resultado.palavras_regexp) < len(resultado.palavras)

    def test_contadores_batem_com_as_listas(self, resultado: ResultadoTokenizacao):
        assert resultado.total_sentencas == len(resultado.sentencas)
        assert resultado.total_palavras == len(resultado.palavras)

    def test_media_de_palavras_por_sentenca(self, resultado: ResultadoTokenizacao):
        esperado = resultado.total_palavras / resultado.total_sentencas
        assert resultado.media_palavras_por_sentenca == pytest.approx(esperado)

    def test_media_com_texto_vazio_nao_divide_por_zero(self):
        vazio = ResultadoTokenizacao("", [], [], [])
        assert vazio.media_palavras_por_sentenca == 0.0

    def test_descartados_sao_pontuacao_e_tokens_compostos(
        self, resultado: ResultadoTokenizacao
    ):
        descartados = set(resultado.descartados_pelo_regexp)
        assert {",", ".", ":"} <= descartados
        assert {"3,14", "07/04/2024", "Dr."} <= descartados

    def test_nenhum_descartado_quando_nao_ha_pontuacao(self):
        resultado = demonstrar_tokenizacao("uma frase sem pontuacao alguma")
        assert resultado.descartados_pelo_regexp == []
