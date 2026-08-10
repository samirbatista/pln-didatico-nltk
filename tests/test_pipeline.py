"""Orquestração dos seis módulos e degradação graciosa."""

from __future__ import annotations

import pytest

from pln_didatico import pipeline as mod_pipeline
from pln_didatico.pipeline import ResultadoPipeline, executar_pipeline
from pln_didatico.recursos import RelatorioAmbiente


def _sem_pacotes(*ausentes: str):
    """Fábrica de substituto para ``por_pacote`` que finge recursos ausentes."""
    original = mod_pipeline.por_pacote

    def falso(nome: str):
        recurso = original(nome)
        if nome in ausentes:
            return type(recurso)(recurso.pacote, "caminho/inexistente", recurso.descricao)
        return recurso

    return falso


@pytest.fixture(autouse=True)
def sem_rede(monkeypatch):
    """Nenhum teste de pipeline deve depender de download."""
    monkeypatch.setattr(
        mod_pipeline, "configurar_ambiente", lambda *a, **k: RelatorioAmbiente()
    )


class TestResultadoPipeline:
    def test_conta_apenas_os_modulos_executados(self):
        assert ResultadoPipeline(RelatorioAmbiente()).modulos_executados == 1

    def test_avisos_comeca_vazio_e_e_independente(self):
        a, b = ResultadoPipeline(RelatorioAmbiente()), ResultadoPipeline(RelatorioAmbiente())
        a.avisos.append("x")
        assert b.avisos == []


@pytest.fixture(scope="module")
def resultado(punkt, normalizadores, corpus_macmorpho):
    """Pipeline completo, executado uma única vez para toda a classe.

    O módulo 5 treina no Mac-Morpho; repetir isso a cada teste custaria
    segundos por asserção.
    """
    return executar_pipeline(permitir_download=False, diretorio_saida=None)


@pytest.mark.corpus
class TestExecucaoCompleta:
    def test_roda_os_seis_modulos(self, resultado):
        assert resultado.modulos_executados == 6
        assert resultado.avisos == []

    def test_a_saida_de_cada_etapa_alimenta_a_seguinte(self, resultado):
        """Módulo 2 → 3: os tokens do regexp entram na normalização."""
        assert (
            resultado.normalizacao.tokens_originais
            == resultado.tokenizacao.palavras_regexp
        )

    def test_modulo_3_alimenta_o_modulo_4(self, resultado):
        assert resultado.lexical.total_tokens == len(
            resultado.normalizacao.tokens_sem_stopwords
        )

    def test_modulo_5_alimenta_o_modulo_6(self, resultado):
        """A sentença que vira árvore é a que o tagger acabou de etiquetar."""
        assert resultado.chunking.sentenca == resultado.tagging.exemplo

    def test_atinge_o_criterio_de_acuracia(self, resultado):
        assert resultado.tagging.acuracia_unigrama >= 0.75

    def test_encontra_os_sintagmas_esperados(self, resultado):
        assert resultado.chunking.sintagmas_nominais == ["O menino", "o livro novo"]

    def test_texto_customizado_e_respeitado(self, punkt, normalizadores):
        resultado = executar_pipeline(
            "O gato preto dormiu. A casa ficou silenciosa.",
            permitir_download=False,
            diretorio_saida=None,
        )
        assert resultado.tokenizacao.total_sentencas == 2

    def test_gera_graficos_no_diretorio_pedido(
        self, punkt, normalizadores, tmp_path
    ):
        resultado = executar_pipeline(
            "O gato preto dormiu na casa. A casa ficou silenciosa.",
            permitir_download=False,
            diretorio_saida=tmp_path,
        )
        assert len(resultado.lexical.graficos) == 2
        assert all(caminho.exists() for caminho in resultado.lexical.graficos)


class TestDegradacaoGraciosa:
    def test_sem_punkt_pula_do_2_ao_4_e_avisa(self, monkeypatch):
        monkeypatch.setattr(mod_pipeline, "por_pacote", _sem_pacotes("punkt", "mac_morpho"))

        resultado = executar_pipeline(permitir_download=False, diretorio_saida=None)

        assert resultado.tokenizacao is None
        assert resultado.normalizacao is None
        assert resultado.lexical is None
        assert any("punkt" in aviso for aviso in resultado.avisos)

    def test_sem_macmorpho_o_modulo_6_usa_a_sentenca_de_referencia(self, monkeypatch):
        monkeypatch.setattr(mod_pipeline, "por_pacote", _sem_pacotes("mac_morpho"))

        resultado = executar_pipeline(permitir_download=False, diretorio_saida=None)

        assert resultado.tagging is None
        assert resultado.chunking is not None
        assert resultado.chunking.sintagmas_nominais == ["O menino", "o livro novo"]
        assert any("mac_morpho" in aviso for aviso in resultado.avisos)

    def test_sem_nada_ainda_produz_o_modulo_6(self, monkeypatch):
        monkeypatch.setattr(
            mod_pipeline, "por_pacote", _sem_pacotes("punkt", "mac_morpho")
        )

        resultado = executar_pipeline(permitir_download=False, diretorio_saida=None)

        assert resultado.modulos_executados == 2  # ambiente + chunking
        assert len(resultado.avisos) == 2

    def test_machado_ausente_avisa_e_segue_com_o_texto(self, monkeypatch, punkt, normalizadores):
        monkeypatch.setattr(
            mod_pipeline, "por_pacote", _sem_pacotes("machado", "mac_morpho")
        )

        resultado = executar_pipeline(
            permitir_download=False, diretorio_saida=None, incluir_machado=True
        )

        assert resultado.lexical.fonte == "texto de exemplo"
        assert any("machado" in aviso for aviso in resultado.avisos)
