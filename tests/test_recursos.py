"""Módulo 1 — gerenciamento de recursos do NLTK."""

from __future__ import annotations

import pytest

from pln_didatico import recursos
from pln_didatico.recursos import (
    RECURSOS,
    RECURSOS_BASICOS,
    Recurso,
    RecursoIndisponivelError,
    RelatorioAmbiente,
    caminhos_candidatos,
    configurar_ambiente,
    diretorio_dados,
    exigir,
    por_pacote,
)


class TestCaminhosCandidatos:
    def test_gera_a_variante_zipada(self):
        assert caminhos_candidatos("corpora/machado") == (
            "corpora/machado",
            "corpora/machado.zip/machado/",
        )

    def test_caminho_sem_pasta(self):
        assert caminhos_candidatos("machado") == ("machado", "machado.zip/machado/")

    @pytest.mark.parametrize(
        "caminho",
        ["corpora/machado.zip/machado/", "corpora/algo/"],
    )
    def test_nao_duplica_quando_ja_e_zip_ou_pasta(self, caminho: str):
        assert caminhos_candidatos(caminho) == (caminho,)


class TestRecurso:
    def test_disponivel_aceita_forma_zipada(self, monkeypatch):
        """Recurso deixado como .zip continua sendo utilizável — e detectável."""
        visitados = []

        def find_falso(caminho):
            visitados.append(caminho)
            if caminho.endswith(".zip/x/"):
                return "/algum/lugar"
            raise LookupError(caminho)

        monkeypatch.setattr(recursos.nltk.data, "find", find_falso)
        assert Recurso("x", "corpora/x", "desc").disponivel() is True
        assert visitados == ["corpora/x", "corpora/x.zip/x/"]

    def test_indisponivel_quando_nenhuma_forma_existe(self, monkeypatch):
        monkeypatch.setattr(
            recursos.nltk.data,
            "find",
            lambda caminho: (_ for _ in ()).throw(LookupError(caminho)),
        )
        assert Recurso("x", "corpora/x", "desc").disponivel() is False

    def test_e_imutavel(self):
        with pytest.raises(Exception):
            RECURSOS[0].pacote = "outro"  # type: ignore[misc]


class TestCatalogo:
    def test_cobre_os_seis_recursos_do_planejamento(self):
        esperados = {
            "punkt",
            "punkt_tab",
            "stopwords",
            "rslp",
            "mac_morpho",
            "machado",
        }
        assert {r.pacote for r in RECURSOS} == esperados

    def test_basicos_excluem_os_corpora_grandes(self):
        pacotes = {r.pacote for r in RECURSOS_BASICOS}
        assert "mac_morpho" not in pacotes and "machado" not in pacotes
        assert pacotes <= {r.pacote for r in RECURSOS}

    def test_todo_recurso_tem_descricao(self):
        assert all(r.descricao.strip() for r in RECURSOS)

    def test_por_pacote_encontra(self):
        assert por_pacote("rslp").caminho == "stemmers/rslp"

    def test_por_pacote_rejeita_desconhecido(self):
        with pytest.raises(KeyError, match="inexistente"):
            por_pacote("inexistente")


class TestConfigurarAmbiente:
    def test_nao_baixa_o_que_ja_existe(self, monkeypatch):
        chamadas = []
        monkeypatch.setattr(Recurso, "disponivel", lambda self: True)
        monkeypatch.setattr(
            recursos.nltk, "download", lambda *a, **k: chamadas.append(a)
        )

        relatorio = configurar_ambiente(RECURSOS)

        assert chamadas == []
        assert len(relatorio.ja_presentes) == len(RECURSOS)
        assert relatorio.pronto

    def test_marca_como_baixado_quando_o_download_resolve(self, monkeypatch):
        estado = {"presente": False}
        monkeypatch.setattr(Recurso, "disponivel", lambda self: estado["presente"])

        def download(*a, **k):
            estado["presente"] = True

        monkeypatch.setattr(recursos.nltk, "download", download)

        relatorio = configurar_ambiente([Recurso("x", "corpora/x", "d")])

        assert [r.pacote for r in relatorio.baixados] == ["x"]
        assert relatorio.pronto

    def test_falha_de_rede_nao_interrompe(self, monkeypatch):
        """Requisito do planejamento: não abortar quando o download falha."""
        monkeypatch.setattr(Recurso, "disponivel", lambda self: False)

        def explode(*a, **k):
            raise OSError("sem rede")

        monkeypatch.setattr(recursos.nltk, "download", explode)

        relatorio = configurar_ambiente([Recurso("x", "corpora/x", "d")])

        assert [r.pacote for r in relatorio.falharam] == ["x"]
        assert not relatorio.pronto

    def test_download_silencioso_que_nao_resolve_vira_falha(self, monkeypatch):
        monkeypatch.setattr(Recurso, "disponivel", lambda self: False)
        monkeypatch.setattr(recursos.nltk, "download", lambda *a, **k: None)

        relatorio = configurar_ambiente([Recurso("x", "corpora/x", "d")])

        assert len(relatorio.falharam) == 1

    def test_sem_download_nao_toca_na_rede(self, monkeypatch):
        monkeypatch.setattr(Recurso, "disponivel", lambda self: False)

        def explode(*a, **k):  # pragma: sem cobertura
            raise AssertionError("não deveria ter baixado nada")

        monkeypatch.setattr(recursos.nltk, "download", explode)

        relatorio = configurar_ambiente(RECURSOS, permitir_download=False)

        assert len(relatorio.falharam) == len(RECURSOS)

    def test_usa_nltk_data_como_destino(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NLTK_DATA", str(tmp_path))
        monkeypatch.setattr(Recurso, "disponivel", lambda self: False)
        capturado = {}

        def download(pacote, quiet=True, download_dir=None):
            capturado["destino"] = download_dir

        monkeypatch.setattr(recursos.nltk, "download", download)

        configurar_ambiente([Recurso("x", "corpora/x", "d")])

        assert capturado["destino"] == str(tmp_path)


class TestDiretorioDados:
    def test_le_a_variavel_de_ambiente(self, monkeypatch):
        monkeypatch.setenv("NLTK_DATA", "/opt/nltk")
        assert diretorio_dados() == "/opt/nltk"

    @pytest.mark.parametrize("valor", ["", None])
    def test_ausente_ou_vazia_vira_none(self, monkeypatch, valor):
        if valor is None:
            monkeypatch.delenv("NLTK_DATA", raising=False)
        else:
            monkeypatch.setenv("NLTK_DATA", valor)
        assert diretorio_dados() is None


class TestRelatorio:
    def test_total_soma_as_tres_listas(self):
        r = Recurso("x", "c/x", "d")
        relatorio = RelatorioAmbiente(
            ja_presentes=[r], baixados=[r, r], falharam=[r]
        )
        assert relatorio.total == 4
        assert not relatorio.pronto

    def test_vazio_e_considerado_pronto(self):
        assert RelatorioAmbiente().pronto


class TestExigir:
    def test_passa_quando_tudo_esta_presente(self, monkeypatch):
        monkeypatch.setattr(Recurso, "disponivel", lambda self: True)
        exigir(*RECURSOS)  # não deve levantar

    def test_erro_lista_os_pacotes_e_ensina_a_resolver(self, monkeypatch):
        monkeypatch.setattr(Recurso, "disponivel", lambda self: False)
        with pytest.raises(RecursoIndisponivelError) as info:
            exigir(por_pacote("rslp"), por_pacote("stopwords"))
        mensagem = str(info.value)
        assert "rslp" in mensagem and "stopwords" in mensagem
        assert "setup" in mensagem


def test_modulo_nao_importa_o_resto_do_pacote():
    """Invariante que o Dockerfile depende para cachear os corpora.

    O ``recursos.py`` é copiado sozinho para uma camada intermediária e
    executado antes do código da aplicação existir na imagem. Se algum dia ele
    passar a importar outro módulo do pacote, o build quebra — este teste
    avisa antes.
    """
    import ast
    from pathlib import Path

    fonte = Path(recursos.__file__).read_text(encoding="utf-8")
    arvore = ast.parse(fonte)

    relativos = [
        no
        for no in ast.walk(arvore)
        if isinstance(no, ast.ImportFrom) and (no.level or 0) > 0
    ]
    assert relativos == [], "recursos.py precisa continuar sem imports do pacote"
