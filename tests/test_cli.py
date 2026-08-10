"""Interface de linha de comando."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pln_didatico import cli
from pln_didatico.cli import (
    COMANDOS,
    PADROES,
    analisar_argumentos,
    construir_parser,
    main,
)
from pln_didatico.recursos import RecursoIndisponivelError


class TestParser:
    def test_sem_subcomando_o_padrao_e_o_pipeline(self):
        assert analisar_argumentos([]).comando is None

    @pytest.mark.parametrize("comando", sorted(COMANDOS))
    def test_todo_subcomando_e_aceito(self, comando: str):
        assert analisar_argumentos([comando]).comando == comando

    def test_todo_subcomando_tem_implementacao(self):
        acoes = construir_parser()._subparsers._group_actions[0]  # type: ignore[union-attr]
        assert set(acoes.choices) == set(COMANDOS)

    def test_opcao_global_antes_do_subcomando(self):
        args = analisar_argumentos(["--saida", "/tmp/x", "tokenizacao"])
        assert args.saida == Path("/tmp/x") and args.comando == "tokenizacao"

    def test_opcao_global_depois_do_subcomando(self):
        args = analisar_argumentos(["tokenizacao", "--saida", "/tmp/x"])
        assert args.saida == Path("/tmp/x")

    def test_subcomando_nao_apaga_opcao_declarada_antes(self):
        """Regressão: o default do subparser sobrescrevia o valor do pai."""
        args = analisar_argumentos(["--palavra", "gato", "lexical"])
        assert args.palavra == "gato"

    def test_padroes_sao_aplicados_ao_namespace(self):
        args = analisar_argumentos(["tokenizacao"])
        for nome, valor in PADROES.items():
            assert getattr(args, nome) == valor

    def test_flags_especificas_de_subcomando(self):
        args = analisar_argumentos(["tagging", "--completo", "--tags-originais"])
        assert args.completo and args.tags_originais

    def test_limite_customizado(self):
        assert analisar_argumentos(["tagging", "--limite", "42"]).limite == 42

    def test_machado_disponivel_em_lexical_e_pipeline(self):
        assert analisar_argumentos(["lexical", "--machado"]).machado
        assert analisar_argumentos(["pipeline", "--machado"]).machado

    def test_subcomando_invalido_encerra_com_erro(self):
        with pytest.raises(SystemExit):
            analisar_argumentos(["inexistente"])


class TestEntrada:
    def test_texto_pela_linha_de_comando(self, punkt, coletor):
        assert main(["tokenizacao", "--texto", "Uma frase só."], coletor) == 0
        assert "Uma frase só." in coletor.texto

    def test_arquivo_tem_precedencia_sobre_texto(self, punkt, coletor, tmp_path):
        arquivo = tmp_path / "entrada.txt"
        arquivo.write_text("Do arquivo veio isto.", encoding="utf-8")

        codigo = main(
            ["tokenizacao", "--arquivo", str(arquivo), "--texto", "ignorado"], coletor
        )

        assert codigo == 0
        assert "Do arquivo veio isto." in coletor.texto
        assert "ignorado" not in coletor.texto

    def test_sem_entrada_usa_o_texto_de_exemplo(self, punkt, coletor):
        assert main(["tokenizacao"], coletor) == 0
        assert "Alan Turing" in coletor.texto

    def test_arquivo_inexistente_devolve_codigo_2(self, coletor, tmp_path):
        codigo = main(["tokenizacao", "--arquivo", str(tmp_path / "nao_existe")], coletor)
        assert codigo == 2
        assert "arquivo não encontrado" in coletor.texto


class TestComandos:
    def test_setup_sem_rede(self, coletor):
        codigo = main(["setup", "--sem-download"], coletor)
        assert codigo in (0, 1)
        assert "MÓDULO 1" in coletor.texto

    def test_setup_falho_devolve_codigo_1(self, monkeypatch, coletor):
        from pln_didatico.recursos import RECURSOS, RelatorioAmbiente

        monkeypatch.setattr(
            cli, "configurar_ambiente", lambda *a, **k: RelatorioAmbiente(falharam=list(RECURSOS))
        )
        assert main(["setup"], coletor) == 1

    def test_tokenizacao(self, punkt, coletor):
        assert main(["tokenizacao"], coletor) == 0
        assert "MÓDULO 2" in coletor.texto

    def test_normalizacao(self, normalizadores, coletor):
        assert main(["normalizacao"], coletor) == 0
        assert "MÓDULO 3" in coletor.texto
        assert "radical" in coletor.texto

    def test_lexical_sem_graficos(self, punkt, normalizadores, coletor):
        assert main(["lexical", "--sem-graficos"], coletor) == 0
        assert "MÓDULO 4" in coletor.texto
        assert "gráficos gerados" not in coletor.texto

    def test_lexical_gera_graficos_na_pasta_pedida(
        self, punkt, normalizadores, coletor, tmp_path
    ):
        assert main(["lexical", "--saida", str(tmp_path)], coletor) == 0
        assert (tmp_path / "frequencias.png").exists()
        assert (tmp_path / "dispersao.png").exists()

    def test_palavra_alvo_customizada(self, punkt, normalizadores, coletor):
        main(["lexical", "--sem-graficos", "--palavra", "corpora"], coletor)
        assert "Text.concordance('corpora')" in coletor.texto

    @pytest.mark.corpus
    def test_tagging(self, corpus_macmorpho, punkt, coletor):
        assert main(["tagging", "--limite", "1000"], coletor) == 0
        assert "MÓDULO 5" in coletor.texto
        assert "UnigramTagger + backoff" in coletor.texto

    @pytest.mark.corpus
    def test_tagging_com_tags_originais(self, corpus_macmorpho, punkt, coletor):
        main(["tagging", "--limite", "1000", "--tags-originais"], coletor)
        assert "simplificadas" not in coletor.texto

    @pytest.mark.corpus
    def test_chunking(self, corpus_macmorpho, punkt, coletor):
        assert main(["chunking"], coletor) == 0
        assert "NP → O menino" in coletor.texto

    def test_chunking_sem_macmorpho_usa_a_referencia(self, monkeypatch, coletor):
        monkeypatch.setattr(
            cli, "por_pacote", lambda nome: type("R", (), {"disponivel": lambda self: False})()
        )
        assert main(["chunking"], coletor) == 0
        assert "mac_morpho indisponível" in coletor.texto
        assert "NP → O menino" in coletor.texto

    @pytest.mark.corpus
    def test_pipeline_completo(self, punkt, normalizadores, corpus_macmorpho, coletor):
        assert main(["pipeline", "--sem-download", "--sem-graficos"], coletor) == 0
        for numero in range(1, 7):
            assert f"MÓDULO {numero}" in coletor.texto
        assert "6/6 módulos executados" in coletor.texto

    def test_pipeline_com_avisos_lista_a_secao(self, monkeypatch, coletor):
        from pln_didatico.pipeline import ResultadoPipeline
        from pln_didatico.recursos import RelatorioAmbiente

        resultado = ResultadoPipeline(RelatorioAmbiente(), avisos=["algo faltou"])
        monkeypatch.setattr(cli, "executar_pipeline", lambda *a, **k: resultado)

        assert main(["pipeline"], coletor) == 0
        assert "AVISOS" in coletor.texto
        assert "algo faltou" in coletor.texto
        assert "1/6 módulos executados. 1 aviso(s)." in coletor.texto


class TestTratamentoDeErros:
    def test_recurso_ausente_vira_codigo_2_com_orientacao(self, monkeypatch, coletor):
        def explode(*a, **k):
            raise RecursoIndisponivelError("faltou o pacote rslp; rode setup")

        monkeypatch.setitem(COMANDOS, "tokenizacao", explode)
        try:
            codigo = main(["tokenizacao"], coletor)
        finally:
            pass

        assert codigo == 2
        assert "ERRO" in coletor.texto and "rslp" in coletor.texto


class TestPontoDeEntrada:
    def test_executar_encerra_o_processo(self, monkeypatch):
        monkeypatch.setattr(cli, "main", lambda: 0)
        with pytest.raises(SystemExit) as info:
            cli.executar()
        assert info.value.code == 0

    def test_python_m_funciona(self):
        """`python -m pln_didatico` precisa continuar sendo um caminho válido."""
        processo = subprocess.run(
            [sys.executable, "-m", "pln_didatico", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert processo.returncode == 0
        assert "pln-didatico" in processo.stdout
