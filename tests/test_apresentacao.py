"""Camada de apresentação — formatação didática."""

from __future__ import annotations

import pytest

from pln_didatico.apresentacao import (
    LARGURA_MAXIMA,
    amostra,
    explicacao,
    formatar_ambiente,
    formatar_chunking,
    formatar_lexical,
    formatar_normalizacao,
    formatar_tagging,
    formatar_tokenizacao,
    largura,
    subtitulo,
    tabela,
    titulo,
)
from pln_didatico.chunking import demonstrar_chunking
from pln_didatico.lexical import ResultadoLexical
from pln_didatico.recursos import RECURSOS, RelatorioAmbiente
from pln_didatico.tagging import ResultadoTagging
from pln_didatico.tokenizacao import ResultadoTokenizacao


class TestPrimitivas:
    def test_largura_nunca_estoura_o_maximo(self):
        assert largura() <= LARGURA_MAXIMA

    def test_titulo_numerado(self):
        assert "MÓDULO 3: TESTE" in titulo("TESTE", 3)

    def test_titulo_sem_numero(self):
        saida = titulo("AVISOS")
        assert "AVISOS" in saida and "MÓDULO" not in saida

    def test_subtitulo_tem_marcador_e_sublinhado(self):
        saida = subtitulo("frequências")
        assert saida.startswith("\n▸ frequências")
        assert "─" in saida

    def test_explicacao_prefixa_toda_linha(self):
        linhas = explicacao("palavra " * 60).splitlines()
        assert len(linhas) > 1
        assert all(linha.startswith("  ⓘ  ") for linha in linhas)

    def test_explicacao_de_texto_vazio(self):
        assert explicacao("") == "  ⓘ  "


class TestAmostra:
    def test_mostra_tudo_quando_cabe(self):
        assert amostra(["a", "b"], limite=5) == "['a', 'b']"

    def test_sinaliza_o_que_ficou_de_fora(self):
        assert amostra(list("abcde"), limite=2) == "['a', 'b', … +3]"

    def test_lista_vazia(self):
        assert amostra([]) == "[]"


class TestTabela:
    def test_alinha_as_colunas_pelo_maior_conteudo(self):
        saida = tabela([("a", "1"), ("palavra_longa", "22")], ("termo", "n"))
        linhas = saida.splitlines()
        assert linhas[0].startswith("termo" + " " * 9)
        assert len(linhas) == 4  # cabeçalho + separador + 2 linhas

    def test_converte_valores_nao_textuais(self):
        assert "42" in tabela([("x", 42)], ("a", "b"))

    def test_sem_linhas_mantem_o_cabecalho(self):
        saida = tabela([], ("termo", "n"))
        assert saida.splitlines()[0] == "termo  n"
        assert len(saida.splitlines()) == 2


class TestFormatadores:
    def test_ambiente_pronto(self):
        relatorio = RelatorioAmbiente(ja_presentes=list(RECURSOS))
        saida = formatar_ambiente(relatorio)
        assert "já presente" in saida
        assert "6 recursos estão prontos" in saida

    def test_ambiente_com_falha_orienta_o_usuario(self):
        relatorio = RelatorioAmbiente(baixados=[RECURSOS[0]], falharam=[RECURSOS[5]])
        saida = formatar_ambiente(relatorio)
        assert "baixado" in saida and "indisponível" in saida
        assert "machado" in saida and "rede" in saida

    def test_tokenizacao(self):
        resultado = ResultadoTokenizacao(
            "Oi, mundo!", ["Oi, mundo!"], ["Oi", ",", "mundo", "!"], ["Oi", "mundo"]
        )
        saida = formatar_tokenizacao(resultado)
        assert "sent_tokenize — 1 sentenças" in saida
        assert "word_tokenize — 4 tokens" in saida
        assert "o que o regexp descartou" in saida

    def test_normalizacao(self, normalizadores):
        from pln_didatico.normalizacao import demonstrar_normalizacao

        saida = formatar_normalizacao(
            demonstrar_normalizacao(["o", "menino", "correndo", "correram"])
        )
        assert "stopwords removidas" in saida
        assert "palavra → radical" in saida
        assert "famílias que colapsaram" in saida
        assert "corr" in saida

    def test_normalizacao_sem_familias_omite_a_secao(self, normalizadores):
        from pln_didatico.normalizacao import demonstrar_normalizacao

        saida = formatar_normalizacao(demonstrar_normalizacao(["menino"]))
        assert "famílias que colapsaram" not in saida

    def test_lexical_completo(self, tmp_path):
        resultado = ResultadoLexical(
            total_tokens=10,
            vocabulario=8,
            mais_comuns=[("gato", 3)],
            hapaxes=["peixe"],
            concordancia=["... gato ..."],
            similares=["cachorro"],
            colocacoes=[("nova", "york")],
            palavra_alvo="gato",
            graficos=[tmp_path / "f.png"],
        )
        saida = formatar_lexical(resultado)
        assert "riqueza lexical 0.800" in saida
        assert "nova york" in saida
        assert "gráficos gerados" in saida

    def test_lexical_vazio_usa_mensagens_de_ausencia(self):
        resultado = ResultadoLexical(0, 0, [], [], [], [], [], "x")
        saida = formatar_lexical(resultado)
        assert "sem ocorrências" in saida
        assert "sem resultados" in saida
        assert "nenhuma colocação" in saida

    def test_lexical_sinaliza_alvo_substituido(self):
        resultado = ResultadoLexical(
            1, 1, [], [], [], [], [], "outra", alvo_solicitado="linguagem"
        )
        saida = formatar_lexical(resultado)
        assert "'linguagem' não ocorre nesta fonte" in saida

    def test_tagging(self):
        resultado = ResultadoTagging(
            800, 200, 0.20, 0.87, [("O", "ART"), ("menino", "N")], 30, True
        )
        saida = formatar_tagging(resultado)
        assert "20.00%" in saida and "87.00%" in saida
        assert "simplificadas" in saida
        assert "O/ART" in saida

    def test_tagging_sem_exemplo_omite_a_secao(self):
        saida = formatar_tagging(ResultadoTagging(800, 200, 0.2, 0.87, [], 30, False))
        assert "sentença de exemplo" not in saida
        assert "simplificadas" not in saida

    def test_chunking(self):
        saida = formatar_chunking(
            demonstrar_chunking([("O", "ART"), ("menino", "N"), ("leu", "V")])
        )
        assert "NP → O menino" in saida
        assert "(S (NP O/ART menino/N) leu/V)" in saida
        assert "gramática" in saida

    def test_chunking_com_sintagma_preposicionado(self):
        saida = formatar_chunking(
            demonstrar_chunking([("de", "PREP"), ("o", "ART"), ("livro", "N")])
        )
        assert "PP → de o livro" in saida

    def test_chunking_sem_sintagmas(self):
        saida = formatar_chunking(demonstrar_chunking([("correu", "V")]))
        assert "nenhum sintagma casou" in saida


@pytest.mark.parametrize(
    "formatador, argumento",
    [
        (formatar_ambiente, RelatorioAmbiente(ja_presentes=list(RECURSOS))),
        (formatar_tokenizacao, ResultadoTokenizacao("a", ["a"], ["a"], ["a"])),
        (formatar_tagging, ResultadoTagging(1, 1, 0.1, 0.2, [], 1, True)),
        (formatar_lexical, ResultadoLexical(1, 1, [], [], [], [], [], "x")),
    ],
)
def test_todo_formatador_devolve_texto(formatador, argumento):
    saida = formatador(argumento)
    assert isinstance(saida, str) and saida.strip()
