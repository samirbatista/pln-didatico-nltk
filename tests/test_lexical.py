"""Módulo 4 — FreqDist, classe Text e gráficos.

Critério do planejamento: "Texto de teste (~200 palavras) → gráfico gerado sem
erros e lista de termos mais frequentes correta."
"""

from __future__ import annotations

import nltk
import pytest

from pln_didatico.lexical import (
    OBRA_PADRAO,
    TITULOS_MACHADO,
    analisar_estatisticas_lexicais,
    carregar_machado,
    colocacoes,
    concordancia,
    corrigir_cp1252,
    distribuicao,
    escolher_alvo,
    hapax_legomena,
    mais_comuns,
    obras_machado,
    plotar_dispersao,
    plotar_frequencias,
    similares,
    titulo_da_obra,
)

TOKENS = ["gato", "gato", "gato", "cachorro", "cachorro", "pássaro", "peixe"]


class TestFreqDist:
    def test_conta_ocorrencias(self):
        assert distribuicao(TOKENS)["gato"] == 3

    def test_mais_comuns_vem_ordenado(self):
        assert mais_comuns(TOKENS, 2) == [("gato", 3), ("cachorro", 2)]

    def test_mais_comuns_respeita_o_limite(self):
        assert len(mais_comuns(TOKENS, 1)) == 1

    def test_hapaxes_sao_os_que_aparecem_uma_vez(self):
        assert sorted(hapax_legomena(TOKENS)) == ["peixe", "pássaro"]

    def test_hapaxes_aceita_limite(self):
        assert len(hapax_legomena(TOKENS, limite=1)) == 1

    def test_sem_hapaxes_devolve_lista_vazia(self):
        assert hapax_legomena(["a", "a", "b", "b"]) == []


class TestClasseText:
    def test_concordancia_traz_a_palavra_no_contexto(self):
        tokens = "o menino leu o livro novo e o menino sorriu".split()
        linhas = concordancia(tokens, "menino")
        assert len(linhas) == 2
        assert all("menino" in linha for linha in linhas)

    def test_concordancia_respeita_o_limite_de_linhas(self):
        tokens = ["a", "x"] * 20
        assert len(concordancia(tokens, "x", linhas=3)) == 3

    def test_concordancia_de_palavra_ausente_e_vazia(self):
        assert concordancia(TOKENS, "elefante") == []

    def test_similares_de_palavra_ausente_e_vazio(self):
        """O NLTK imprime 'No matches'; a função converte isso em lista vazia."""
        assert similares(TOKENS, "elefante") == []

    def test_similares_respeita_o_limite(self):
        tokens = "o a b c d e f g h i j dorme".split() * 4
        assert len(similares(tokens, "a", n=3)) <= 3

    def test_similares_encontra_palavras_do_mesmo_contexto(self):
        tokens = "o gato dorme o cachorro dorme o pássaro dorme".split()
        assert similares(tokens, "gato")

    def test_colocacoes_encontra_bigramas_recorrentes(self):
        tokens = ("nova york é grande ".split() * 12) + "outra coisa".split()
        pares = colocacoes(tokens)
        assert ("nova", "york") in pares

    def test_colocacoes_devolve_tuplas(self):
        tokens = "sao paulo capital ".split() * 12
        assert all(isinstance(par, tuple) for par in colocacoes(tokens))


class TestEscolherAlvo:
    def test_prefere_palavra_longa_e_frequente(self):
        freq = nltk.FreqDist(["de"] * 50 + ["menino"] * 10 + ["ir"] * 30)
        assert escolher_alvo(freq) == "menino"

    def test_ignora_tokens_nao_alfabeticos(self):
        freq = nltk.FreqDist(["12345"] * 50 + ["menino"] * 2)
        assert escolher_alvo(freq) == "menino"

    def test_cai_para_a_mais_frequente_se_todas_forem_curtas(self):
        freq = nltk.FreqDist(["de"] * 5 + ["a"] * 2)
        assert escolher_alvo(freq) == "de"

    def test_distribuicao_vazia_devolve_a_alternativa(self):
        assert escolher_alvo(nltk.FreqDist(), alternativa="fallback") == "fallback"


class TestCorrigirEncoding:
    def test_travessao_mal_decodificado_vira_travessao(self):
        assert corrigir_cp1252("\x97") == "—"

    @pytest.mark.parametrize(
        "bruto, esperado", [("\x93", "“"), ("\x94", "”"), ("\x92", "’")]
    )
    def test_aspas_e_apostrofo(self, bruto: str, esperado: str):
        assert corrigir_cp1252(bruto) == esperado

    def test_texto_normal_passa_intacto(self):
        assert corrigir_cp1252("coração") == "coração"

    def test_byte_indefinido_em_cp1252_nao_quebra(self):
        assert corrigir_cp1252("\x81") == "\x81"

    def test_caractere_fora_do_latin1_nao_quebra(self):
        assert corrigir_cp1252("日本語") == "日本語"


class TestBackendDeGraficos:
    """`plotar_*` salva em arquivo; não pode sequestrar o backend do usuário."""

    def test_forca_agg_quando_o_backend_nao_e_inline(self, monkeypatch, tmp_path):
        import matplotlib

        forcados = []
        monkeypatch.setattr(matplotlib, "get_backend", lambda: "MacOSX")
        monkeypatch.setattr(
            matplotlib, "use", lambda nome, **k: forcados.append(nome)
        )

        plotar_frequencias(TOKENS, tmp_path / "f.png")

        assert forcados == ["Agg"]

    def test_preserva_o_backend_inline_do_jupyter(self, monkeypatch, tmp_path):
        import matplotlib

        forcados = []
        monkeypatch.setattr(
            matplotlib,
            "get_backend",
            lambda: "module://matplotlib_inline.backend_inline",
        )
        monkeypatch.setattr(
            matplotlib, "use", lambda nome, **k: forcados.append(nome)
        )

        plotar_frequencias(TOKENS, tmp_path / "f.png")

        assert forcados == []


class TestGraficos:
    def test_gera_o_png_de_frequencias(self, tmp_path):
        destino = plotar_frequencias(TOKENS, tmp_path / "freq.png")
        assert destino.exists() and destino.stat().st_size > 0

    def test_cria_a_pasta_de_saida_se_faltar(self, tmp_path):
        destino = plotar_frequencias(TOKENS, tmp_path / "nova" / "sub" / "freq.png")
        assert destino.exists()

    def test_frequencias_com_tokens_vazios_nao_quebra(self, tmp_path):
        assert plotar_frequencias([], tmp_path / "vazio.png").exists()

    def test_gera_o_png_de_dispersao(self, tmp_path):
        destino = plotar_dispersao(TOKENS, ["gato", "peixe"], tmp_path / "disp.png")
        assert destino.exists() and destino.stat().st_size > 0

    def test_dispersao_ignora_maiusculas(self, tmp_path):
        assert plotar_dispersao(["Gato"], ["gato"], tmp_path / "d.png").exists()

    def test_dispersao_sem_alvos_nao_quebra(self, tmp_path):
        assert plotar_dispersao(TOKENS, [], tmp_path / "d.png").exists()


class TestAnaliseCompleta:
    def test_estatisticas_do_texto_de_exemplo(self, tokens_limpos):
        resultado = analisar_estatisticas_lexicais(tokens_limpos)
        assert resultado.total_tokens == len(tokens_limpos)
        assert resultado.vocabulario == len(set(tokens_limpos))
        assert resultado.mais_comuns
        assert resultado.fonte == "texto de exemplo"

    def test_riqueza_lexical_entre_zero_e_um(self, tokens_limpos):
        resultado = analisar_estatisticas_lexicais(tokens_limpos)
        assert 0 < resultado.riqueza_lexical <= 1

    def test_riqueza_lexical_de_entrada_vazia(self):
        resultado = analisar_estatisticas_lexicais([], diretorio_saida=None)
        assert resultado.riqueza_lexical == 0.0

    def test_sem_diretorio_nao_gera_grafico(self, tokens_limpos):
        assert analisar_estatisticas_lexicais(tokens_limpos).graficos == []

    def test_com_diretorio_gera_os_dois_graficos(self, tokens_limpos, tmp_path):
        resultado = analisar_estatisticas_lexicais(
            tokens_limpos, diretorio_saida=tmp_path
        )
        assert len(resultado.graficos) == 2
        assert all(caminho.exists() for caminho in resultado.graficos)

    def test_dispersao_usa_as_mais_frequentes_quando_nao_ha_alvos(
        self, tokens_limpos, tmp_path
    ):
        resultado = analisar_estatisticas_lexicais(
            tokens_limpos, diretorio_saida=tmp_path, palavras_dispersao=()
        )
        assert len(resultado.graficos) == 2

    def test_sem_tokens_gera_so_o_grafico_de_frequencias(self, tmp_path):
        """Sem tokens não há alvo de dispersão — o gráfico é omitido."""
        resultado = analisar_estatisticas_lexicais(
            [], diretorio_saida=tmp_path, palavras_dispersao=()
        )
        assert len(resultado.graficos) == 1
        assert resultado.graficos[0].name == "frequencias.png"

    def test_alvo_ausente_e_substituido(self, tokens_limpos):
        resultado = analisar_estatisticas_lexicais(
            tokens_limpos, palavra_alvo="palavraquenaoexiste"
        )
        assert resultado.alvo_substituido
        assert resultado.alvo_solicitado == "palavraquenaoexiste"
        assert resultado.palavra_alvo in tokens_limpos

    def test_alvo_presente_nao_e_substituido(self, tokens_limpos):
        resultado = analisar_estatisticas_lexicais(
            tokens_limpos, palavra_alvo=tokens_limpos[0]
        )
        assert not resultado.alvo_substituido


@pytest.mark.corpus
class TestCorpusMachado:
    def test_titulos_cobrem_todos_os_romances(self, corpus_machado):
        assert set(obras_machado()) == set(TITULOS_MACHADO)

    def test_obra_padrao_esta_catalogada(self):
        assert titulo_da_obra(OBRA_PADRAO) == "Dom Casmurro (1899)"

    def test_obra_desconhecida_devolve_o_proprio_id(self):
        assert titulo_da_obra("romance/inexistente.txt") == "romance/inexistente.txt"

    def test_carrega_respeitando_o_limite(self, corpus_machado):
        assert len(carregar_machado(limite=500)) == 500

    def test_correcao_de_encoding_elimina_os_caracteres_de_controle(
        self, corpus_machado
    ):
        bruto = carregar_machado(limite=20000, corrigir_encoding=False)
        limpo = carregar_machado(limite=20000, corrigir_encoding=True)
        assert "\x97" in bruto
        assert "\x97" not in limpo
        assert "—" in limpo

    def test_corpus_grande_produz_similares_e_colocacoes(
        self, corpus_machado, tokens_limpos
    ):
        """A diferença que um corpus grande faz — a lição do módulo."""
        resultado = analisar_estatisticas_lexicais(
            tokens_limpos, corpus_machado=True, palavra_alvo="linguagem"
        )
        assert "Dom Casmurro" in resultado.fonte
        assert resultado.similares
        assert resultado.colocacoes
        assert resultado.riqueza_lexical < 0.5
