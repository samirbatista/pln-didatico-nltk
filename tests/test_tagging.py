"""Módulo 5 — PoS tagging com Mac-Morpho.

Critério do planejamento: acurácia do UnigramTagger sobre o teste ≥ 75%.
"""

from __future__ import annotations

import pytest
from nltk.tag import DefaultTagger, UnigramTagger

from pln_didatico.tagging import (
    ETIQUETA_PADRAO,
    LIMITE_PADRAO,
    ResultadoTagging,
    _metodo_avaliacao,
    acuracia,
    carregar_sentencas_etiquetadas,
    contar_etiquetas,
    dividir_treino_teste,
    etiquetar,
    simplificar_etiqueta,
    treinar_e_testar_taggers,
    treinar_taggers,
)

# Corpus sintético: leve o bastante para os testes de lógica não pagarem
# o custo de carregar o Mac-Morpho.
CORPUS_FALSO = [
    [("o", "ART"), ("menino", "N"), ("correu", "V")],
    [("a", "ART"), ("menina", "N"), ("leu", "V")],
    [("o", "ART"), ("livro", "N"), ("novo", "ADJ")],
    [("a", "ART"), ("casa", "N"), ("velha", "ADJ")],
    [("o", "ART"), ("gato", "N"), ("dormiu", "V")],
]


class TestSimplificacaoDeEtiquetas:
    @pytest.mark.parametrize(
        "composta, simples",
        [("N|AP", "N"), ("PREP|+", "PREP"), ("V", "V"), ("ADJ|EST", "ADJ")],
    )
    def test_mantem_so_o_rotulo_principal(self, composta: str, simples: str):
        assert simplificar_etiqueta(composta) == simples

    def test_etiqueta_vazia_nao_quebra(self):
        assert simplificar_etiqueta("") == ""


class TestDivisao:
    def test_proporcao_padrao_e_oitenta_por_cento(self):
        treino, teste = dividir_treino_teste(list(range(100)))
        assert len(treino) == 80 and len(teste) == 20

    def test_proporcao_customizada(self):
        treino, teste = dividir_treino_teste(list(range(10)), proporcao=0.5)
        assert len(treino) == len(teste) == 5

    def test_nao_embaralha_e_nao_perde_nada(self):
        dados = list(range(10))
        treino, teste = dividir_treino_teste(dados)
        assert treino + teste == dados

    @pytest.mark.parametrize("proporcao", [0, 1, -0.5, 1.5])
    def test_proporcao_invalida_e_rejeitada(self, proporcao: float):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            dividir_treino_teste(CORPUS_FALSO, proporcao=proporcao)


class TestTreino:
    def test_baseline_etiqueta_tudo_com_a_mesma_classe(self):
        baseline, _ = treinar_taggers(CORPUS_FALSO)
        assert isinstance(baseline, DefaultTagger)
        assert {t for _, t in baseline.tag(["qualquer", "coisa"])} == {ETIQUETA_PADRAO}

    def test_unigrama_aprende_o_que_viu(self):
        _, unigrama = treinar_taggers(CORPUS_FALSO)
        assert isinstance(unigrama, UnigramTagger)
        assert dict(unigrama.tag(["menino"]))["menino"] == "N"

    def test_backoff_cobre_palavra_desconhecida(self):
        """Sem backoff a palavra ficaria com etiqueta None."""
        _, unigrama = treinar_taggers(CORPUS_FALSO)
        assert dict(unigrama.tag(["palavradesconhecida"]))["palavradesconhecida"] == "N"

    def test_etiqueta_padrao_customizavel(self):
        baseline, _ = treinar_taggers(CORPUS_FALSO, etiqueta_padrao="ADJ")
        assert baseline.tag(["x"]) == [("x", "ADJ")]


class TestAvaliacao:
    def test_acuracia_perfeita_no_proprio_treino(self):
        _, unigrama = treinar_taggers(CORPUS_FALSO)
        assert acuracia(unigrama, CORPUS_FALSO) == pytest.approx(1.0)

    def test_baseline_acerta_so_os_substantivos(self):
        baseline, _ = treinar_taggers(CORPUS_FALSO)
        # 5 substantivos entre 15 tokens
        assert acuracia(baseline, CORPUS_FALSO) == pytest.approx(5 / 15)

    def test_unigrama_supera_o_baseline(self):
        treino, teste = dividir_treino_teste(CORPUS_FALSO, proporcao=0.6)
        baseline, unigrama = treinar_taggers(treino)
        assert acuracia(unigrama, teste) > acuracia(baseline, teste)


class TestCompatibilidadeDeVersao:
    """O NLTK renomeou ``evaluate`` para ``accuracy`` na série 3.8."""

    def test_prefere_accuracy(self):
        class Novo:
            def accuracy(self, dados):
                return 0.9

            def evaluate(self, dados):  # pragma: sem cobertura
                raise AssertionError("deveria ter usado accuracy")

        assert acuracia(Novo(), []) == pytest.approx(0.9)

    def test_cai_para_evaluate_em_nltk_antigo(self):
        class Antigo:
            def evaluate(self, dados):
                return 0.7

        assert acuracia(Antigo(), []) == pytest.approx(0.7)

    def test_erro_claro_quando_nenhum_dos_dois_existe(self):
        class Estranho:
            pass

        with pytest.raises(AttributeError, match="accuracy"):
            _metodo_avaliacao(Estranho())


class TestUtilitarios:
    def test_contar_etiquetas_distintas(self):
        assert contar_etiquetas(CORPUS_FALSO) == 4  # ART, N, V, ADJ

    def test_contar_etiquetas_de_corpus_vazio(self):
        assert contar_etiquetas([]) == 0

    def test_etiquetar_devolve_pares(self):
        _, unigrama = treinar_taggers(CORPUS_FALSO)
        assert etiquetar(unigrama, ["o", "menino"]) == [("o", "ART"), ("menino", "N")]


class TestResultado:
    def test_ganho_absoluto_e_relativo(self):
        resultado = ResultadoTagging(80, 20, 0.20, 0.85, [], 30, True)
        assert resultado.ganho == pytest.approx(0.65)
        assert resultado.ganho_relativo == pytest.approx(4.25)

    def test_ganho_relativo_com_baseline_zerado(self):
        resultado = ResultadoTagging(80, 20, 0.0, 0.85, [], 30, True)
        assert resultado.ganho_relativo == 0.0


@pytest.mark.corpus
class TestMacMorpho:
    def test_carrega_a_quantidade_pedida(self, corpus_macmorpho):
        assert len(carregar_sentencas_etiquetadas(50)) == 50

    def test_simplificacao_reduz_o_numero_de_classes(self, corpus_macmorpho):
        cruas = carregar_sentencas_etiquetadas(2000, simplificar=False)
        simples = carregar_sentencas_etiquetadas(2000, simplificar=True)
        assert contar_etiquetas(simples) < contar_etiquetas(cruas)

    def test_tags_cruas_preservam_o_pipe(self, corpus_macmorpho):
        cruas = carregar_sentencas_etiquetadas(2000, simplificar=False)
        assert any("|" in t for s in cruas for _, t in s)

    def test_tags_simplificadas_nao_tem_pipe(self, corpus_macmorpho):
        simples = carregar_sentencas_etiquetadas(2000, simplificar=True)
        assert not any("|" in t for s in simples for _, t in s)

    def test_acuracia_atinge_o_criterio_do_planejamento(self, corpus_macmorpho):
        """Critério explícito: UnigramTagger ≥ 75% sobre o teste."""
        relatorio, _ = treinar_e_testar_taggers(LIMITE_PADRAO)
        assert relatorio.acuracia_unigrama >= 0.75
        assert relatorio.acuracia_unigrama > relatorio.acuracia_baseline

    def test_divisao_oitenta_vinte(self, corpus_macmorpho):
        relatorio, _ = treinar_e_testar_taggers(1000)
        assert relatorio.sentencas_treino == 800
        assert relatorio.sentencas_teste == 200

    def test_devolve_o_tagger_para_o_modulo_seguinte(self, corpus_macmorpho):
        _, tagger = treinar_e_testar_taggers(500)
        assert isinstance(tagger, UnigramTagger)

    def test_etiqueta_a_sentenca_de_exemplo(self, corpus_macmorpho):
        relatorio, _ = treinar_e_testar_taggers(
            LIMITE_PADRAO, tokens_exemplo=["O", "menino", "leu", "o", "livro", "novo"]
        )
        assert dict(relatorio.exemplo) == {
            "O": "ART",
            "menino": "N",
            "leu": "V",
            "o": "ART",
            "livro": "N",
            "novo": "ADJ",
        }

    def test_limite_padrao_cobre_as_palavras_da_sentenca_de_exemplo(
        self, corpus_macmorpho
    ):
        """Regressão: com amostra pequena, 'leu' cai no backoff e vira N."""
        treino, _ = dividir_treino_teste(carregar_sentencas_etiquetadas(LIMITE_PADRAO))
        vocabulario = {p.lower() for s in treino for p, _ in s}
        assert {"leu", "menino", "livro", "novo"} <= vocabulario

    def test_sem_tokens_de_exemplo_a_lista_fica_vazia(self, corpus_macmorpho):
        relatorio, _ = treinar_e_testar_taggers(500)
        assert relatorio.exemplo == []
