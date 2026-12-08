###################################################################################
## Classe ProblemaAcustica
###################################################################################
# Tratamento acústico de uma sala: escolher em que troços de parede se colocam
# painéis absorventes para que o tempo de reverberação (T60) nos pontos de escuta
# fique perto de um valor-alvo, sem passar o orçamento de painéis.
# Herda de Problema e redefine o que é específico deste problema.
#
# Estado: tuplo de bits, um por troço de parede (pela ordem de Sala.trocos), em que
# 1 significa painel absorvente e 0 parede nua. É imutável, por isso serve de chave
# da cache de avaliações.
#
###################################################################################
# __init__
# - tracador: TracadorRaios, que traz a Sala (geometria, fonte e ouvintes).
# - t60_alvo: tempo de reverberação desejado, em segundos.
# - max_paineis: orçamento, número máximo de painéis.
# - alfa_parede, alfa_painel: coeficientes de absorção da parede nua e do painel.
# - tolerancia: erro relativo do T60 abaixo do qual o estado conta como solução.
# - estado_inicial: configuração de partida; se não for dada, é aleatória.
# - rng: gerador de números aleatórios, para o estado inicial ser repetível.
# - avaliacoes: número de simulações realmente feitas (as repetidas vêm da cache).
#
# gerar_estado_inicial()
# Devolve uma configuração aleatória, em que cada troço tem painel com probabilidade
# max_paineis / número de troços.
#
# tempos_reverberacao(estado)
# Devolve o T60 em cada ouvinte, em segundos. Cada estado só é simulado uma vez.
#
# erro_t60(estado)
# Erro relativo médio do T60 em relação ao alvo, tendo em conta todos os ouvintes.
# Com vários ouvintes, penaliza que o som não seja uniforme pela sala.
#
# avaliar(estado)
# Devolve -erro_t60 menos uma penalização por cada painel acima do orçamento
# (PENALIZACAO_PAINEL). Quanto menor o erro, maior o valor.
#
# sucessores(estado)
# Todos os estados obtidos trocando um bit, ou seja, um painel que aparece ou
# desaparece. São tantos como os troços de parede.
#
# solucao(estado)
# Verdadeiro se o erro do T60 for menor que a tolerância e o orçamento for cumprido.
#
# reiniciar()
# Limpa a cache e o contador de avaliações (para comparar procuras em separado).
#
# mostrar(estado, iteracao=None, T=None)
# Escreve o T60 de cada ouvinte, o número de painéis e a planta da sala, com ■ nos
# troços com painel, F na fonte e 1, 2, ... nos ouvintes.
###################################################################################
# Fontes:
#   SAKSELA, Kai; BOTTS, Jonathan; SAVIOJA, Lauri; Optimization of absorption placement using geometrical acoustic models and least squares, JASA Express Letters 137(4), 2015
#   JONES, Oscar; PICINALI, Lorenzo; A preliminary study toward the automation of the placement of absorbing surfaces in different spaces, Forum Acusticum, 2023
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

from problemas.problema import Problema


class ProblemaAcustica(Problema):
    PENALIZACAO_PAINEL = 0.05

    def __init__(self, tracador, t60_alvo, max_paineis, alfa_parede=0.1, alfa_painel=0.8,  tolerancia=0.05, estado_inicial=None, rng=None):
        super().__init__(estado_inicial=estado_inicial, rng=rng)
        self.tracador = tracador
        self.t60_alvo = t60_alvo
        self.max_paineis = max_paineis
        self.alfa_parede = alfa_parede
        self.alfa_painel = alfa_painel
        self.tolerancia = tolerancia
        self.avaliacoes = 0
        self._cache_tempos = {}