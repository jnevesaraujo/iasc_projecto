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
# Motivação do problema foi inspirada num trabalho de licenciatura da UC Comunicação 
# e Processamento de Sinais (professor André Lourenço e professor Joel Paulo) 
# que abordava o estudo da reverberação em salas com várias fontes e ouvintes, 
# e a optimização da posição das fontes para atingir um T60 desejado.
#
# Após pesquisa bibliográfica, o problema foi adaptado para a optimização da posição 
# de painéis absorventes, com base em modelos acústicos geométricos e métodos de optimização.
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
#   SAKSELA, Kai; BOTTS, Jonathan; SAVIOJA, Lauri; Optimization of absorption 
#   placement using geometrical acoustic models and least squares, JASA Express Letters 137(4), 2015
#
#   JONES, Oscar; PICINALI, Lorenzo; A preliminary study toward the automation 
#   of the placement of absorbing surfaces in different spaces, Forum Acusticum, 2023
#
#   PAULO, Joel; Som – geração e propagação, CPS – Comunicação e Processamento de Sinais,
#   Laboratório de Áudio e Acústica (LAA), ISEL-ADEETC, 2024
#
#   MORGADO, Luis; Raciocínio automático - Parte 4.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

from problemas.problema import Problema


class ProblemaAcustica(Problema):
    PENALIZACAO_PAINEL = 0.05

    def __init__(self, tracador, t60_alvo, max_paineis, alfa_parede=0.1, alfa_painel=0.8,
                 tolerancia=0.05, estado_inicial=None, rng=None):
        self.tracador = tracador
        self.sala = tracador.sala
        self.t60_alvo = t60_alvo
        self.max_paineis = max_paineis
        self.alfa_parede = alfa_parede
        self.alfa_painel = alfa_painel
        self.tolerancia = tolerancia
        self.n_trocos = len(self.sala.trocos)
        self.avaliacoes = 0
        self._cache = {}
        super().__init__(estado_inicial, rng=rng)
        if self.estado_inicial is None:
            self.estado_inicial = self.gerar_estado_inicial()

    def gerar_estado_inicial(self):
        probabilidade = self.max_paineis / self.n_trocos
        return tuple(1 if self.rng.random() < probabilidade else 0 for _ in range(self.n_trocos))

    def tempos_reverberacao(self, estado):
        if estado not in self._cache:
            self.avaliacoes += 1
            absorcoes = [self.alfa_painel if bit else self.alfa_parede for bit in estado]
            self._cache[estado] = self.tracador.tempo_reverberacao(absorcoes)
        return self._cache[estado]

    def erro_t60(self, estado):
        tempos = self.tempos_reverberacao(estado)
        return sum(abs(t - self.t60_alvo) / self.t60_alvo for t in tempos) / len(tempos)

    def avaliar(self, estado):
        excesso = max(0, sum(estado) - self.max_paineis)
        return -self.erro_t60(estado) - self.PENALIZACAO_PAINEL * excesso

    def sucessores(self, estado):
        return [estado[:i] + (1 - estado[i],) + estado[i + 1:] for i in range(self.n_trocos)]

    def solucao(self, estado):
        return self.erro_t60(estado) < self.tolerancia and sum(estado) <= self.max_paineis

    def reiniciar(self):
        self._cache = {}
        self.avaliacoes = 0

    def mostrar(self, estado, iteracao=None, T=None):
        prefixo = f"Iteração {iteracao:4d} | " if iteracao is not None else ""
        sufixo = f" | T: {T:.4f}" if T is not None else ""
        tempos = " ".join(f"{t:.2f}" for t in self.tempos_reverberacao(estado))
        print(f"{prefixo}T60: {tempos} s (alvo {self.t60_alvo:.2f}) | painéis: {sum(estado)}/{self.max_paineis}"
              f" | valor: {self.avaliar(estado):.3f}{sufixo}")

        s = self.sala
        linhas, colunas = s.n_direita + 2, s.n_baixo + 2
        grelha = [[" "] * colunas for _ in range(linhas)]
        for i, bit in enumerate(estado):
            if i < s.n_baixo:
                linha, coluna = linhas - 1, 1 + i
            elif i < s.n_baixo + s.n_direita:
                linha, coluna = s.n_direita - (i - s.n_baixo), colunas - 1
            elif i < s.n_baixo + s.n_direita + s.n_cima:
                linha, coluna = 0, s.n_baixo - (i - s.n_baixo - s.n_direita)
            else:
                linha, coluna = 1 + (i - s.n_baixo - s.n_direita - s.n_cima), 0
            grelha[linha][coluna] = "■" if bit else "·"

        x, y = s.fonte
        grelha[s.n_direita - int(y / s.altura * s.n_direita)][1 + int(x / s.largura * s.n_baixo)] = "F"
        for k, (x, y) in enumerate(s.ouvintes):
            grelha[s.n_direita - int(y / s.altura * s.n_direita)][1 + int(x / s.largura * s.n_baixo)] = str(k + 1)

        for linha in grelha:
            print(" ".join(linha))
        print()