###################################################################################
## Classe Sala
###################################################################################
# Geometria de uma sala rectangular em 2D (planta). O perímetro está dividido em
# troços de parede com cerca de 1 m, numerados no sentido contrário ao dos ponteiros
# do relógio a partir do canto inferior esquerdo: parede de baixo, da direita, de
# cima e da esquerda. Cada troço pode receber um painel absorvente (ver
# ProblemaAcustica). A sala também guarda onde está a fonte sonora e os ouvintes.
#
###################################################################################
# __init__
# - largura, altura: dimensões da sala, em metros.
# - comprimento_troco: comprimento aproximado de cada troço de parede, em metros.
#   Cada parede é dividida num número inteiro de troços.
# - fonte: posição (x, y) da fonte sonora.
# - ouvintes: posições (x, y) dos pontos de escuta.
# - raio_ouvinte: raio da zona à volta de cada ouvinte onde se regista a passagem
#   dos raios, em metros.
# - n_baixo, n_direita, n_cima, n_esquerda: número de troços de cada parede.
# - trocos: tuplo com os troços, cada um como (x1, y1, x2, y2).
#
# area()
# Devolve a área da sala, em m2.
#
# perimetro()
# Devolve o perímetro da sala, em m.
###################################################################################
# Fontes:
#   MORGADO, Luis; Raciocínio automático - Parte 5.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################


class Sala:
    def __init__(self, largura, altura, comprimento_troco, fonte, ouvintes, raio_ouvinte=0.5):
        self.largura = largura
        self.altura = altura
        self.fonte = fonte
        self.ouvintes = tuple(ouvintes)
        self.raio_ouvinte = raio_ouvinte

        self.n_baixo = max(1, round(largura / comprimento_troco))
        self.n_direita = max(1, round(altura / comprimento_troco))
        self.n_cima = self.n_baixo
        self.n_esquerda = self.n_direita
        self.trocos = self._criar_trocos()

    def _criar_trocos(self):
        cantos = [(0, 0), (self.largura, 0), (self.largura, self.altura), (0, self.altura)]
        contagens = [self.n_baixo, self.n_direita, self.n_cima, self.n_esquerda]

        trocos = []
        for i in range(4):
            x1, y1 = cantos[i]
            x2, y2 = cantos[(i + 1) % 4]
            n = contagens[i]
            for k in range(n):
                trocos.append((x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n,
                               x1 + (x2 - x1) * (k + 1) / n, y1 + (y2 - y1) * (k + 1) / n))
        return tuple(trocos)

    def area(self):
        return self.largura * self.altura

    def perimetro(self):
        return 2 * (self.largura + self.altura)
