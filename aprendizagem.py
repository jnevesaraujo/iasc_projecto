###################################################################################
## Aprendizagem, AprendizagemSarsa, AprendizagemQLearning
###################################################################################
# Passo de aprendizagem por diferença temporal: a cada transição observada, a
# estimativa Q(s, a) é ajustada em direção ao retorno estimado J (valor alvo):
# Q(s, a) = Q(s, a) + alpha * (J - Q(s, a)) em que (J - Q) é o erro de estimativa. 
# Os dois métodos usam esta mesma atualização e só diferem na forma como calculam J, 
# o que corresponde à diferença entre aprendizagem "On-Policy" e "Off-Policy".
#
###################################################################################
# Aprendizagem (base)
# - memoria_aprendizagem: onde se guardam e consultam os valores Q(s, a).
# - alpha [0,1] (factor de aprendizagem): peso das observações novas.
#   Perto de 1 conta o mais recente; perto de 0 mantém a estimativa anterior.
# - gamma [0,1] (factor de desconto): peso das recompensas futuras.
#   Perto de 0 o agente é imediatista; perto de 1 valoriza o longo prazo.
# - aprender(): definido em cada subclasse, porque o SARSA precisa da ação
#   seguinte a' e do indicador final, e o Q-Learning não.
#
# AprendizagemSarsa  (On-Policy)
# aprender(s, a, r, s_seguinte, a_seguinte, final)
# - O retorno J usa a acção a' que foi de facto escolhida para ser executada
#   (por exemplo, com ε-greedy), e por isso pode ser uma acção de exploração:
#       final: J = r               (não há acção seguinte)
#       senão: J = r + gamma * Q(s', a')
# - A mesma política serve para executar e para aprender, pelo que Q reflete todos
#   os ganhos e perdas do comportamento real do agente. Dá políticas mais robustas
#   em relação a perdas (problemas com regiões de grandes perdas), mas, como a' pode
#   ser exploração, não há garantia de convergir para a política ótima.
#
# AprendizagemQLearning  (Off-Policy)
# - sel_accao: mecanismo de seleção de ação, usado para obter a acção sôfrega.
# aprender(s, a, r, s_seguinte)
# - Executa-se com exploração, mas o retorno J usa a acção sôfrega do estado seguinte,
#   a* = argmax Q(s', a):
#       existe a*: J = r + gamma * Q(s', a*)
#       senão (estado terminal, sem ações): J = r
# - Políticas diferentes para executar e para aprender: propaga o valor máximo, o
#   que otimiza Q e leva à política ótima (maximiza o retorno), mas sem refletir as
#   perdas das acções de exploração. Por isso arrisca mais que o SARSA.
# - Não precisa de a' nem de final.
#
###################################################################################
# Fontes:
#   MORGADO, Luis; Aprendizagem por reforço - Parte 1.pdf, ISEL 2026
#   MORGADO, Luis; Aprendizagem por reforço - Parte 3.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

class Aprendizagem:
    def __init__(self, memoria_aprendizagem, alpha, gamma):
        self.memoria_aprendizagem = memoria_aprendizagem
        self.alpha = alpha
        self.gamma = gamma
    
    def aprender(self):
        raise NotImplementedError("Método 'aprender' não implementado na classe base.")
    
class AprendizagemSarsa(Aprendizagem):
    def aprender(self, s, a, r, s_seguinte, a_seguinte, final):
        """
        1. aprender(s, a, r, s’, a’, final):
            2. if final:
            3. J = r Retorno estimado do passo final
            4. else:
            5. J = r + γQ(s’, a’)
            6. Q(s, a) = Q(s, a) + α(J – Q(s, a))
        """
        
        if final:
            J = r
        else:
            J = r + self.gamma * self.memoria_aprendizagem.Q(s_seguinte, a_seguinte)
        
        q = self.memoria_aprendizagem.Q(s, a)
        self.memoria_aprendizagem.actualizar(s, a, q + self.alpha * (J - q))

class AprendizagemQLearning(Aprendizagem):
    def __init__(self, mem_aprendizagem, sel_accao, alpha, gamma):
        super().__init__(mem_aprendizagem, alpha, gamma)
        self.sel_accao = sel_accao

    def aprender(self, s, a, r, s_seguinte):
        """
        1. aprender(s, a, r, s’):
            2. a* = sel_accao.accao_sofrega(s)                  Obter acção de maximização de Q(s,a)
            3. if a*:
                4. J = r + γQ(s’, a*) Retorno esperado
            5. else:
                6. J = r
            7. Q(s, a) = Q(s, a) + α(J – Q(s, a))
        """
        a_max = self.sel_accao.accao_sofrega(s_seguinte)
        if a_max is not None:
            J = r + self.gamma * self.memoria_aprendizagem.Q(s_seguinte, a_max)
        else:
            J = r
        self.memoria_aprendizagem.actualizar(s, a, J)