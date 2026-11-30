"""
Agent3 - Busca Inteligente com RAG (Retrieval-Augmented Generation).

O usuário faz uma pergunta em linguagem natural sobre os lançamentos do banco e o
agente executa as três etapas do RAG:

    1. Retrieval    -> recupera os lançamentos relevantes no banco de dados
    2. Augmentation -> injeta esses dados no prompt (contexto + pergunta)
    3. Generation   -> o Gemini gera a resposta fundamentada apenas nesses dados

Dois modos de recuperação:
    - "simples":    busca por texto, com recência como alternativa e limite de 20 registros.
    - "embeddings": busca semântica no índice disponível, complementada pela busca textual em todos os lançamentos. A atualização do índice ocorre em segundo plano.
"""

import hashlib
import json
import logging
import math
import os
import re
import time
import unicodedata
from calendar import monthrange
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, selectinload
from sqlalchemy.orm.exc import StaleDataError

from database import SessionLocal
from models import Classificacao, MovimentoContas, MovimentoHasClassificacao, Parcela, Pessoa, RagEmbedding
from servico_persistencia import normalizar_numero_nf

load_dotenv()
logger = logging.getLogger(__name__)

MODOS = ("simples", "embeddings")
MODELOS_GERACAO = ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
MODELO_EMBEDDING = "gemini-embedding-001"
DIMENSAO_EMBEDDING = 768
LIMITE_REGISTROS = 20   # RAG simples: limita o contexto para manter o desempenho
# RAG com embeddings: quantidade de lançamentos enviados ao modelo.
# Entram todos os que estiverem a até MARGEM_SIMILARIDADE do mais parecido, com no mínimo
# MIN_K e no máximo MAX_K. Assim, perguntas com muitos lançamentos do mesmo assunto não ficam cortadas.
MIN_K = 10
MAX_K = 30
MARGEM_SIMILARIDADE = 0.03
LOTE_EMBEDDING = 50     # textos enviados por chamada à API de embeddings
LIMITE_LINHAS_PARCELAS = 40  # parcelas listadas por grupo; o subtotal sempre soma todas
LIMITE_PESSOAS = 15     # fornecedores/clientes listados nos totais por pessoa

# Falhas passageiras do Gemini (limite de uso, sobrecarga): tenta de novo com espera crescente
CODIGOS_TEMPORARIOS = {408, 429, 500, 502, 503, 504}
TENTATIVAS_GEMINI = 3
ESPERA_INICIAL = 2.0    # segundos (2s, 4s...)
TIMEOUT_GEMINI_MS = 12_000
PRAZO_CONSULTA_S = 35
TRAVA_INDICE_PG = 24681357  # pg_advisory_xact_lock: um worker por vez atualiza o índice


class ErroConsultaRAG(RuntimeError):
    """Falha operacional associada a uma etapa da consulta."""

    def __init__(self, mensagem: str, status_http: int = 500):
        super().__init__(mensagem)
        self.status_http = status_http


def _chave_invalida(erro: Exception) -> bool:
    if not isinstance(erro, genai_errors.APIError):
        return False
    return erro.code == 401 or (
        erro.code in (400, 403)
        and ("API_KEY_INVALID" in str(erro) or "api key not valid" in (erro.message or "").lower())
    )


def _erro_temporario(erro: Exception) -> bool:
    if isinstance(erro, genai_errors.APIError):
        return erro.code in CODIGOS_TEMPORARIOS
    return isinstance(erro, (TimeoutError, ConnectionError, httpx.TransportError))


def _classificar_erro_gemini(erro: Exception, etapa: str) -> ErroConsultaRAG:
    if _chave_invalida(erro):
        return ErroConsultaRAG("Chave do Gemini inválida. Confira a GEMINI_API_KEY informada.", 400)
    if isinstance(erro, (TimeoutError, httpx.TimeoutException)) or (
        isinstance(erro, genai_errors.APIError) and erro.code in (408, 504)
    ):
        return ErroConsultaRAG(f"{etapa} O Gemini excedeu o tempo de resposta. Tente novamente.", 504)
    if isinstance(erro, genai_errors.APIError):
        if erro.code == 429:
            return ErroConsultaRAG(f"{etapa} O Gemini atingiu o limite de uso. Aguarde e tente novamente.", 503)
        if erro.code == 400:
            return ErroConsultaRAG(f"{etapa} O Gemini rejeitou os parâmetros da solicitação.", 502)
        if erro.code in (403, 404):
            return ErroConsultaRAG(f"{etapa} O modelo do Gemini está indisponível para a chave usada.", 502)
    if _erro_temporario(erro):
        return ErroConsultaRAG(f"{etapa} O Gemini está temporariamente indisponível. Tente novamente.", 503)
    return ErroConsultaRAG(etapa)


def _com_retentativa(chamada, tentativas: int = TENTATIVAS_GEMINI, prazo=None):
    """Executa a chamada ao Gemini repetindo em falhas passageiras (429/5xx/timeout)."""
    for tentativa in range(tentativas):
        restante = TIMEOUT_GEMINI_MS if prazo is None else int((prazo - time.monotonic()) * 1000)
        if restante <= 0:
            raise TimeoutError("Prazo da consulta RAG esgotado.")
        try:
            return chamada(min(restante, TIMEOUT_GEMINI_MS))
        except Exception as erro:
            if tentativa == tentativas - 1 or not _erro_temporario(erro):
                raise
            espera = ESPERA_INICIAL * (2 ** tentativa)
            if prazo is not None and time.monotonic() + espera >= prazo:
                raise
            time.sleep(espera)


def _termos(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(letra for letra in texto if not unicodedata.combining(letra))
    return set(re.findall(r"[a-z0-9]+", texto))


PALAVRAS_BUSCA = frozenset(
    "qual quais quanto quantos quantas custou gastei foram foi notas nota fiscal inclui incluem "
    "com em no na para pelo pela sobre este esta das dos uma uns por fornecedor cliente vendas compras "
    "total valor tem teve tenho liste mostrar todos todas lancamentos".split()
)
PADRAO_NF = re.compile(r"\b(?:nf(?:-e)?|nota\s+fiscal)\s*(?:n[º°o.]\s*)?[:#]?\s*(\d+(?:[.-]\d+)*)", re.I)
PADRAO_TOTAL_NF = re.compile(
    rf"(?:qual\s+(?:é\s+)?o\s+)?(?:valor(?:\s+total)?|total)\s+d[ae]\s+(?:{PADRAO_NF.pattern})",
    re.I,
)
MESES = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split()
LISTA_PRODUTO = re.compile(
    r"quais (?:s[aã]o as )?notas(?: fiscais)? (?:incluem|cont[eê]m|mencionam|t[eê]m|possuem|com|de) (.+)", re.I)
PRECO_ITEM = re.compile(rf"quanto custou (?:apenas )?(?:o |a )?(.+?) da (?:{PADRAO_NF.pattern})", re.I)
FERTILIZANTES = {"adubo", "adubos", "fertilizante", "fertilizantes", "npk", "ureia"}


# Perguntas de total com variações de escrita: "quanto gastei com X em fevereiro/2026",
# "quanto recebi com arrendamento no mês de abril de 2026", "quanto gastei em 2026",
# "quanto vendi de soja". O total é sempre calculado no banco sobre TODAS as notas do filtro.
_MES_RE = "|".join(MESES + ["marco"]) + r"|jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez"
PERIODO_FINAL = re.compile(
    r"\s+(?:em|no\s+m[eê]s\s+de|no\s+ano\s+de|durante|de)\s+(?:"
    rf"(?P<mes>{_MES_RE})(?:\s*(?:de|/|-)\s*|\s+)?(?P<ano>[12]\d{{3}})?"
    r"|(?P<mes_num>0?[1-9]|1[0-2])\s*/\s*(?P<ano_num>[12]\d{3})"
    r"|(?P<ano_so>[12]\d{3}))$",
    re.I,
)
VERBO_TOTAL = re.compile(
    r"quanto\s+(?:eu\s+)?(?:j[aá]\s+)?(?P<verbo>gastei|comprei|paguei|vendi|recebi|faturei|ganhei)"
    r"(?:\s+(?:com|de|em|no|na|nos|nas|pel[oa]s?|por|para)\s+(?P<produto>.+))?",
    re.I,
)
VERBOS_RECEITA = {"vendi", "recebi", "faturei", "ganhei"}
AGRUPAMENTOS = {"fornecedor", "fornecedores", "cliente", "clientes", "categoria", "categorias",
                "classificacao", "classificacoes", "mes", "meses", "tipo", "tipos", "cada"}


def _mes_numero(nome):
    nome = _termos(nome).pop() if _termos(nome) else ""
    for indice, mes in enumerate(MESES):
        mes_sem_acento = "".join(c for c in unicodedata.normalize("NFKD", mes) if not unicodedata.combining(c))
        if nome == mes_sem_acento or (len(nome) == 3 and mes_sem_acento.startswith(nome)):
            return indice + 1
    return None


def _periodo_final(texto, hoje):
    """Período no fim da pergunta: (início, fim, rótulo, escala, posição) ou None."""
    inicio = fim = None
    rotulo = escala = None
    periodo = PERIODO_FINAL.search(texto)
    if periodo:
        if periodo["ano_so"]:
            ano = int(periodo["ano_so"])
            inicio, fim, rotulo, escala = date(ano, 1, 1), date(ano, 12, 31), f"em {ano}", "ano"
        else:
            mes = int(periodo["mes_num"]) if periodo["mes_num"] else _mes_numero(periodo["mes"])
            ano = int(periodo["ano_num"] or periodo["ano"] or hoje.year)
            if mes:
                inicio = date(ano, mes, 1)
                fim = inicio.replace(day=monthrange(ano, mes)[1])
                rotulo, escala = f"em {MESES[mes - 1]} de {ano}", "mês"
        if inicio:
            return inicio, fim, rotulo, escala, periodo.start()
    return None


def interpretar_pergunta_total(consulta, hoje=None):
    """Extrai tipo (Despesa/Receita), produto e período de uma pergunta de total; None se não for uma."""
    hoje = hoje or date.today()
    texto = consulta.strip()
    inicio = fim = rotulo = escala = None
    periodo = _periodo_final(texto, hoje)
    if periodo:
        inicio, fim, rotulo, escala, posicao = periodo
        texto = texto[:posicao]
    verbo = VERBO_TOTAL.fullmatch(texto)
    if not verbo:
        return None
    produto = (verbo["produto"] or "").strip() or None
    if produto and _termos(produto) & AGRUPAMENTOS:
        return None  # "por fornecedor", "por categoria"...: o Gemini responde com os totais agrupados do contexto
    if produto and not (_termos(produto) - PALAVRAS_BUSCA - {"o", "a", "os", "as", "de", "do", "da"}):
        produto = None
    tipo = "Receita" if verbo["verbo"].lower() in VERBOS_RECEITA else "Despesa"
    return {"tipo": tipo, "produto": produto, "inicio": inicio, "fim": fim, "periodo": rotulo, "escala": escala}


PERGUNTA_PARCELAS = re.compile(
    r"(?=.*\b(?P<situacao>vencidas?|atrasad[ao]s?|em\s+aberto|abertas?|a\s+vencer|vencendo|vencem|vence|pendentes?)\b)"
    r"(?=.*\b(?:contas?|parcelas?|notas?|pagamentos?|recebimentos?|duplicatas?|boletos?)\b).*",
    re.I,
)


def interpretar_pergunta_parcelas(consulta, hoje=None):
    """Perguntas sobre parcelas vencidas / em aberto / a vencer, de contas a pagar ou a receber."""
    m = PERGUNTA_PARCELAS.fullmatch(consulta.strip())
    if not m:
        return None
    situacao = m["situacao"].lower()
    periodo = _periodo_final(consulta.strip(), hoje or date.today())
    if periodo:
        situacao = "em aberto"  # com período, filtra pelo vencimento dentro dele
    elif situacao in ("vencida", "vencidas") or situacao.startswith("atras"):
        situacao = "vencidas"
    elif situacao.startswith(("a venc", "vencendo", "vencem", "vence")):
        situacao = "a vencer"
    else:
        situacao = "em aberto"
    termos = _termos(consulta)
    tipo = None
    if termos & {"receber", "recebimento", "recebimentos", "clientes", "cliente", "vendas"}:
        tipo = "Receita"
    elif termos & {"pagar", "pagamento", "pagamentos", "fornecedores", "fornecedor", "compras"}:
        tipo = "Despesa"
    return {"situacao": situacao, "tipo": tipo,
            "inicio": periodo[0] if periodo else None, "fim": periodo[1] if periodo else None,
            "periodo": periodo[2] if periodo else None}


def _menciona_produto(descricao, produto):
    termos = _termos(produto) - {"o", "a", "os", "as", "de", "do", "da", "para"}
    palavras = _termos(descricao or "")
    if termos in ({"adubo"}, {"adubos"}, {"fertilizante"}, {"fertilizantes"}):
        return bool(palavras & FERTILIZANTES)
    return bool(termos) and termos <= palavras


SYSTEM_INSTRUCTION = """Você é um assistente de gestão financeira de uma propriedade rural.
Responda em português do Brasil, usando SOMENTE os dados fornecidos no contexto.
Regras:
- Não invente valores, datas, pessoas ou lançamentos que não estejam nos dados.
- Se os dados não forem suficientes para responder, diga isso claramente e explique o que falta.
- Considere erros de digitação evidentes quando a descrição do produto confirmar a interpretação.
  Se uma nota contém o produto procurado, cite a compra mesmo que falte o preço individual.
  Em notas com vários produtos, identifique o valor da nota inteira e só atribua um valor ao item
  quando houver um preço específico nos dados.
- Cite os lançamentos usados pelo número (ex.: Lançamento #12, NF 000.084.682).
- Valores em reais (R$ 1.234,56) e datas no formato dd/mm/aaaa.
- Use os subtotais e totais já calculados no contexto em vez de refazer as contas.
- Considere só os lançamentos que respondem à pergunta; se somar apenas parte deles, mostre o cálculo resumido.
- Para totais por categoria (classificação) ou por fornecedor/cliente, use as seções "Totais por categoria" e
  "Totais por fornecedor/cliente": elas somam TODOS os lançamentos ativos do banco, enquanto a lista de
  lançamentos pode trazer só uma parte deles. Se usar esses totais, diga que eles abrangem todo o banco.

Formato da resposta:
1. Comece com uma frase curta respondendo diretamente à pergunta.
2. Quando a pergunta pedir apenas números de notas ou nomes de produtos, liste os dados solicitados e suas fontes.
3. Em um resumo financeiro, agrupe os lançamentos relevantes em compras e vendas e informe os subtotais solicitados.
4. Informe parcelas, saldos e vencimentos somente quando solicitados. Para a situação de cada parcela,
   reproduza a situação registrada no contexto.
- Não use tabelas nem títulos com "#"."""


def _moeda(valor) -> str:
    texto = f"{float(valor or 0):,.2f}"
    return "R$ " + texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _data(valor) -> str:
    return valor.strftime("%d/%m/%Y") if valor else "não informada"


def _nome_pessoa(pessoa) -> str:
    if not pessoa:
        return "não informado"
    if pessoa.nome_fantasia and pessoa.nome_fantasia != pessoa.razao_social:
        return f"{pessoa.razao_social} ({pessoa.nome_fantasia})"
    return pessoa.razao_social


def _cosseno(a: List[float], b: List[float]) -> float:
    produto = sum(x * y for x, y in zip(a, b))
    norma = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return produto / norma if norma else 0.0


def _ler_vetor(embedding):
    try:
        vetor = json.loads(embedding.vetor)
    except (TypeError, ValueError):
        return None
    return vetor if isinstance(vetor, list) and len(vetor) == DIMENSAO_EMBEDDING and all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in vetor
    ) else None


class Agent3:
    """Motor do RAG: recupera dados do banco, aumenta o prompt e gera a resposta com o Gemini."""

    def __init__(self, api_key: Optional[str] = None, db_session: Optional[Session] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.db_session = db_session

    def _get_session(self) -> Session:
        return self.db_session or SessionLocal()

    # ------------------------------------------------------------------
    # Fluxo principal
    # ------------------------------------------------------------------
    def run_query(self, query: str, modo: str = "simples") -> Dict[str, Any]:
        """Executa o ciclo completo do RAG e devolve a resposta com as fontes consultadas."""
        query = (query or "").strip()
        # O ponto de interrogação terminal é opcional para a busca e para a geração.
        consulta = query.rstrip("?").rstrip()
        if not consulta:
            raise ValueError("Digite uma pergunta sobre os lançamentos.")
        if modo not in MODOS:
            raise ValueError(f"Modo de busca inválido: {modo}. Use 'simples' ou 'embeddings'.")
        consulta = re.sub(r"\badudo(s?)\b", r"adubo\1", consulta, flags=re.I)
        mensal = interpretar_pergunta_total(consulta)
        lista = None if mensal else LISTA_PRODUTO.fullmatch(consulta)
        parcelas = None if (mensal or lista) else interpretar_pergunta_parcelas(consulta)
        preco = PRECO_ITEM.fullmatch(consulta)
        total_nf = PADRAO_TOTAL_NF.fullmatch(consulta)
        if not self.client and not any((mensal, lista, preco, total_nf, parcelas)):
            raise ValueError("Chave GEMINI_API_KEY não configurada no ambiente ou na tela.")

        session = self._get_session()
        inicio = time.monotonic()
        prazo = inicio + PRAZO_CONSULTA_S
        etapa = "consulta de lançamentos no banco"
        try:
            if (mensal or lista or parcelas) and session.query(MovimentoContas.id_movimento_contas).filter(
                    MovimentoContas.status == "ativo").first() is None:
                return self._resultado(query, modo, "Não há lançamentos ativos no banco de dados para responder a essa pergunta.",
                                       None, [], None)
            if mensal or lista:
                return self._consultar_produto(query, modo, session, mensal, lista)
            if parcelas:
                return self._consultar_parcelas(query, modo, session, parcelas)
            info_indice = None
            numeros = {normalizar_numero_nf(nf) for nf in PADRAO_NF.findall(consulta)} - {""}
            if numeros or total_nf or preco:
                coluna = MovimentoContas.numero_nota_fiscal
                if session.get_bind().dialect.name == "postgresql":
                    numero_sql = func.ltrim(func.regexp_replace(coluna, "[^0-9]", "", "g"), "0")
                else:
                    numero_sql = func.numero_nf_normalizado(coluna)
                movimentos = self._consulta_ativos(session).filter(numero_sql.in_(numeros)).all()
                registros = [{"movimento": m, "texto": self._texto_movimento(m)} for m in movimentos]
            elif modo == "embeddings":
                etapa = "recuperação por embeddings"
                registros, info_indice = self._retrieve_data_embeddings(consulta, session, prazo)
            else:
                registros = self._retrieve_data(consulta, session)

            if not registros:
                mensagem = ("Nenhuma nota fiscal ativa foi encontrada com o número informado." if numeros or total_nf or preco else
                            "Não há lançamentos ativos no banco de dados para responder a essa pergunta.")
                return self._resultado(query, modo, mensagem,
                                       None, [], info_indice)

            if preco:
                linhas = []
                for m in movimentos:
                    itens = [item for item in m.itens if _menciona_produto(item.descricao, preco[1])]
                    prefixo = f"NF {m.numero_nota_fiscal} (lançamento #{m.id_movimento_contas})"
                    if itens:
                        linhas.extend(f"{prefixo} — {self._texto_item(item)}" for item in itens)
                    else:
                        linhas.append(f"{prefixo}: o preço individual de {preco[1]} não está disponível. "
                                      f"Valor da nota inteira: {_moeda(m.valor_total)}.")
                resultado = self._resultado(query, modo, "\n".join(linhas), None, registros, None)
                resultado["busca"] = "nota fiscal"
                return resultado
            if total_nf:
                valores = [
                    f"- NF {m.numero_nota_fiscal}, lançamento #{m.id_movimento_contas} "
                    f"({_nome_pessoa(m.emitente)}): {_moeda(m.valor_total)}."
                    for m in (r["movimento"] for r in registros)
                ]
                resultado = self._resultado(query, modo, "Valor total da nota:\n\n" + "\n".join(valores),
                                             None, registros, info_indice)
                resultado["busca"] = "nota fiscal"
                return resultado

            busca = "nota fiscal" if numeros else (
                "semântica e textual" if any("similaridade" in r for r in registros) else "textual"
            )
            logger.info("RAG recuperação modo=%s busca=%s fontes=%s tempo_ms=%d",
                        modo, busca, len(registros), (time.monotonic() - inicio) * 1000)
            etapa = "montagem do contexto"
            contexto = self._montar_contexto(registros, busca, session)
            resultado = self._resultado(query, modo, "", None, registros, info_indice)
            resultado["busca"] = busca
            if not self.db_session:
                session.close()
            etapa = "geração da resposta pelo Gemini"
            resposta, modelo = self._generate_response(consulta, contexto, prazo)
            resultado.update(resposta=resposta, modelo=modelo)
            return resultado
        except ErroConsultaRAG:
            raise
        except Exception as erro:
            raise _classificar_erro_gemini(erro, f"Falha na etapa de {etapa}.") from erro
        finally:
            logger.info("RAG concluído modo=%s etapa=%s tempo_ms=%d",
                        modo, etapa, (time.monotonic() - inicio) * 1000)
            if not self.db_session:
                session.close()

    @staticmethod
    def _texto_item(item):
        detalhes = [item.descricao]
        if item.quantidade is not None:
            detalhes.append(f"quantidade {item.quantidade:f}")
        if item.valor_unitario is not None:
            detalhes.append("valor unitário R$ " + format(item.valor_unitario.normalize(), "f").replace(".", ","))
        detalhes.append("total do item " + (_moeda(item.valor_total) if item.valor_total is not None else "indisponível"))
        return ", ".join(detalhes)

    def _consultar_produto(self, query, modo, session, mensal, lista):
        movimentos = self._consulta_ativos(session)
        if mensal:
            tipo, produto = mensal["tipo"], mensal["produto"]
            movimentos = movimentos.filter(MovimentoContas.tipo == tipo)
            if mensal["inicio"]:
                movimentos = movimentos.filter(MovimentoContas.data_emissao.between(mensal["inicio"], mensal["fim"]))
            escopo = f"{'Compras' if tipo == 'Despesa' else 'Vendas'} emitidas {mensal['periodo'] or 'em todo o período'}"
        else:
            produto = lista[1]
            escopo = "Notas ativas"
        notas = []
        totais_itens = []
        detalhamento_completo = True
        for m in movimentos.order_by(MovimentoContas.data_emissao, MovimentoContas.id_movimento_contas):
            if produto is None:  # total do período sem filtro de produto
                notas.append(m)
                detalhamento_completo = False
                continue
            itens = [i for i in m.itens if _menciona_produto(i.descricao, produto)]
            descricoes = [d for d in (m.descricao_produtos or "").splitlines() if _menciona_produto(d, produto)]
            if not itens and not descricoes:
                continue
            notas.append(m)
            if (not itens or any(i.valor_total is None for i in itens)
                    or set(descricoes) - {i.descricao for i in itens}):
                detalhamento_completo = False
            else:
                totais_itens.extend(i.valor_total for i in itens)
        linhas = [f"{escopo}{f' com {produto}' if produto else ''}: {len(notas)} nota(s)."]
        linhas.extend(f"- NF {m.numero_nota_fiscal or 'sem número'} (lançamento #{m.id_movimento_contas}), "
                      f"{_nome_pessoa(m.emitente)}, {_data(m.data_emissao)}, {_moeda(m.valor_total)}." for m in notas)
        if mensal and notas:
            linhas.append(f"Total das notas inteiras: {_moeda(sum(m.valor_total for m in notas))}.")
            if produto and detalhamento_completo:
                linhas.append(f"Total dos itens correspondentes: {_moeda(sum(totais_itens))}.")
            elif produto:
                linhas.append("O valor exclusivo do produto não está disponível para todos os itens: "
                              "o total acima soma as notas inteiras que contêm o produto.")
        resultado = self._resultado(query, modo, "\n".join(linhas), None, [{"movimento": m} for m in notas], None)
        if mensal:
            periodo = f"{mensal['escala']} de emissão" if mensal["escala"] else "todo o período"
            resultado["busca"] = f"produto e {periodo}" if produto else periodo
        else:
            resultado["busca"] = "produto"
        return resultado

    def _consultar_parcelas(self, query, modo, session, filtro):
        """Lista TODAS as parcelas abertas do filtro (vencidas, a vencer ou em aberto) e soma os saldos."""
        hoje = date.today()
        consulta = (
            session.query(Parcela, MovimentoContas)
            .join(MovimentoContas, MovimentoContas.id_movimento_contas == Parcela.id_movimento_contas)
            .options(selectinload(MovimentoContas.emitente))
            .filter(MovimentoContas.status == "ativo", Parcela.status == "aberta", Parcela.valor_saldo > 0)
        )
        if filtro["tipo"]:
            consulta = consulta.filter(MovimentoContas.tipo == filtro["tipo"])
        if filtro["situacao"] == "vencidas":
            consulta = consulta.filter(Parcela.data_vencimento < hoje)
        elif filtro["situacao"] == "a vencer":
            consulta = consulta.filter(Parcela.data_vencimento >= hoje)
        if filtro["inicio"]:
            consulta = consulta.filter(Parcela.data_vencimento.between(filtro["inicio"], filtro["fim"]))
        linhas_db = consulta.order_by(Parcela.data_vencimento, Parcela.id_parcela).all()

        rotulo_tipo = {"Despesa": "a pagar", "Receita": "a receber", None: "a pagar e a receber"}[filtro["tipo"]]
        quando = f"com vencimento {filtro['periodo']}" if filtro["periodo"] else f"até {_data(hoje)}"
        linhas = [f"Parcelas {filtro['situacao']} (contas {rotulo_tipo}), {quando}: {len(linhas_db)} parcela(s)."]
        for tipo, titulo in (("Despesa", "Contas a pagar"), ("Receita", "Contas a receber")):
            grupo = [(p, m) for p, m in linhas_db if m.tipo == tipo]
            if not grupo:
                continue
            linhas.append(f"{titulo}:")
            linhas.extend(
                f"- NF {m.numero_nota_fiscal or 'sem número'} (lançamento #{m.id_movimento_contas}), "
                f"{_nome_pessoa(m.emitente)}, parcela {p.identificacao}, vencimento {_data(p.data_vencimento)}, "
                f"saldo {_moeda(p.valor_saldo)}."
                for p, m in grupo[:LIMITE_LINHAS_PARCELAS]
            )
            if len(grupo) > LIMITE_LINHAS_PARCELAS:
                linhas.append(f"- ... e mais {len(grupo) - LIMITE_LINHAS_PARCELAS} parcela(s), incluídas no subtotal.")
            linhas.append(f"Subtotal {titulo.lower()}: {_moeda(sum(p.valor_saldo for p, _ in grupo))}.")
        movimentos = list({m.id_movimento_contas: m for _, m in linhas_db}.values())
        resultado = self._resultado(query, modo, "\n".join(linhas), None, [{"movimento": m} for m in movimentos], None)
        resultado["busca"] = f"parcelas {filtro['situacao']}" + (" por vencimento" if filtro["periodo"] else "")
        return resultado

    @staticmethod
    def _resultado(query, modo, resposta, modelo, registros, info_indice) -> Dict[str, Any]:
        fontes = []
        for r in registros:
            m = r["movimento"]
            fonte = {
                "id_movimento_contas": m.id_movimento_contas,
                "tipo": m.tipo,
                "numero_nota_fiscal": m.numero_nota_fiscal,
                "data_emissao": str(m.data_emissao) if m.data_emissao else None,
                "valor_total": float(m.valor_total or 0),
                "emitente": _nome_pessoa(m.emitente),
            }
            if "similaridade" in r:
                fonte["similaridade"] = round(r["similaridade"], 4)
            fontes.append(fonte)
        resultado = {"pergunta": query, "modo": modo, "resposta": resposta, "modelo": modelo, "fontes": fontes}
        if info_indice is not None:
            resultado["indice"] = info_indice
        return resultado

    # ------------------------------------------------------------------
    # 1. Retrieval
    # ------------------------------------------------------------------
    @staticmethod
    def _consulta_ativos(session: Session):
        return (
            session.query(MovimentoContas)
            .options(
                selectinload(MovimentoContas.itens),
                selectinload(MovimentoContas.emitente),
                selectinload(MovimentoContas.destinatario),
                selectinload(MovimentoContas.parcelas),
                selectinload(MovimentoContas.classificacoes_associadas).selectinload(MovimentoHasClassificacao.classificacao),
            )
            .filter(MovimentoContas.status == "ativo")
        )

    def _retrieve_data(self, query: str, session: Session) -> List[Dict[str, Any]]:
        """Prioriza correspondências textuais e usa as notas recentes para consultas gerais."""
        movimentos = (
            self._consulta_ativos(session)
            .order_by(MovimentoContas.data_emissao.desc(), MovimentoContas.id_movimento_contas.desc())
            .all()
        )
        return self._registros_textuais(query, movimentos)

    def _registros_textuais(self, query, movimentos):
        encontrados = self._correspondencias_textuais(query, movimentos)
        return [{"movimento": m, "texto": self._texto_movimento(m)}
                for m in (encontrados or movimentos)[:LIMITE_REGISTROS]]

    @staticmethod
    def _correspondencias_textuais(query, movimentos):
        termos = {termo for termo in _termos(query) - PALAVRAS_BUSCA if len(termo) > 2}
        ranking = []
        for mov in movimentos:
            campos = f"{mov.descricao_produtos or ''} {_nome_pessoa(mov.emitente)} {_nome_pessoa(mov.destinatario)}"
            pontos = len(termos & _termos(campos))
            if pontos:
                ranking.append((pontos, mov))
        return [mov for _, mov in sorted(ranking, key=lambda item: item[0], reverse=True)]

    def _retrieve_data_embeddings(self, query: str, session: Session, prazo) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """RAG com embeddings: compara o vetor da pergunta com o índice vetorial dos lançamentos."""
        movimentos, existentes, textos, _, pendentes, removidos = self._estado_indice(session)
        ids_pendentes = {m.id_movimento_contas for m in pendentes}
        indice = []
        for m in movimentos:
            mid = m.id_movimento_contas
            if mid not in ids_pendentes:
                indice.append((m, textos[mid], _ler_vetor(existentes[mid])))
        info = {"total_indexados": len(indice), "atualizados_agora": 0, "removidos_agora": 0,
                "pendentes": len(ids_pendentes) + len(removidos)}
        if not indice:
            return self._registros_textuais(query, movimentos), info

        try:
            # Reserva tempo para a geração, inclusive quando a busca precisar recorrer ao texto.
            vetor_pergunta = self._embed([query], "RETRIEVAL_QUERY", min(prazo, time.monotonic() + TIMEOUT_GEMINI_MS / 1000))[0]
        except ErroConsultaRAG as erro:
            if erro.status_http not in (503, 504):
                raise
            logger.warning("Busca textual após falha temporária nos embeddings da pergunta")
            return self._registros_textuais(query, movimentos), info
        ranking = sorted(
            ({"movimento": m, "texto": texto, "similaridade": _cosseno(vetor_pergunta, vetor)}
             for m, texto, vetor in indice if len(vetor) == len(vetor_pergunta)),
            key=lambda r: r["similaridade"],
            reverse=True,
        )
        selecionados = self._selecionar_relevantes(ranking)
        por_id = {r["movimento"].id_movimento_contas: r for r in ranking}
        combinados = {}
        for m in self._correspondencias_textuais(query, movimentos):
            mid = m.id_movimento_contas
            combinados[mid] = por_id.get(mid) or {"movimento": m, "texto": textos[mid]}
        for registro in selecionados:
            combinados.setdefault(registro["movimento"].id_movimento_contas, registro)
        return (list(combinados.values())[:MAX_K] or self._registros_textuais(query, movimentos)), info

    @staticmethod
    def _selecionar_relevantes(ranking: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mantém os lançamentos próximos do mais parecido (entre MIN_K e MAX_K)."""
        if not ranking:
            return []
        corte = ranking[0]["similaridade"] - MARGEM_SIMILARIDADE
        proximos = [r for r in ranking[:MAX_K] if r["similaridade"] >= corte]
        return proximos if len(proximos) >= MIN_K else ranking[:MIN_K]

    def atualizar_indice(self) -> Dict[str, int]:
        """Atualiza o índice vetorial fora de uma consulta (ex.: logo após lançar uma nota)."""
        if not self.client:
            raise ValueError("Chave GEMINI_API_KEY não configurada.")
        session = self._get_session()
        try:
            return self._sincronizar_indice(session)
        finally:
            if not self.db_session:
                session.close()

    def _estado_indice(self, session: Session):
        """Compara os lançamentos ativos com o índice gravado e diz o que falta atualizar."""
        movimentos = self._consulta_ativos(session).order_by(
            MovimentoContas.data_emissao.desc(), MovimentoContas.id_movimento_contas.desc(),
        ).all()
        existentes = {e.id_movimento_contas: e for e in session.query(RagEmbedding).all()}
        textos = {m.id_movimento_contas: self._texto_movimento(m) for m in movimentos}
        hashes = {mid: hashlib.sha256(t.encode("utf-8")).hexdigest() for mid, t in textos.items()}
        pendentes = [
            m for m in movimentos
            if m.id_movimento_contas not in existentes
            or existentes[m.id_movimento_contas].hash_texto != hashes[m.id_movimento_contas]
            or existentes[m.id_movimento_contas].modelo != MODELO_EMBEDDING
            or _ler_vetor(existentes[m.id_movimento_contas]) is None
        ]
        removidos = [emb for mid, emb in existentes.items() if mid not in textos]
        return movimentos, existentes, textos, hashes, pendentes, removidos

    def _sincronizar_indice(self, session: Session) -> Dict[str, int]:
        """Mantém a tabela rag_embeddings igual aos lançamentos ativos.

        Gera embeddings só para lançamentos novos ou alterados (hash do texto diferente)
        e remove do índice os lançamentos excluídos (inativos). No PostgreSQL, a escrita
        acontece sob uma trava (advisory lock) para que dois workers não gravem ao mesmo tempo.
        """
        movimentos, _, textos, hashes, pendentes, removidos = self._estado_indice(session)
        ids = [m.id_movimento_contas for m in pendentes]
        ids_removidos = [e.id_movimento_contas for e in removidos]
        if not ids and not ids_removidos:
            return {"total_indexados": len(movimentos), "atualizados_agora": 0, "removidos_agora": 0}
        atualizados = 0
        excluidos = 0
        if ids_removidos:
            self._travar_indice(session)
            ativos = session.query(MovimentoContas.id_movimento_contas).filter_by(status="ativo")
            excluidos = session.query(RagEmbedding).filter(
                RagEmbedding.id_movimento_contas.in_(ids_removidos),
                ~RagEmbedding.id_movimento_contas.in_(ativos),
            ).delete(synchronize_session=False)
            session.commit()
        for inicio in range(0, len(ids), LOTE_EMBEDDING):
            lote = ids[inicio:inicio + LOTE_EMBEDDING]
            if not self.db_session:
                session.rollback()
            vetores = self._embed([textos[mid] for mid in lote], "RETRIEVAL_DOCUMENT")
            self._travar_indice(session)
            atuais = self._consulta_ativos(session).filter(MovimentoContas.id_movimento_contas.in_(lote)).populate_existing()
            por_id = {m.id_movimento_contas: self._texto_movimento(m) for m in atuais}
            existentes = {e.id_movimento_contas: e for e in session.query(RagEmbedding).filter(
                RagEmbedding.id_movimento_contas.in_(lote)).populate_existing()}
            gravados = 0
            for mid, vetor in zip(lote, vetores):
                if por_id.get(mid) != textos[mid]:
                    continue
                emb = existentes.get(mid)
                if emb and emb.hash_texto == hashes[mid] and emb.modelo == MODELO_EMBEDDING and _ler_vetor(emb) is not None:
                    continue
                emb = emb or RagEmbedding(id_movimento_contas=mid)
                emb.texto, emb.hash_texto, emb.modelo = textos[mid], hashes[mid], MODELO_EMBEDDING
                emb.vetor = json.dumps(vetor)
                session.add(emb)
                gravados += 1
            try:
                session.commit()
                atualizados += gravados
            except (IntegrityError, StaleDataError):
                session.rollback()
                logger.warning("Conflito ao gravar lote do índice RAG.")
        movimentos, _, _, _, pendentes, _ = self._estado_indice(session)
        return {"total_indexados": len(movimentos) - len(pendentes),
                "atualizados_agora": atualizados, "removidos_agora": excluidos}

    @staticmethod
    def _travar_indice(session):
        if session.get_bind().dialect.name == "postgresql":
            session.execute(text("SELECT pg_advisory_xact_lock(:chave)"), {"chave": TRAVA_INDICE_PG})

    def _embed(self, textos: List[str], task_type: str, prazo=None) -> List[List[float]]:
        """Converte textos em vetores (embeddings) com o modelo de embeddings do Gemini."""
        vetores: List[List[float]] = []
        origem = "da pergunta" if task_type == "RETRIEVAL_QUERY" else "dos lançamentos"
        try:
            for inicio in range(0, len(textos), LOTE_EMBEDDING):
                lote = textos[inicio:inicio + LOTE_EMBEDDING]
                resposta = _com_retentativa(lambda timeout: self.client.models.embed_content(
                    model=MODELO_EMBEDDING,
                    contents=lote,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=DIMENSAO_EMBEDDING,
                        http_options=types.HttpOptions(timeout=timeout),
                    ),
                ), prazo=prazo)
                if len(resposta.embeddings or []) != len(lote):
                    raise RuntimeError("O Gemini devolveu uma quantidade inesperada de vetores.")
                vetores.extend(list(e.values) for e in resposta.embeddings)
        except Exception as erro:
            raise _classificar_erro_gemini(erro, f"Falha ao gerar embeddings {origem} pelo Gemini.") from erro
        return vetores

    # ------------------------------------------------------------------
    # 2. Augmentation
    # ------------------------------------------------------------------
    @staticmethod
    def _texto_movimento(m: MovimentoContas) -> str:
        """Converte um lançamento em texto estruturado (usado no prompt e no embedding)."""
        hoje = date.today()
        natureza = "Contas a Pagar" if m.tipo == "Despesa" else "Contas a Receber"
        classificacoes = "; ".join(
            c.classificacao.descricao for c in m.classificacoes_associadas if c.classificacao
        ) or "sem classificação"

        parcelas = []
        for p in sorted(m.parcelas, key=lambda p: (p.data_vencimento or date.max, p.id_parcela or 0)):
            situacao = p.status
            if p.status == "aberta" and p.data_vencimento and p.data_vencimento < hoje:
                situacao = "vencida"
            parcelas.append(
                f"{p.identificacao}: vencimento {_data(p.data_vencimento)}, valor {_moeda(p.valor_parcela)}, "
                f"pago {_moeda(p.valor_pago)}, saldo {_moeda(p.valor_saldo)} ({situacao})"
            )

        return "\n".join([
            f"Lançamento #{m.id_movimento_contas} | {m.tipo} ({natureza}) | NF {m.numero_nota_fiscal or 'sem número'} "
            f"| Emissão {_data(m.data_emissao)} | Valor total {_moeda(m.valor_total)}",
            f"Emitente: {_nome_pessoa(m.emitente)} | Destinatário: {_nome_pessoa(m.destinatario)}",
            f"Classificação: {classificacoes}",
            f"Produtos/serviços: {m.descricao_produtos or 'não informado'}",
            *(Agent3._texto_item(item) for item in m.itens),
            "Parcelas: " + (" | ".join(parcelas) if parcelas else "nenhuma"),
        ])

    @staticmethod
    def _resumo_geral(session: Session) -> str:
        """Totais gerais dos lançamentos ativos, para perguntas sobre o conjunto dos dados."""
        linhas = []
        for tipo in ("Despesa", "Receita"):
            qtd, total = (
                session.query(func.count(MovimentoContas.id_movimento_contas), func.coalesce(func.sum(MovimentoContas.valor_total), 0))
                .filter(MovimentoContas.status == "ativo", MovimentoContas.tipo == tipo)
                .one()
            )
            saldo = (
                session.query(func.coalesce(func.sum(Parcela.valor_saldo), 0))
                .join(MovimentoContas)
                .filter(MovimentoContas.status == "ativo", MovimentoContas.tipo == tipo, Parcela.status == "aberta")
                .scalar()
            )
            rotulo = "Despesas (Contas a Pagar)" if tipo == "Despesa" else "Receitas (Contas a Receber)"
            linhas.append(f"{rotulo}: {qtd} lançamentos ativos, total {_moeda(total)}, saldo em aberto {_moeda(saldo)}")
        return "\n".join(linhas)

    @staticmethod
    def _totais_por_categoria(session: Session) -> str:
        """Soma de TODOS os lançamentos ativos por classificação (consulta SQL)."""
        linhas = (
            session.query(
                Classificacao.tipo, Classificacao.descricao,
                func.count(func.distinct(MovimentoContas.id_movimento_contas)),
                func.coalesce(func.sum(MovimentoContas.valor_total), 0),
            )
            .join(MovimentoHasClassificacao, MovimentoHasClassificacao.id_classificacao == Classificacao.id_classificacao)
            .join(MovimentoContas, MovimentoContas.id_movimento_contas == MovimentoHasClassificacao.id_movimento_contas)
            .filter(MovimentoContas.status == "ativo")
            .group_by(Classificacao.tipo, Classificacao.descricao)
            .order_by(Classificacao.tipo, func.sum(MovimentoContas.valor_total).desc())
            .all()
        )
        if not linhas:
            return "nenhum lançamento classificado"
        return "\n".join(
            f"- {tipo} | {descricao}: {qtd} lançamento(s), total {_moeda(total)}"
            for tipo, descricao, qtd, total in linhas
        )

    @staticmethod
    def _totais_por_pessoa(session: Session) -> str:
        """Soma de TODOS os lançamentos ativos por fornecedor (despesas) e por cliente (receitas)."""
        blocos = []
        for tipo, rotulo in (("Despesa", "Fornecedores (compras)"), ("Receita", "Clientes (vendas)")):
            pessoa = aliased(Pessoa)
            linhas = (
                session.query(
                    pessoa.razao_social,
                    func.count(MovimentoContas.id_movimento_contas),
                    func.coalesce(func.sum(MovimentoContas.valor_total), 0),
                )
                .join(pessoa, pessoa.id_pessoa == MovimentoContas.id_pessoa_emitente)
                .filter(MovimentoContas.status == "ativo", MovimentoContas.tipo == tipo)
                .group_by(pessoa.razao_social)
                .order_by(func.sum(MovimentoContas.valor_total).desc())
                .limit(LIMITE_PESSOAS)
                .all()
            )
            if linhas:
                blocos.append(f"{rotulo}, maiores {len(linhas)}:\n" + "\n".join(
                    f"- {nome}: {qtd} lançamento(s), total {_moeda(total)}" for nome, qtd, total in linhas
                ))
        return "\n".join(blocos) or "nenhum lançamento"

    def _montar_contexto(self, registros: List[Dict[str, Any]], busca: str, session: Session) -> str:
        if busca == "nota fiscal":
            return ("Notas fiscais que correspondem ao número informado. O valor total é da nota inteira; "
                    "o preço individual dos produtos só pode ser informado se estiver disponível.\n\n"
                    + "\n\n".join(r["texto"] for r in registros))
        if busca == "semântica e textual":
            cabecalho = f"Lançamentos mais relacionados à pergunta (busca semântica, {len(registros)} mais próximos)"
        else:
            cabecalho = f"Lançamentos recuperados por texto ou recência ({len(registros)} de no máximo {LIMITE_REGISTROS})"

        # Compras e vendas em grupos separados, cada um com o subtotal já calculado
        secoes = []
        subtotais = {}
        for tipo, titulo in (("Despesa", "COMPRAS (Despesas / Contas a Pagar)"), ("Receita", "VENDAS (Receitas / Contas a Receber)")):
            grupo = [r for r in registros if r["movimento"].tipo == tipo]
            if not grupo:
                continue
            subtotais[tipo] = sum(float(r["movimento"].valor_total or 0) for r in grupo)
            blocos = [
                (f"[similaridade {r['similaridade']:.3f}]\n" if "similaridade" in r else "") + r["texto"]
                for r in grupo
            ]
            secoes.append(
                f"=== {titulo}: {len(grupo)} lançamento(s), subtotal {_moeda(subtotais[tipo])} ===\n\n" + "\n\n".join(blocos)
            )

        compras, vendas = subtotais.get("Despesa", 0.0), subtotais.get("Receita", 0.0)
        totais = (
            f"Totais dos lançamentos acima: compras {_moeda(compras)} | vendas {_moeda(vendas)} | "
            f"saldo (vendas - compras) {_moeda(vendas - compras)}"
        )
        return (
            f"Data de hoje: {_data(date.today())}\n\n"
            f"Resumo geral do banco:\n{self._resumo_geral(session)}\n\n"
            f"Totais por categoria (todos os lançamentos ativos; um lançamento com duas categorias conta nas duas):\n"
            f"{self._totais_por_categoria(session)}\n\n"
            f"Totais por fornecedor/cliente (todos os lançamentos ativos):\n{self._totais_por_pessoa(session)}\n\n"
            f"{cabecalho}:\n\n" + "\n\n".join(secoes) + f"\n\n{totais}"
        )

    # ------------------------------------------------------------------
    # 3. Generation
    # ------------------------------------------------------------------
    def _generate_response(self, user_query: str, retrieved_data: str, prazo) -> Tuple[str, str]:
        """Gera a resposta com o Gemini a partir do prompt enriquecido (dados reais + pergunta)."""
        prompt = f"""Você é um assistente de gestão financeira. Responda à pergunta usando apenas os dados abaixo.

Dados:
{retrieved_data}

Pergunta: {user_query}
"""
        erro_provedor = None
        falha_resposta = None
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        for modelo in MODELOS_GERACAO:
            try:
                response = _com_retentativa(lambda timeout: self.client.models.generate_content(
                    model=modelo, contents=prompt,
                    config=config.model_copy(update={"http_options": types.HttpOptions(timeout=timeout)}),
                ), tentativas=2, prazo=prazo)
            except (genai_errors.APIError, TimeoutError, ConnectionError, httpx.TransportError) as e:
                logger.warning("Falha de geração no Gemini (modelo=%s, erro=%s, código=%s)",
                               modelo, type(e).__name__, getattr(e, "code", None))
                if _chave_invalida(e):
                    raise
                # Um fallback indisponível não deve esconder quota ou timeout do modelo anterior.
                if erro_provedor is None or (_erro_temporario(e) and not _erro_temporario(erro_provedor)):
                    erro_provedor = e
                continue

            retorno = getattr(response, "prompt_feedback", None)
            candidatos = getattr(response, "candidates", None) or []
            motivo = getattr(candidatos[0], "finish_reason", None) if candidatos else None
            bloqueio = getattr(retorno, "block_reason", None)
            if (bloqueio and bloqueio != "BLOCKED_REASON_UNSPECIFIED") or motivo in {
                "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION",
            }:
                logger.warning("Geração bloqueada pelo Gemini (modelo=%s, motivo=%s)", modelo, bloqueio or motivo)
                raise ErroConsultaRAG("O Gemini bloqueou a geração. Reformule a pergunta e tente novamente.", 422)

            texto = (response.text or "").strip()
            if texto and motivo != "MAX_TOKENS":
                return texto, modelo
            logger.warning("Geração sem resposta completa (modelo=%s, motivo=%s)", modelo, motivo)
            falha_resposta = "O Gemini retornou uma resposta vazia ou incompleta. Tente reformular a pergunta."

        if erro_provedor is not None and (not falha_resposta or _erro_temporario(erro_provedor)):
            raise erro_provedor
        raise ErroConsultaRAG(falha_resposta or "Nenhum modelo de geração do Gemini está configurado.", 502)
