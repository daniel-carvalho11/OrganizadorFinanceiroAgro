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
from sqlalchemy import func, or_, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, selectinload
from sqlalchemy.orm.exc import StaleDataError

from database import SessionLocal
from models import Classificacao, MovimentoContas, MovimentoHasClassificacao, Parcela, Pessoa, RagEmbedding
from servico_persistencia import normalizar_numero_nf, sem_mascara

load_dotenv()
logger = logging.getLogger(__name__)

MODOS = ("simples", "embeddings")
# O flash-lite vem primeiro: é o mais rápido e o que menos estoura o tempo no plano gratuito.
# Pode ser trocado sem mexer no código: RAG_MODELOS="gemini-3.5-flash,gemini-3.5-flash-lite".
MODELOS_GERACAO = [m.strip() for m in os.getenv(
    "RAG_MODELOS", "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.6-flash").split(",") if m.strip()]
MODELO_EMBEDDING = "gemini-embedding-001"
DIMENSAO_EMBEDDING = 768
LIMITE_REGISTROS = 20   # RAG simples: limita o contexto para manter o desempenho
# RAG com embeddings: quantidade de lançamentos enviados ao modelo.
# Entram todos os que estiverem a até MARGEM_SIMILARIDADE do mais parecido, com no mínimo
# MIN_K e no máximo MAX_K. Assim, perguntas com muitos lançamentos do mesmo assunto não ficam cortadas.
MIN_K = 10
MAX_K = 30
MARGEM_SIMILARIDADE = 0.03
LOTE_EMBEDDING = 20     # textos enviados por chamada à API de embeddings
# No plano gratuito, cada texto conta como uma requisição de embedding (limite de 100 por minuto).
# A indexação em segundo plano espaça os lotes para ficar abaixo desse limite.
EMBEDDINGS_POR_MINUTO = int(os.getenv("RAG_EMBEDDINGS_POR_MINUTO", "80"))
ESPERA_MAXIMA_COTA = 65.0  # segundos que a indexação (sem prazo de usuário) aceita esperar num 429
LIMITE_LINHAS_PARCELAS = 40  # parcelas listadas por grupo; o subtotal sempre soma todas
LIMITE_PESSOAS = 15     # fornecedores/clientes listados nos totais por pessoa

# Falhas passageiras do Gemini (limite de uso, sobrecarga): tenta de novo com espera crescente
CODIGOS_TEMPORARIOS = {408, 429, 500, 502, 503, 504}
TENTATIVAS_GEMINI = 3
ESPERA_INICIAL = 2.0    # segundos (2s, 4s...)
TIMEOUT_GEMINI_MS = 12_000
TIMEOUT_GERACAO_MS = 18_000  # por modelo; se estourar, passa direto para o próximo
PRAZO_CONSULTA_S = 50
TRAVA_INDICE_PG = 24681357  # pg_advisory_xact_lock: um worker por vez atualiza o índice


class IndiceOcupado(RuntimeError):
    """Outro processo está gravando o índice; a consulta não espera por ele."""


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


def _espera_sugerida(erro) -> Optional[float]:
    """Tempo que o Gemini pede para esperar num 429 ("Please retry in 5.9s" / RetryInfo)."""
    achado = re.search(r"retry in ([\d.]+)\s*s", str(erro), re.I) or re.search(r"'retryDelay': '([\d.]+)s'", str(erro))
    return float(achado[1]) if achado else None


def _cota_diaria(erro) -> bool:
    """429 de cota DIÁRIA (ex.: 20 pedidos/dia por modelo no plano gratuito): não adianta repetir."""
    return isinstance(erro, genai_errors.APIError) and erro.code == 429 and "PerDay" in str(erro)


# Modelos com cota esgotada: {(chave, modelo): instante até o qual são pulados}
_MODELOS_ESGOTADOS: Dict[Tuple[str, str], float] = {}
PAUSA_COTA_DIARIA = 3600.0   # testa o modelo de novo após 1 hora
PAUSA_COTA_MINUTO = 60.0


def _com_retentativa(chamada, tentativas: int = TENTATIVAS_GEMINI, prazo=None, timeout_ms: int = TIMEOUT_GEMINI_MS):
    """Executa a chamada ao Gemini repetindo em falhas passageiras (429/5xx/timeout).
    Sem prazo (indexação em segundo plano), respeita a espera pedida pelo Gemini no 429."""
    for tentativa in range(tentativas):
        restante = timeout_ms if prazo is None else int((prazo - time.monotonic()) * 1000)
        if restante <= 0:
            raise TimeoutError("Prazo da consulta RAG esgotado.")
        try:
            return chamada(min(restante, timeout_ms))
        except Exception as erro:
            if tentativa == tentativas - 1 or not _erro_temporario(erro) or _cota_diaria(erro):
                raise
            espera = ESPERA_INICIAL * (2 ** tentativa)
            sugerida = _espera_sugerida(erro)
            if sugerida and prazo is None:
                espera = min(max(espera, sugerida + 1), ESPERA_MAXIMA_COTA)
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
# "Quais foram meus gastos com o caminhão?": o banco entrega ao Gemini TODAS as notas do produto.
GASTOS_PRODUTO = re.compile(
    r"\b(?P<tipo>gastos?|despesas?|compras?|vendas?|receitas?|recebimentos?)\s+(?:com|de|em)\s+(?P<produto>.+)$", re.I)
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


def _sem_acento(texto):
    texto = unicodedata.normalize("NFKD", (texto or "").lower())
    return "".join(letra for letra in texto if not unicodedata.combining(letra))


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


_DOCUMENTOS_PARCELAS = r"(?:contas?|parcelas?|notas?|pagamentos?|recebimentos?|duplicatas?|boletos?)"
PERGUNTA_PARCELAS = re.compile(
    r"(?=.*\b(?P<situacao>vencidas?|atrasad[ao]s?|em\s+aberto|abertas?|a\s+vencer|vencendo|vencem|vence"
    r"|vencer[aã]o|vencer[aá]|v[aã]o\s+vencer|pendentes?)(?!\w))"
    rf"(?=.*\b{_DOCUMENTOS_PARCELAS}\b).*",
    re.I,
)
MENCIONA_PARCELAS = re.compile(rf"\b{_DOCUMENTOS_PARCELAS}\b", re.I)
# "a partir de outubro de 2025", "a partir de 10/2025", "desde 01/10/2025": vencimento sem data final.
A_PARTIR_DE = re.compile(
    r"\b(?:a\s+partir\s+d[eo]|desde)\s+(?:(?:o\s+)?m[eê]s\s+de\s+|(?:o\s+)?dia\s+)?(?:"
    r"(?P<dia>[0-3]?\d)/(?P<mes_dia>0?[1-9]|1[0-2])/(?P<ano_dia>[12]\d{3})"
    r"|(?P<mes_num>0?[1-9]|1[0-2])\s*/\s*(?P<ano_num>[12]\d{3})"
    rf"|(?P<mes>{_MES_RE})(?!\w)(?:\s*(?:de|/|-)\s*(?P<ano>[12]\d{{3}}))?)",
    re.I,
)
# Pessoa citada na pergunta: CPF/CNPJ (com ou sem pontos e traço) ou nome entre aspas.
DOCUMENTO_PESSOA = re.compile(
    r"(?<![\d./-])(\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}|\d{3}\.?\d{3}\.?\d{3}-?\d{2})(?![\d./-])")
NOME_ENTRE_ASPAS = re.compile(r"[\"“”'‘’]\s*([^\"“”'‘’]{2,}?)\s*[\"“”'‘’]")
TERMOS_FATURADO = {"faturado", "faturada", "faturados", "destinatario", "destinataria"}
TERMOS_EMITENTE = {"fornecedor", "fornecedora", "cliente", "emitente"}
# Restos da frase depois de tirar a pessoa: "vencem em outubro de 2025 do faturado , CPF" -> "... de 2025".
_RESTO_PESSOA = re.compile(
    r"(?:[\s,.;:()-]+|\b(?:d[oa]s?|para|pel[oa]|o|a|faturad[oa]|fornecedora?|cliente|emitente|destinat[aá]ri[oa]"
    r"|cpf|cnpj|nome|pessoa|documento)\b)*$",
    re.I,
)


def _data_a_partir(m, hoje):
    """Início do vencimento em "a partir de ...": o dia informado ou o dia 1º do mês."""
    try:
        if m["dia"]:
            return date(int(m["ano_dia"]), int(m["mes_dia"]), int(m["dia"]))
        if m["mes_num"]:
            return date(int(m["ano_num"]), int(m["mes_num"]), 1)
    except ValueError:
        return None
    mes = _mes_numero(m["mes"])
    return date(int(m["ano"] or hoje.year), mes, 1) if mes else None


def interpretar_pergunta_parcelas(consulta, hoje=None):
    """Perguntas sobre parcelas vencidas / em aberto / a vencer, de contas a pagar ou a receber.
    A pergunta pode citar uma pessoa pelo CPF/CNPJ ou pelo nome entre aspas: "faturado" filtra pelo
    destinatário da nota; "fornecedor" ou "cliente", pelo emitente."""
    hoje = hoje or date.today()
    texto = consulta.strip()
    documento = DOCUMENTO_PESSOA.search(texto)
    nome = NOME_ENTRE_ASPAS.search(texto)
    # A pessoa sai do texto antes de procurar a situação e o período ("vence" dentro de um nome não conta).
    sem_pessoa = texto
    for achado in sorted((a for a in (documento, nome) if a), key=lambda a: a.start(), reverse=True):
        sem_pessoa = sem_pessoa[:achado.start()] + " " + sem_pessoa[achado.end():]
    sem_pessoa = re.sub(r"\s+", " ", sem_pessoa).strip()

    m = PERGUNTA_PARCELAS.fullmatch(sem_pessoa)
    a_partir = A_PARTIR_DE.search(sem_pessoa)
    inicio_a_partir = _data_a_partir(a_partir, hoje) if a_partir else None
    if not m and not (inicio_a_partir and MENCIONA_PARCELAS.search(sem_pessoa)):
        return None
    situacao = m["situacao"].lower() if m else "em aberto"

    termos = _termos(texto)
    papel = "destinatario" if termos & TERMOS_FATURADO else "emitente" if termos & TERMOS_EMITENTE else None
    pessoa = None
    if documento or nome:
        pessoa = {"documento": re.sub(r"\D", "", documento.group(1)) if documento else None,
                  "nome": nome.group(1).strip() if nome else None, "papel": papel}
    elif termos & {"faturado", "faturada"}:
        # "do faturado BELTRANO DE SOUZA", sem aspas: o nome é procurado no cadastro durante a consulta.
        pessoa = {"documento": None, "nome": None, "papel": papel}

    periodo = None
    if inicio_a_partir:
        periodo = (inicio_a_partir, None, f"a partir de {_data(inicio_a_partir)}")
    else:
        encontrado = _periodo_final(_RESTO_PESSOA.sub("", sem_pessoa), hoje)
        periodo = encontrado[:3] if encontrado else None
    if periodo:
        situacao = "em aberto"  # com período, filtra pelo vencimento dentro dele
    elif situacao in ("vencida", "vencidas") or situacao.startswith("atras"):
        situacao = "vencidas"
    elif situacao.startswith(("a venc", "vencendo", "vencem", "vence", "vao", "vão")):
        situacao = "a vencer"
    else:
        situacao = "em aberto"
    tipo = None
    if termos & {"receber", "recebimento", "recebimentos", "clientes", "cliente", "vendas"}:
        tipo = "Receita"
    elif termos & {"pagar", "pagamento", "pagamentos", "fornecedores", "fornecedor", "compras"}:
        tipo = "Despesa"
    return {"situacao": situacao, "tipo": tipo,
            "inicio": periodo[0] if periodo else None, "fim": periodo[1] if periodo else None,
            "periodo": periodo[2] if periodo else None, "pessoa": pessoa, "pergunta": texto}


# Período em qualquer ponto da frase ("no mês de outubro e quanto recebi", "compras de outubro").
# Abreviações (out, set...) só valem seguidas do ano, para não confundir com palavras comuns.
_MESES_COMPLETOS = "|".join(MESES + ["marco"])
PERIODO_QUALQUER = re.compile(
    rf"\b(?:(?P<mes>{_MESES_COMPLETOS})(?:\s*(?:de|/|-)\s*(?P<ano>[12]\d{{3}}))?"
    rf"|(?P<abrev>jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)\s*(?:de|/|-)\s*(?P<ano_abrev>[12]\d{{3}})"
    r"|(?P<mes_num>0?[1-9]|1[0-2])\s*/\s*(?P<ano_num>[12]\d{3})"
    r"|(?:em|de|no\s+ano\s+de|durante)\s+(?P<ano_so>[12]\d{3}))\b",
    re.I,
)
TERMOS_DESPESA = {"gastei", "gasto", "gastos", "comprei", "compra", "compras", "paguei", "despesa", "despesas", "pagar"}
TERMOS_RECEITA = {"recebi", "vendi", "venda", "vendas", "receita", "receitas", "faturei", "faturamento", "ganhei", "receber"}
TERMOS_RESUMO = {"saldo", "resumo", "balanco", "resultado", "lucro", "prejuizo", "movimentacao", "movimentacoes"}


def extrair_periodo(consulta, hoje=None):
    """Período de emissão citado em qualquer parte da pergunta: (início, fim, rótulo) ou None.
    Mês sem ano usa o ano atual, ou o anterior se o mês ainda não chegou."""
    hoje = hoje or date.today()
    m = PERIODO_QUALQUER.search(consulta)
    if not m:
        return None
    if m["ano_so"]:
        ano = int(m["ano_so"])
        return date(ano, 1, 1), date(ano, 12, 31), f"em {ano}"
    if m["mes_num"]:
        mes, ano = int(m["mes_num"]), int(m["ano_num"])
    else:
        mes = _mes_numero(m["mes"] or m["abrev"])
        ano_txt = m["ano"] or m["ano_abrev"]
        ano = int(ano_txt) if ano_txt else (hoje.year if mes <= hoje.month else hoje.year - 1)
    inicio = date(ano, mes, 1)
    return inicio, inicio.replace(day=monthrange(ano, mes)[1]), f"em {MESES[mes - 1]} de {ano}"


def interpretar_pergunta_periodo(consulta, hoje=None):
    """Compras e/ou vendas de um período ("quanto gastei em outubro e quanto recebi", "saldo de agosto")."""
    periodo = extrair_periodo(consulta, hoje)
    if not periodo:
        return None
    termos = _termos(consulta)
    tipos = []
    if termos & TERMOS_DESPESA:
        tipos.append("Despesa")
    if termos & TERMOS_RECEITA:
        tipos.append("Receita")
    if termos & TERMOS_RESUMO or len(tipos) == 2:
        tipos = ["Despesa", "Receita"]
    if not tipos:
        return None
    return {"inicio": periodo[0], "fim": periodo[1], "periodo": periodo[2], "tipos": tipos}


# Máquinas e sua manutenção: "quanto gastei com máquinas" também encontra peças, oficinas e pneus.
MAQUINAS = frozenset({
    "maquina", "maquinas", "maquinario", "trator", "tratores", "colheitadeira", "colheitadeiras",
    "implemento", "implementos", "peca", "pecas", "oficina", "correia", "correias", "bucha", "buchas",
    "rolamento", "rolamentos", "pneu", "pneus", "hidraulico", "plantadeira", "pulverizador",
})

GADO = frozenset({"gado", "rebanho", "boi", "bois", "vaca", "vacas", "bezerro", "bezerros",  # sem "bovino": esterco bovino não é gado
                  "novilha", "novilhas", "nelore", "mineral", "suplemento", "racao", "vacina", "vermifugo"})
EPI = frozenset({"epi", "epis", "protecao", "seguranca", "oculos", "botina", "luva", "luvas", "protetor",
                 "auricular", "mascara", "chapeu", "uniforme", "uniformes"})
COMBUSTIVEIS = frozenset({"combustivel", "combustiveis", "diesel", "gasolina", "arla", "abastecimento", "etanol"})
DEFENSIVOS = frozenset({"defensivo", "defensivos", "agrotoxico", "agrotoxicos", "herbicida", "fungicida",
                        "inseticida", "glifosato"})

# Palavras genéricas de uma pergunta de total: "quanto gastei com combustível" soma gasolina, diesel e arla.
GENERICOS = {}
for _palavras, _grupo in (
    (("maquina", "maquinas", "maquinario", "peca", "pecas"), MAQUINAS),
    (("combustivel", "combustiveis"), COMBUSTIVEIS),
    (("defensivo", "defensivos", "agrotoxico", "agrotoxicos"), DEFENSIVOS),
    (("epi", "epis"), EPI),
    (("gado", "rebanho", "bovino", "bovinos"), GADO),
    (("adubo", "adubos", "fertilizante", "fertilizantes"), FERTILIZANTES),
):
    GENERICOS.update(dict.fromkeys(_palavras, _grupo))

# Sinônimos usados na busca textual (o modo Embeddings já entende essas relações pelo significado).
_GRUPOS_SINONIMOS = (
    GADO,
    EPI,
    COMBUSTIVEIS,
    DEFENSIVOS,
    {"adubo", "adubos", "fertilizante", "fertilizantes", "npk", "ureia", "potassio", "calcario", "gesso"},
    {"irrigacao", "gotejamento", "mangueira", "aspersor", "valvula"},
    {"cerca", "cercas", "mourao", "arame", "isolador", "grampo"},
    MAQUINAS,
)
SINONIMOS = {palavra: grupo - {palavra} for grupo in _GRUPOS_SINONIMOS for palavra in grupo}


# Palavras que não identificam o produto: "o caminhão da fazenda" procura só "caminhão".
PALAVRAS_SEM_PRODUTO = frozenset(
    "o a os as de do da dos das para no na nos nas com e meu minha meus minhas nosso nossa "
    "fazenda propriedade sitio chacara".split()
)


def _singular(palavra):
    """Plural simples: caminhões -> caminhao, pneus -> pneu (para comparar pergunta e descrição)."""
    if palavra.endswith("oes") and len(palavra) > 4:
        return palavra[:-3] + "ao"
    if palavra.endswith("s") and len(palavra) > 3:
        return palavra[:-1]
    return palavra


def _menciona_produto(descricao, produto):
    termos = _termos(produto) - PALAVRAS_SEM_PRODUTO
    palavras = _termos(descricao or "")
    especificos = {t for t in termos if t not in GENERICOS}
    if termos and not especificos:
        # Só palavras genéricas ("combustível", "peças"): vale qualquer produto do grupo.
        grupo = set().union(*(GENERICOS[t] for t in termos))
        return bool({_singular(p) for p in palavras} & {_singular(g) for g in grupo})
    # "vacinas para o gado", "peças do trator": o termo específico decide (vacina, trator).
    termos = especificos
    return bool(termos) and {_singular(t) for t in termos} <= {_singular(p) for p in palavras}


SYSTEM_INSTRUCTION = """Você é um assistente de gestão financeira de uma propriedade rural.
Responda em português do Brasil, usando SOMENTE os dados fornecidos no contexto.
Regras:
- Não invente valores, datas, pessoas ou lançamentos que não estejam nos dados.
- Responda primeiro com o que os dados mostram. Nunca comece dizendo que os dados são insuficientes.
  Se só parte da informação estiver disponível, acrescente no FINAL uma única frase curta dizendo o que falta.
  Se nada nos dados responder à pergunta, diga isso em uma frase.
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
   Não faça somas de lançamentos: o sistema calcula e mostra o total dos lançamentos que você citar.
   Por isso, cite pelo número (#) TODOS os lançamentos que respondem à pergunta e SOMENTE eles.
   Depois, liste cada um em uma linha: Lançamento #, NF, fornecedor/cliente, data, valor e produtos.
2. Quando a pergunta pedir apenas números de notas ou nomes de produtos, liste os dados solicitados e suas fontes.
3. Em um resumo financeiro, agrupe os lançamentos relevantes em compras e vendas e informe os subtotais solicitados.
4. Informe parcelas, saldos e vencimentos somente quando solicitados. Para a situação de cada parcela,
   reproduza a situação registrada no contexto.
- Não use tabelas nem títulos com "#"."""


def _moeda(valor) -> str:
    numero = float(valor or 0)
    texto = f"{abs(numero):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("-R$ " if numero < 0 else "R$ ") + texto


def _data(valor) -> str:
    return valor.strftime("%d/%m/%Y") if valor else "não informada"


def _nome_pessoa(pessoa) -> str:
    if not pessoa:
        return "não informado"
    if pessoa.nome_fantasia and pessoa.nome_fantasia != pessoa.razao_social:
        return f"{pessoa.razao_social} ({pessoa.nome_fantasia})"
    return pessoa.razao_social


def _hash(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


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
        resumo_periodo = None if (mensal or lista or parcelas) else interpretar_pergunta_periodo(consulta)
        preco = PRECO_ITEM.fullmatch(consulta)
        total_nf = PADRAO_TOTAL_NF.fullmatch(consulta)
        if not self.client and not any((mensal, lista, preco, total_nf, parcelas, resumo_periodo)):
            raise ValueError("Chave GEMINI_API_KEY não configurada no ambiente ou na tela.")

        session = self._get_session()
        inicio = time.monotonic()
        prazo = inicio + PRAZO_CONSULTA_S
        etapa = "consulta de lançamentos no banco"
        try:
            if (mensal or lista or parcelas or resumo_periodo) and session.query(MovimentoContas.id_movimento_contas).filter(
                    MovimentoContas.status == "ativo").first() is None:
                return self._resultado(query, modo, "Não há lançamentos ativos no banco de dados para responder a essa pergunta.",
                                       None, [], None)
            if mensal or lista:
                return self._consultar_produto(query, modo, session, mensal, lista)
            if parcelas:
                return self._consultar_parcelas(query, modo, session, parcelas)
            if resumo_periodo:
                return self._consultar_periodo(query, modo, session, resumo_periodo)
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

            if not (numeros or total_nf or preco):
                registros = self._incluir_notas_do_produto(consulta, session, registros)
            periodo = None if (numeros or total_nf or preco) else extrair_periodo(consulta)
            if periodo:
                # Pergunta com período: o Gemini só recebe notas emitidas nele (as mais relevantes primeiro).
                inicio_p, fim_p, rotulo_p = periodo
                no_periodo = [r for r in registros if r["movimento"].data_emissao
                              and inicio_p <= r["movimento"].data_emissao <= fim_p]
                ids = {r["movimento"].id_movimento_contas for r in no_periodo}
                extras = (self._consulta_ativos(session)
                          .filter(MovimentoContas.data_emissao.between(inicio_p, fim_p))
                          .order_by(MovimentoContas.data_emissao).all())
                no_periodo += [{"movimento": m, "texto": self._texto_movimento(m)}
                               for m in extras if m.id_movimento_contas not in ids]
                registros = no_periodo[:MAX_K]
                if not registros:
                    return self._resultado(query, modo, f"Não há lançamentos ativos emitidos {rotulo_p}.",
                                           None, [], info_indice)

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
            do_produto = [r for r in registros if r.get("do_produto")]
            if do_produto:
                contexto = (f"Notas confirmadas no banco que citam \"{do_produto[0]['do_produto']}\" nos produtos: "
                            + ", ".join(f"#{r['movimento'].id_movimento_contas}" for r in do_produto)
                            + ". Responda com estas notas; não inclua outras como gasto/venda do produto.\n\n"
                            + contexto)
            resultado = self._resultado(query, modo, "", None, registros, info_indice)
            resultado["busca"] = busca
            if not self.db_session:
                session.close()
            etapa = "geração da resposta pelo Gemini"
            try:
                resposta, modelo = self._generate_response(consulta, contexto, prazo)
            except (genai_errors.APIError, TimeoutError, ConnectionError, httpx.TransportError, ErroConsultaRAG) as erro:
                if isinstance(erro, ErroConsultaRAG) and erro.status_http not in (502, 503, 504):
                    raise
                if not isinstance(erro, ErroConsultaRAG) and (_chave_invalida(erro) or not (
                        _erro_temporario(erro) or isinstance(erro, (TimeoutError, ConnectionError, httpx.TransportError)))):
                    raise
                logger.warning("RAG sem resposta do Gemini; devolvendo os dados recuperados (%s)", type(erro).__name__)
                resposta, modelo = self._resposta_sem_llm(registros), None
                resultado["sem_llm"] = True
            fontes = self._fontes_citadas(resposta, resultado["fontes"])
            if do_produto:
                # Total garantido pelo banco: só as notas que citam o produto, mesmo que o Gemini cite outras.
                fontes = self._fontes_do_produto(fontes, do_produto)
                resposta = self._total_produto(do_produto) + resposta
            elif modelo:
                resposta = self._total_citados(fontes, consulta) + resposta
            resultado.update(resposta=resposta, modelo=modelo, fontes=fontes)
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
        if produto and not notas:
            resultado = self._resultado(query, modo, self._sem_notas(session, produto, escopo), None, [], None)
            resultado["busca"] = "produto"
            return resultado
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

    def _fontes_citadas(self, resposta, fontes):
        """Coloca no topo das fontes os lançamentos citados na resposta (ex.: maiores vendas vindas dos totais)."""
        citados = list(dict.fromkeys(int(n) for n in re.findall(r"#\s*(\d+)", resposta or "")))
        if not citados:
            return fontes
        por_id = {f["id_movimento_contas"]: f for f in fontes}
        faltando = [i for i in citados if i not in por_id]
        if faltando:
            session = self._get_session()
            try:
                extras = self._consulta_ativos(session).filter(
                    MovimentoContas.id_movimento_contas.in_(faltando)).all()
                por_id.update((f["id_movimento_contas"], f) for f in
                              self._resultado("", "", "", None, [{"movimento": m} for m in extras], None)["fontes"])
            finally:
                if not self.db_session:
                    session.close()
        topo = [dict(por_id[i], citado=True) for i in citados if i in por_id]
        return topo + [f for f in fontes if f["id_movimento_contas"] not in set(citados)]

    def _incluir_notas_do_produto(self, consulta, session, registros):
        """Pergunta sobre gastos/vendas de um produto: põe no início TODAS as notas do banco que o citam,
        para o Gemini não depender só das notas que a busca recuperou."""
        achado = GASTOS_PRODUTO.search(consulta)
        if not achado:
            return registros
        produto = re.split(r"\s+(?:em|no|na|nos|nas|durante|desde|entre|neste|nesse|este|esse)\s+",
                           achado["produto"], maxsplit=1, flags=re.I)[0]
        if not (_termos(produto) - PALAVRAS_SEM_PRODUTO - PALAVRAS_BUSCA):
            return registros
        tipo = "Despesa" if achado["tipo"].lower().startswith(("gast", "desp", "compr")) else "Receita"
        notas = [m for m in self._consulta_ativos(session).filter(MovimentoContas.tipo == tipo)
                 .order_by(MovimentoContas.data_emissao.desc())
                 if any(_menciona_produto(linha, produto) for linha in (m.descricao_produtos or "").splitlines())]
        if not notas or len(notas) > MAX_K * 2:
            return registros
        por_id = {r["movimento"].id_movimento_contas: r for r in registros}
        ids = {m.id_movimento_contas for m in notas}
        do_produto = []
        for m in notas:
            registro = dict(por_id.get(m.id_movimento_contas) or {"movimento": m, "texto": self._texto_movimento(m)})
            registro["do_produto"] = produto.strip()
            do_produto.append(registro)
        return do_produto + [r for r in registros if r["movimento"].id_movimento_contas not in ids]

    @staticmethod
    def _fontes_do_produto(fontes, do_produto):
        """Notas do produto no topo (marcadas como citadas); as demais citadas pelo modelo perdem a marca."""
        ids = [r["movimento"].id_movimento_contas for r in do_produto]
        por_id = {f["id_movimento_contas"]: f for f in fontes}
        topo = [dict(por_id[i], citado=True) for i in ids if i in por_id]
        resto = [{k: v for k, v in f.items() if k != "citado"} for f in fontes if f["id_movimento_contas"] not in set(ids)]
        return topo + resto

    @staticmethod
    def _total_produto(do_produto):
        notas = [r["movimento"] for r in do_produto]
        rotulo = "Total gasto" if notas[0].tipo == "Despesa" else "Total recebido"
        return (f"**{rotulo} com {do_produto[0]['do_produto']}: {_moeda(sum(m.valor_total or 0 for m in notas))} "
                f"({len(notas)} lançamento(s))** — soma calculada pelo sistema com todas as notas do banco "
                f"que citam o produto.\n\n")

    @staticmethod
    def _total_citados(fontes, consulta=""):
        """Total dos lançamentos citados, somado pelo sistema (o modelo erra contas).
        Pergunta só sobre gastos mostra só o total gasto; só sobre vendas, só o recebido."""
        palavras = _termos(consulta)
        if palavras & {"maior", "maiores", "menor", "menores", "ultima", "ultimo", "primeira", "primeiro"}:
            return ""  # pergunta de ranking ("maior venda"): somar as notas citadas não responde nada
        gastos = bool(palavras & {"gastei", "gasto", "gastos", "despesa", "despesas", "comprei", "compras", "paguei"})
        vendas = bool(palavras & {"vendi", "venda", "vendas", "recebi", "receita", "receitas", "recebimentos", "faturei"})
        tipos = [("Despesa", "Total gasto"), ("Receita", "Total recebido")]
        if gastos != vendas:
            tipos = tipos[:1] if gastos else tipos[1:]
        partes = []
        for tipo, rotulo in tipos:
            valores = [f["valor_total"] for f in fontes if f.get("citado") and f["tipo"] == tipo]
            if valores:
                partes.append(f"{rotulo}: {_moeda(sum(valores))} ({len(valores)} lançamento(s))")
        return ("**" + " | ".join(partes) + "** — soma calculada pelo sistema com os lançamentos citados.\n\n"
                if partes else "")

    @staticmethod
    def _resposta_sem_llm(registros):
        """Plano B: o Gemini não respondeu a tempo, então mostra os lançamentos encontrados com os subtotais."""
        linhas = ["O Gemini não respondeu a tempo. Estes são os lançamentos encontrados para a pergunta:"]
        for tipo, titulo in (("Despesa", "Compras"), ("Receita", "Vendas")):
            grupo = [r["movimento"] for r in registros if r["movimento"].tipo == tipo]
            if not grupo:
                continue
            linhas.append(f"\n{titulo} ({len(grupo)}), subtotal {_moeda(sum(m.valor_total or 0 for m in grupo))}:")
            linhas.extend(
                f"- Lançamento #{m.id_movimento_contas}, NF {m.numero_nota_fiscal or 'sem número'}, "
                f"{_nome_pessoa(m.emitente)}, {_data(m.data_emissao)}, {_moeda(m.valor_total)}: "
                f"{(m.descricao_produtos or '').replace(chr(10), '; ')[:100]}"
                for m in grupo[:10])
        linhas.append("\nTente novamente em alguns segundos para receber a resposta elaborada pelo Gemini.")
        return "\n".join(linhas)

    @staticmethod
    def _sem_notas(session, produto, escopo):
        """Explica que nenhuma nota cita o produto e sugere produtos que existem no banco."""
        contagem = {}
        for (descricoes,) in (session.query(MovimentoContas.descricao_produtos)
                              .filter(MovimentoContas.status == "ativo").all()):
            for linha in (descricoes or "").splitlines():
                linha = linha.strip()
                if len(linha) > 3:
                    contagem[linha] = contagem.get(linha, 0) + 1
        sugestoes = sorted(contagem, key=lambda d: (-contagem[d], d))[:8]
        texto = f"Não encontrei nenhuma nota com {produto} ({escopo.lower()})."
        if sugestoes:
            texto += "\nProdutos que aparecem nas notas e podem ser pesquisados:\n" + "\n".join(f"- {d}" for d in sugestoes)
        return texto

    def _consultar_periodo(self, query, modo, session, filtro):
        """Compras e/ou vendas emitidas no período, com totais por categoria e saldo, calculados no banco."""
        notas = (
            self._consulta_ativos(session)
            .filter(MovimentoContas.tipo.in_(filtro["tipos"]),
                    MovimentoContas.data_emissao.between(filtro["inicio"], filtro["fim"]))
            .order_by(MovimentoContas.data_emissao, MovimentoContas.id_movimento_contas)
            .all()
        )
        totais = {}
        linhas = []
        for tipo, titulo in (("Despesa", "Compras (Contas a Pagar)"), ("Receita", "Vendas (Contas a Receber)")):
            if tipo not in filtro["tipos"]:
                continue
            grupo = [m for m in notas if m.tipo == tipo]
            totais[tipo] = sum(float(m.valor_total or 0) for m in grupo)
            linhas.append(f"\n**{titulo}**: {len(grupo)} nota(s), total {_moeda(totais[tipo])}.")
            if grupo:
                linhas.append("Por categoria:")
            por_categoria = {}
            for m in grupo:
                for c in m.classificacoes_associadas:
                    if c.classificacao:
                        por_categoria[c.classificacao.descricao] = por_categoria.get(c.classificacao.descricao, 0.0) + float(m.valor_total or 0)
            linhas.extend(f"- {cat}: {_moeda(v)}" for cat, v in sorted(por_categoria.items(), key=lambda x: -x[1]))
            if grupo:
                linhas.append("Notas:")
            linhas.extend(
                f"- NF {m.numero_nota_fiscal or 'sem número'} (lançamento #{m.id_movimento_contas}), "
                f"{_nome_pessoa(m.emitente)}, {_data(m.data_emissao)}, {_moeda(m.valor_total)}."
                for m in grupo[:LIMITE_LINHAS_PARCELAS]
            )
            if len(grupo) > LIMITE_LINHAS_PARCELAS:
                linhas.append(f"- ... e mais {len(grupo) - LIMITE_LINHAS_PARCELAS} nota(s), incluídas no total.")
        partes = []
        if "Despesa" in totais:
            partes.append(f"gastou {_moeda(totais['Despesa'])} em compras")
        if "Receita" in totais:
            partes.append(f"vendeu {_moeda(totais['Receita'])}")
        abertura = f"{filtro['periodo'][0].upper()}{filtro['periodo'][1:]}, você " + " e ".join(partes)
        if len(totais) == 2:
            abertura += f", com saldo de {_moeda(totais['Receita'] - totais['Despesa'])}"
        linhas.insert(0, abertura + " (pela data de emissão das notas).")
        if len(totais) == 2:
            linhas.append(f"\n**Saldo** (vendas - compras): {_moeda(totais['Receita'] - totais['Despesa'])}.")
        resultado = self._resultado(query, modo, "\n".join(linhas), None, [{"movimento": m} for m in notas], None)
        resultado["busca"] = "resumo do período de emissão"
        return resultado

    def _consultar_parcelas(self, query, modo, session, filtro):
        """Lista TODAS as parcelas abertas do filtro (vencidas, a vencer ou em aberto) e soma os saldos."""
        hoje = date.today()
        consulta = (
            session.query(Parcela, MovimentoContas)
            .join(MovimentoContas, MovimentoContas.id_movimento_contas == Parcela.id_movimento_contas)
            .options(selectinload(MovimentoContas.emitente), selectinload(MovimentoContas.destinatario))
            .filter(MovimentoContas.status == "ativo", Parcela.status == "aberta", Parcela.valor_saldo > 0)
        )
        pessoa = filtro.get("pessoa")
        pessoas = self._pessoas_citadas(session, pessoa, filtro.get("pergunta", query)) if pessoa else []
        if pessoa and not pessoas:
            citada = pessoa["nome"] or pessoa["documento"]
            aviso = (f"Não encontrei {citada} no cadastro de pessoas, então não há parcelas para somar."
                     if citada else "Não identifiquei o faturado na pergunta. Informe o CPF/CNPJ ou o nome "
                                    "entre aspas, como está no cadastro.")
            resultado = self._resultado(query, modo, aviso, None, [], None)
            resultado["busca"] = "parcelas por pessoa"
            return resultado
        if pessoas:
            ids = [p.id_pessoa for p in pessoas]
            colunas = {"destinatario": [MovimentoContas.id_pessoa_destinatario],
                       "emitente": [MovimentoContas.id_pessoa_emitente]}.get(
                pessoa["papel"], [MovimentoContas.id_pessoa_destinatario, MovimentoContas.id_pessoa_emitente])
            consulta = consulta.filter(or_(*(c.in_(ids) for c in colunas)))
        if filtro["tipo"]:
            consulta = consulta.filter(MovimentoContas.tipo == filtro["tipo"])
        if filtro["situacao"] == "vencidas":
            consulta = consulta.filter(Parcela.data_vencimento < hoje)
        elif filtro["situacao"] == "a vencer":
            consulta = consulta.filter(Parcela.data_vencimento >= hoje)
        if filtro["inicio"] and filtro["fim"]:
            consulta = consulta.filter(Parcela.data_vencimento.between(filtro["inicio"], filtro["fim"]))
        elif filtro["inicio"]:
            consulta = consulta.filter(Parcela.data_vencimento >= filtro["inicio"])
        linhas_db = consulta.order_by(Parcela.data_vencimento, Parcela.id_parcela).all()

        rotulo_tipo = {"Despesa": "a pagar", "Receita": "a receber", None: "a pagar e a receber"}[filtro["tipo"]]
        quando = f"com vencimento {filtro['periodo']}" if filtro["periodo"] else f"até {_data(hoje)}"
        linhas = [f"Parcelas {filtro['situacao']} (contas {rotulo_tipo}), {quando}: {len(linhas_db)} parcela(s)."]
        if pessoas or filtro["periodo"]:
            # Total calculado pelo banco, na primeira linha: o modelo não refaz a soma.
            de_quem = f" de {' / '.join(p.razao_social for p in pessoas)}" if pessoas else ""
            situacao = "" if filtro["periodo"] else f" {filtro['situacao']}"
            total = sum(p.valor_saldo for p, _ in linhas_db)
            linhas.insert(0, f"**Total das parcelas{situacao}{de_quem} {quando}: {_moeda(total)} "
                             f"({len(linhas_db)} parcela(s))**")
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
        resultado["busca"] = (f"parcelas {filtro['situacao']}" + (" por vencimento" if filtro["periodo"] else "")
                              + (" por pessoa" if pessoas else ""))
        return resultado

    @staticmethod
    def _pessoas_citadas(session, pessoa, pergunta):
        """Pessoas da pergunta: pelo CPF/CNPJ, pelo nome entre aspas ou, sem eles, pelo nome cadastrado
        que aparece no texto ("do faturado BELTRANO DE SOUZA")."""
        if pessoa["documento"]:
            achadas = session.query(Pessoa).filter(sem_mascara(Pessoa.documento) == pessoa["documento"]).all()
            if achadas:
                return achadas
        if pessoa["nome"]:
            nome = pessoa["nome"].upper()
            exatas = session.query(Pessoa).filter(or_(func.upper(Pessoa.razao_social) == nome,
                                                      func.upper(Pessoa.nome_fantasia) == nome)).all()
            return exatas or session.query(Pessoa).filter(or_(
                Pessoa.razao_social.ilike(f"%{pessoa['nome']}%"), Pessoa.nome_fantasia.ilike(f"%{pessoa['nome']}%"))).all()
        if pessoa["documento"]:
            return []
        texto = " " + " ".join(re.findall(r"[a-z0-9]+", _sem_acento(pergunta))) + " "
        candidatas = []
        for p in session.query(Pessoa).all():
            for nome in (p.razao_social, p.nome_fantasia):
                chave = " ".join(re.findall(r"[a-z0-9]+", _sem_acento(nome or "")))
                if len(chave) >= 4 and f" {chave} " in texto:
                    candidatas.append((len(chave), p))
                    break
        if not candidatas:
            return []
        maior = max(tamanho for tamanho, _ in candidatas)
        return [p for tamanho, p in candidatas if tamanho == maior]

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
        for termo in list(termos):
            termos |= SINONIMOS.get(termo, set())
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
        atualizados_agora = 0
        if 0 < len(pendentes) + len(removidos) <= LOTE_EMBEDDING and prazo - time.monotonic() > 25:
            # Poucas notas pendentes: indexa agora (~1 s), sem depender da indexação em segundo plano.
            try:
                atualizados_agora = self._sincronizar_indice(
                    session, prazo=min(prazo, time.monotonic() + 8), esperar=False)["atualizados_agora"]
            except Exception as erro:  # índice ocupado ou Gemini indisponível: segue com o índice atual
                session.rollback()
                logger.warning("Indexação durante a consulta não concluída (%s)", type(erro).__name__)
            movimentos, existentes, textos, _, pendentes, removidos = self._estado_indice(session)
        ids_pendentes = {m.id_movimento_contas for m in pendentes}
        indice = []
        for m in movimentos:
            mid = m.id_movimento_contas
            if mid not in ids_pendentes:
                indice.append((m, self._texto_movimento(m), _ler_vetor(existentes[mid])))
        info = {"total_indexados": len(indice), "atualizados_agora": atualizados_agora, "removidos_agora": 0,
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
            combinados[mid] = por_id.get(mid) or {"movimento": m, "texto": self._texto_movimento(m)}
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
        textos = {m.id_movimento_contas: self._texto_movimento(m, para_indice=True) for m in movimentos}
        hashes = {mid: _hash(t) for mid, t in textos.items()}
        # Vetores gravados antes desta versão usam o texto com a situação do dia: continuam válidos
        # enquanto esse texto não mudar; quando mudar, a nota é revetorizada uma única vez.
        hashes_antigos = {m.id_movimento_contas: _hash(self._texto_movimento(m)) for m in movimentos}
        pendentes = [
            m for m in movimentos
            if m.id_movimento_contas not in existentes
            or existentes[m.id_movimento_contas].hash_texto not in (
                hashes[m.id_movimento_contas], hashes_antigos[m.id_movimento_contas])
            or existentes[m.id_movimento_contas].modelo != MODELO_EMBEDDING
            or _ler_vetor(existentes[m.id_movimento_contas]) is None
        ]
        removidos = [emb for mid, emb in existentes.items() if mid not in textos]
        return movimentos, existentes, textos, hashes, pendentes, removidos

    def _sincronizar_indice(self, session: Session, prazo=None, esperar=True) -> Dict[str, int]:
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
            self._travar_indice(session, esperar)
            ativos = session.query(MovimentoContas.id_movimento_contas).filter_by(status="ativo")
            excluidos = session.query(RagEmbedding).filter(
                RagEmbedding.id_movimento_contas.in_(ids_removidos),
                ~RagEmbedding.id_movimento_contas.in_(ativos),
            ).delete(synchronize_session=False)
            session.commit()
        enviados = []  # (instante, quantidade) dos lotes do último minuto
        for inicio in range(0, len(ids), LOTE_EMBEDDING):
            lote = ids[inicio:inicio + LOTE_EMBEDDING]
            if not self.db_session:
                session.rollback()
            agora = time.monotonic()
            enviados = [(t, n) for t, n in enviados if agora - t < 60]
            if enviados and sum(n for _, n in enviados) + len(lote) > EMBEDDINGS_POR_MINUTO:
                time.sleep(max(0.0, 60 - (agora - enviados[0][0])) + 0.5)
                enviados = []
            enviados.append((time.monotonic(), len(lote)))
            vetores = self._embed([textos[mid] for mid in lote], "RETRIEVAL_DOCUMENT", prazo)
            self._travar_indice(session, esperar)
            atuais = self._consulta_ativos(session).filter(MovimentoContas.id_movimento_contas.in_(lote)).populate_existing()
            por_id = {m.id_movimento_contas: self._texto_movimento(m, para_indice=True) for m in atuais}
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
    def _travar_indice(session, esperar=True):
        if session.get_bind().dialect.name != "postgresql":
            return
        if esperar:
            session.execute(text("SELECT pg_advisory_xact_lock(:chave)"), {"chave": TRAVA_INDICE_PG})
        elif not session.execute(text("SELECT pg_try_advisory_xact_lock(:chave)"), {"chave": TRAVA_INDICE_PG}).scalar():
            raise IndiceOcupado()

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
    def _texto_movimento(m: MovimentoContas, para_indice: bool = False) -> str:
        """Converte um lançamento em texto estruturado (usado no prompt e no embedding).

        Com para_indice=True, a parcela leva a situação gravada no banco ("aberta"), e não a
        calculada pela data de hoje ("vencida"). Assim o texto vetorizado não muda sozinho
        quando uma parcela vence, e a nota não volta a ficar pendente no índice a cada dia."""
        hoje = date.today()
        natureza = "Contas a Pagar" if m.tipo == "Despesa" else "Contas a Receber"
        # Ordem fixa: o PostgreSQL não garante a ordem das relações, e um texto que muda de ordem
        # muda o hash e deixa a nota eternamente pendente no índice vetorial.
        classificacoes = "; ".join(sorted(
            c.classificacao.descricao for c in m.classificacoes_associadas if c.classificacao
        )) or "sem classificação"

        parcelas = []
        for p in sorted(m.parcelas, key=lambda p: (p.data_vencimento or date.max, p.id_parcela or 0)):
            situacao = p.status
            if not para_indice and p.status == "aberta" and p.data_vencimento and p.data_vencimento < hoje:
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
            *(Agent3._texto_item(item) for item in sorted(m.itens, key=lambda i: i.id or 0)),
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

    @staticmethod
    def _maiores_lancamentos(session: Session, quantidade: int = 5) -> str:
        """Maiores compras e vendas de todo o banco (para "qual a maior venda/compra")."""
        blocos = []
        for tipo, rotulo in (("Despesa", "Maiores compras"), ("Receita", "Maiores vendas")):
            notas = (session.query(MovimentoContas).options(selectinload(MovimentoContas.emitente))
                     .filter(MovimentoContas.status == "ativo", MovimentoContas.tipo == tipo)
                     .order_by(MovimentoContas.valor_total.desc()).limit(quantidade).all())
            if notas:
                blocos.append(f"{rotulo}:\n" + "\n".join(
                    f"- Lançamento #{m.id_movimento_contas}, NF {m.numero_nota_fiscal or 'sem número'}, "
                    f"{_nome_pessoa(m.emitente)}, {_data(m.data_emissao)}, {_moeda(m.valor_total)}: "
                    f"{(m.descricao_produtos or '').replace(chr(10), '; ')[:120]}"
                    for m in notas))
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
            f"Maiores lançamentos (todos os lançamentos ativos):\n{self._maiores_lancamentos(session)}\n\n"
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
        chave = (self.api_key or "")[-8:]
        disponiveis = [m for m in MODELOS_GERACAO if _MODELOS_ESGOTADOS.get((chave, m), 0) <= time.monotonic()]
        for modelo in disponiveis or MODELOS_GERACAO[-1:]:
            try:
                response = _com_retentativa(lambda timeout: self.client.models.generate_content(
                    model=modelo, contents=prompt,
                    config=config.model_copy(update={"http_options": types.HttpOptions(timeout=timeout)}),
                ), tentativas=1, prazo=prazo, timeout_ms=TIMEOUT_GERACAO_MS)
            except (genai_errors.APIError, TimeoutError, ConnectionError, httpx.TransportError) as e:
                logger.warning("Falha de geração no Gemini (modelo=%s, erro=%s, código=%s)",
                               modelo, type(e).__name__, getattr(e, "code", None))
                if _chave_invalida(e):
                    raise
                if isinstance(e, genai_errors.APIError) and e.code == 429:
                    # Pula este modelo nas próximas perguntas em vez de gastar tempo com ele.
                    pausa = PAUSA_COTA_DIARIA if _cota_diaria(e) else PAUSA_COTA_MINUTO
                    _MODELOS_ESGOTADOS[(chave, modelo)] = time.monotonic() + pausa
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
