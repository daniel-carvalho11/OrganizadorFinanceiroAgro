"""Agent3 (RAG simples e RAG com embeddings) e a rota /api/rag/consulta, com o Gemini simulado."""
import unicodedata
from types import SimpleNamespace

import pytest

from agents.agent3 import agent_RAG
from agents.agent3 import Agent3
from models import RagEmbedding
from database import SessionLocal

VOCABULARIO = ["diesel", "combustivel", "trator", "peca", "rolamento", "soja", "milho", "venda", "semente", "adubo"]


def _normalizar(texto):
    sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return sem_acento.replace("pecas", "peca").replace("combustiveis", "combustivel")


class GeminiFalso:
    """Imita client.models: embeddings por contagem de palavras e geração que devolve o prompt."""

    def __init__(self):
        self.textos_vetorizados = []
        self.prompts = []
        self.models = self

    def embed_content(self, model, contents, config):
        self.textos_vetorizados.extend(contents)
        vetores = []
        for texto in contents:
            t = _normalizar(texto)
            valores = [float(t.count(p)) for p in VOCABULARIO]
            valores.extend([0.01] * (config.output_dimensionality - len(valores)))
            vetores.append(SimpleNamespace(values=valores))
        return SimpleNamespace(embeddings=vetores)

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        return SimpleNamespace(text="Resposta gerada com base nos dados.")


@pytest.fixture
def gemini(monkeypatch):
    falso = GeminiFalso()
    monkeypatch.setattr(agent_RAG.genai, "Client", lambda api_key: falso)
    return falso


def _lancar(client, nf, emitente, produtos, valor=100, tipo="Despesa", data="2025-09-10", categorias=None):
    padrao = ["MANUTENÇÃO E OPERAÇÃO"] if tipo == "Despesa" else ["VENDA DE PRODUÇÃO AGRÍCOLA"]
    res = client.post("/api/movimentos", json={
        "tipo": tipo, "numero_nota_fiscal": nf, "valor_total": valor, "emitente_nome": emitente,
        "destinatario_nome": "Fazenda Boa Vista", "quantidade_parcelas": 1, "data_emissao": data,
        "descricao_produtos": produtos, "categorias": categorias or padrao,
    })
    assert res.status_code == 201, res.get_json()
    return res.get_json()["dados"]["id_movimento_contas"]


def test_rag_simples_limita_a_20_ativos_e_monta_prompt(client, gemini):
    ids = [_lancar(client, f"NF{i}", f"Fornecedor {i}", "Peças diversas", data=f"2025-01-{i + 1:02d}") for i in range(22)]
    client.patch(f"/api/movimentos/{ids[-1]}/status", json={"status": "inativo"})

    resultado = Agent3(api_key="teste").run_query("Quanto gastei com peças?", "simples")

    assert resultado["resposta"] == "Resposta gerada com base nos dados."
    assert len(resultado["fontes"]) == 20
    usados = [f["id_movimento_contas"] for f in resultado["fontes"]]
    assert ids[-1] not in usados                    # inativo fica fora
    assert usados[0] == ids[-2]                      # mais recente primeiro
    prompt = gemini.prompts[0]
    assert "Pergunta: Quanto gastei com peças\n" in prompt
    assert "Despesas (Contas a Pagar): 21 lançamentos ativos" in prompt
    assert gemini.textos_vetorizados == []           # modo simples não usa embeddings


def test_rag_embeddings_recupera_por_similaridade(client, gemini):
    id_diesel = _lancar(client, "1", "Posto Rio Verde", "Óleo diesel S10 para trator", valor=850)
    _lancar(client, "2", "Agro Sementes", "Semente de soja e adubo")
    _lancar(client, "3", "Cerealista", "Venda de milho", tipo="Receita")

    agente = Agent3(api_key="teste")
    assert agente.atualizar_indice()["atualizados_agora"] == 3
    resultado = agente.run_query("Quanto gastei de diesel?", "embeddings")

    assert resultado["fontes"][0]["id_movimento_contas"] == id_diesel
    assert resultado["fontes"][0]["similaridade"] > resultado["fontes"][1]["similaridade"]
    assert resultado["indice"] == {"total_indexados": 3, "atualizados_agora": 0, "removidos_agora": 0, "pendentes": 0}
    assert "busca semântica" in gemini.prompts[0]

    session = SessionLocal()
    assert session.query(RagEmbedding).count() == 3
    session.close()


@pytest.mark.parametrize("modo", ["simples", "embeddings"])
def test_perguntas_com_e_sem_interrogacao_usam_a_mesma_busca(client, gemini, modo):
    _lancar(client, "990.701.037", "Adubos Vereda Bronze", "Adubo NPK 20-05-20 e Composto orgânico",
            valor=1048.92, data="2026-10-19")
    _lancar(client, "990.701.041", "Cerealista Horizonte Bronze", "Soja em grãos e Milho em grãos",
            valor=808.89, tipo="Receita", data="2026-02-13")
    _lancar(client, "990.701.011", "Oficina Rotor Bronze", "Rolamento de rolos cônicos",
            valor=1248.48, data="2026-04-20")
    if modo == "embeddings":
        Agent3(api_key="teste").atualizar_indice()

    perguntas = [
        ("Quanto custou o Adubo NPK da NF 990.701.037", "990.701.037"),
        ("Quais notas incluem rolamento de rolos cônicos", "990.701.011"),
        ("Quais foram as vendas de soja", "990.701.041"),
    ]
    for pergunta, nf in perguntas:
        consultas = []
        for variante in (pergunta, f"{pergunta}?"):
            gemini.textos_vetorizados.clear()
            res = client.post("/api/rag/consulta", json={
                "pergunta": variante, "modo": modo, "api_key": "teste",
            })
            assert res.status_code == 200
            dados = res.get_json()
            assert dados["pergunta"] == variante
            assert dados["resposta"] == "Resposta gerada com base nos dados."
            fontes = [fonte["numero_nota_fiscal"] for fonte in dados["fontes"]]
            assert nf in fontes
            if modo == "embeddings":
                assert fontes[0] == nf
                assert gemini.textos_vetorizados == ([] if "NF " in pergunta else [pergunta])
            consultas.append((fontes, gemini.prompts[-1]))
        assert consultas[0] == consultas[1]


def test_gasto_adubo_consulta_mes_inteiro_sem_chave(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "990.701.037", "Adubos Vereda Bronze", "Adubo NPK 20-05-20 e composto orgânico",
            valor=1048.92, data="2026-10-19")
    _lancar(client, "2", "Insumos", "Ureia", valor=100, data="2026-10-31")
    _lancar(client, "3", "Adubos Vereda Bronze", "Mangueira", data="2026-10-01")
    _lancar(client, "4", "Insumos", "NPK", data="2026-11-01")
    _lancar(client, "5", "Cliente", "Fertilizante", tipo="Receita", data="2026-10-02")
    inativo = _lancar(client, "6", "Insumos", "Adubo", data="2026-10-05")
    client.patch(f"/api/movimentos/{inativo}/status", json={"status": "inativo"})
    for modo in ("simples", "embeddings"):
        for produto in ("adudo", "adubo", "fertilizantes"):
            for final in ("", "?"):
                pergunta = f"Quanto gastei com {produto} em outubro de 2026{final}"
                res = client.post("/api/rag/consulta", json={"pergunta": pergunta, "modo": modo})
                assert res.status_code == 200
                dados = res.get_json()
                assert [f["numero_nota_fiscal"] for f in dados["fontes"]] == ["990.701.037", "2"]
                assert "R$ 1.148,92" in dados["resposta"] and "notas inteiras" in dados["resposta"]
                assert dados["modelo"] is None


def test_indice_vetorial_so_recalcula_o_que_mudou(client, gemini):
    id_a = _lancar(client, "1", "Posto", "Diesel")
    id_b = _lancar(client, "2", "Loja", "Rolamento")
    agente = Agent3(api_key="teste")

    agente.atualizar_indice()
    segunda = agente.run_query("diesel", "embeddings")
    assert segunda["indice"]["atualizados_agora"] == 0

    client.put(f"/api/movimentos/{id_b}", json={"descricao_produtos": "Rolamento e peças de trator"})
    client.patch(f"/api/movimentos/{id_a}/status", json={"status": "inativo"})
    assert agente.atualizar_indice() == {"total_indexados": 1, "atualizados_agora": 1, "removidos_agora": 1}
    terceira = agente.run_query("diesel", "embeddings")

    assert terceira["indice"]["pendentes"] == 0
    assert [f["id_movimento_contas"] for f in terceira["fontes"]] == [id_b]


def test_rota_identifica_falha_nos_embeddings_da_pergunta(client, gemini, monkeypatch):
    _lancar(client, "1", "Agro Sementes", "Adubo NPK")
    Agent3(api_key="teste").atualizar_indice()
    embed_original = gemini.embed_content

    def embed(model, contents, config):
        if config.task_type == "RETRIEVAL_QUERY":
            raise RuntimeError("400 INVALID_ARGUMENT")
        return embed_original(model, contents, config)

    monkeypatch.setattr(gemini, "embed_content", embed)
    resposta = client.post("/api/rag/consulta", json={
        "pergunta": "Qual nota inclui adubo NPK?",
        "modo": "embeddings",
        "api_key": "teste",
    })

    assert resposta.status_code == 500
    assert resposta.get_json()["message"] == "Falha ao gerar embeddings da pergunta pelo Gemini."


def test_sem_lancamentos_nao_chama_o_modelo(gemini):
    resultado = Agent3(api_key="teste").run_query("Quais contas estão vencidas?", "embeddings")
    assert resultado["fontes"] == []
    assert "Não há lançamentos ativos" in resultado["resposta"]
    assert gemini.prompts == []


def test_rota_rag_consulta(client, gemini):
    _lancar(client, "1", "Posto", "Diesel")

    res = client.post("/api/rag/consulta", json={"pergunta": "Gastos com diesel?", "modo": "embeddings", "api_key": "teste"})
    corpo = res.get_json()
    assert res.status_code == 200, corpo
    assert corpo["status"] == "success" and corpo["modo"] == "embeddings"
    assert corpo["resposta"] and len(corpo["fontes"]) == 1
    assert corpo["busca"] == "textual" and corpo["indice"]["pendentes"] == 1
    assert gemini.textos_vetorizados == []


def test_indice_parcial_inclui_nota_pendente_por_texto(client, gemini):
    _lancar(client, "1", "Posto", "Diesel")
    agente = Agent3(api_key="teste")
    agente.atualizar_indice()
    _lancar(client, "2", "Fornecedor", "Adubo NPK")
    gemini.textos_vetorizados.clear()

    resultado = agente.run_query("Quais notas incluem adubo NPK", "embeddings")

    assert resultado["busca"] == "semântica e textual"
    assert resultado["indice"]["pendentes"] == 1
    assert resultado["fontes"][0]["numero_nota_fiscal"] == "2"
    assert gemini.textos_vetorizados == ["Quais notas incluem adubo NPK"]


def test_nf_antiga_limita_contexto_a_nota_referenciada(client, gemini):
    _lancar(client, "000.084.682", "Fornecedor antigo", "Adubo NPK", data="2025-01-01")
    for i in range(21):
        _lancar(client, str(i + 100), f"Fornecedor {i}", "Diesel", data="2026-01-01")
    resposta = Agent3(api_key="teste").run_query("Quais produtos da NF 84682?", "embeddings")
    assert [fonte["numero_nota_fiscal"] for fonte in resposta["fontes"]] == ["000.084.682"]
    assert gemini.textos_vetorizados == []
    assert "Resumo geral do banco" not in gemini.prompts[-1]
    gemini.prompts.clear()
    total = Agent3(api_key="teste").run_query("Qual o valor total da NF 84682?", "embeddings")
    assert "NF 000.084.682" in total["resposta"] and "R$ 100,00" in total["resposta"]
    assert gemini.textos_vetorizados == [] and gemini.prompts == []


def test_prazo_compartilhado_impede_novas_tentativas(monkeypatch):
    tempos = iter([10.0, 14.5])
    monkeypatch.setattr(agent_RAG.time, "monotonic", lambda: next(tempos))
    chamadas = []

    def chamar(timeout):
        chamadas.append(timeout)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        agent_RAG._com_retentativa(chamar, prazo=15)
    assert chamadas == [5000]


@pytest.mark.parametrize("corpo, mensagem", [
    ({"pergunta": "", "api_key": "teste"}, "Digite uma pergunta"),
    ({"pergunta": "?", "api_key": "teste"}, "Digite uma pergunta"),
    ({"pergunta": "Oi", "modo": "vetorial", "api_key": "teste"}, "Modo de busca inválido"),
    (["Oi"], "Envie um objeto JSON"),
    ({"pergunta": 42}, "devem ser textos"),
])
def test_rota_rag_valida_entrada(client, gemini, corpo, mensagem):
    res = client.post("/api/rag/consulta", json=corpo)
    assert res.status_code == 400
    assert mensagem in res.get_json()["message"]


def test_rota_rag_sem_chave(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = client.post("/api/rag/consulta", json={"pergunta": "Oi"})
    assert res.status_code == 400
    assert "GEMINI_API_KEY" in res.get_json()["message"]


def test_tela_principal_tem_categoria_de_pesquisa_rag(client):
    res = client.get("/")
    html = res.get_data(as_text=True)
    assert res.status_code == 200
    assert 'name="categoriaPesquisa" value="embeddings"' in html and 'id="ragPainel"' in html


def test_contexto_separa_compras_e_vendas_com_subtotais(client, gemini):
    _lancar(client, "1", "Posto", "Diesel", valor=850)
    _lancar(client, "2", "Loja", "Rolamento", valor=150)
    _lancar(client, "3", "Cerealista", "Venda de soja", valor=5000, tipo="Receita")

    Agent3(api_key="teste").run_query("Resumo de compras e vendas", "simples")
    prompt = gemini.prompts[0]

    compras = prompt.index("=== COMPRAS (Despesas / Contas a Pagar): 2 lançamento(s), subtotal R$ 1.000,00 ===")
    vendas = prompt.index("=== VENDAS (Receitas / Contas a Receber): 1 lançamento(s), subtotal R$ 5.000,00 ===")
    assert compras < prompt.index("Posto", compras) < vendas < prompt.index("Cerealista", vendas)
    assert "compras R$ 1.000,00 | vendas R$ 5.000,00 | saldo (vendas - compras) R$ 4.000,00" in prompt


def test_contexto_traz_totais_sql_por_categoria_e_pessoa(client, gemini):
    _lancar(client, "1", "Posto", "Diesel", valor=850)
    _lancar(client, "2", "Posto", "Gasolina", valor=150)
    _lancar(client, "3", "Agro Sementes", "Semente", valor=400, categorias=["INSUMOS AGRÍCOLAS"])

    Agent3(api_key="teste").run_query("Quanto gastei por fornecedor?", "simples")
    prompt = gemini.prompts[0]

    assert "- Despesa | MANUTENÇÃO E OPERAÇÃO: 2 lançamento(s), total R$ 1.000,00" in prompt
    assert "- Despesa | INSUMOS AGRÍCOLAS: 1 lançamento(s), total R$ 400,00" in prompt
    assert "- Posto: 2 lançamento(s), total R$ 1.000,00" in prompt


def test_selecao_dinamica_respeita_minimo_e_maximo():
    from agents.agent3.agent_RAG import MAX_K, MIN_K
    proximos = [{"similaridade": 0.90 - i * 0.001} for i in range(50)]
    assert len(Agent3._selecionar_relevantes(proximos)) == MAX_K
    distantes = [{"similaridade": 0.90 - i * 0.05} for i in range(50)]
    assert len(Agent3._selecionar_relevantes(distantes)) == MIN_K
    assert Agent3._selecionar_relevantes([]) == []


def test_retentativa_em_limite_de_uso_do_gemini(client, gemini, monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    _lancar(client, "1", "Posto", "Diesel")
    falhas = {"n": 0}
    gerar_original = gemini.generate_content

    def gerar(model, contents, config):
        assert config.thinking_config.thinking_level == "MINIMAL"
        assert config.thinking_config.thinking_budget is None
        if falhas["n"] < 1:
            falhas["n"] += 1
            raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        return gerar_original(model, contents, config)

    monkeypatch.setattr(gemini, "generate_content", gerar)
    resultado = Agent3(api_key="teste").run_query("diesel", "embeddings")
    assert resultado["resposta"] == "Resposta gerada com base nos dados." and falhas["n"] == 1


def test_limite_de_uso_persistente_vira_mensagem_amigavel(client, gemini, monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    _lancar(client, "1", "Posto", "Diesel")
    Agent3(api_key="teste").atualizar_indice()

    def embed(model, contents, config):
        raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    monkeypatch.setattr(gemini, "embed_content", embed)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "modo": "embeddings", "api_key": "teste"})
    assert res.status_code == 503
    assert "limite de uso" in res.get_json()["message"]


def test_fallback_indisponivel_preserva_erro_de_quota(client, gemini, monkeypatch):
    from google.genai import errors

    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    _lancar(client, "1", "Posto", "Diesel")
    modelo_principal = agent_RAG.MODELOS_GERACAO[0]

    def gerar(model, contents, config):
        codigo = 429 if model == modelo_principal else 404
        raise errors.ClientError(codigo, {"error": {"message": "Erro do provedor"}})

    monkeypatch.setattr(gemini, "generate_content", gerar)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "api_key": "teste"})
    assert res.status_code == 503
    assert "limite de uso" in res.get_json()["message"]


def test_resposta_truncada_usa_outro_modelo(client, gemini, monkeypatch):
    _lancar(client, "1", "Posto", "Diesel")
    principal, alternativa, *_ = agent_RAG.MODELOS_GERACAO

    def gerar(model, contents, config):
        if model == principal:
            return SimpleNamespace(text="Resposta cortada", candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")])
        return SimpleNamespace(text="Resposta completa")

    monkeypatch.setattr(gemini, "generate_content", gerar)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "modo": "embeddings", "api_key": "teste"})
    assert res.status_code == 200
    assert res.get_json()["modelo"] == alternativa
    assert res.get_json()["resposta"] == "Resposta completa"


@pytest.mark.parametrize("falha, status, mensagem, chamadas_esperadas", [
    ("chave", 400, "Chave do Gemini inválida", 1),
    ("bloqueio", 422, "bloqueou a geração", 1),
    ("timeout", 504, "excedeu o tempo", 2 * len(agent_RAG.MODELOS_GERACAO)),
    ("vazia", 502, "vazia ou incompleta", len(agent_RAG.MODELOS_GERACAO)),
])
def test_falhas_de_geracao_retornam_mensagem_e_status(
    client, gemini, monkeypatch, falha, status, mensagem, chamadas_esperadas,
):
    from google.genai import errors

    _lancar(client, "1", "Posto", "Diesel")
    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    chamadas = []

    def gerar(model, contents, config):
        chamadas.append(model)
        assert config.http_options.timeout == agent_RAG.TIMEOUT_GEMINI_MS
        if falha == "chave":
            raise errors.ClientError(400, {"error": {"details": [{"reason": "API_KEY_INVALID"}]}})
        if falha == "timeout":
            raise TimeoutError
        if falha == "bloqueio":
            return SimpleNamespace(text=None, prompt_feedback=SimpleNamespace(block_reason="SAFETY"))
        return SimpleNamespace(text=" ")

    monkeypatch.setattr(gemini, "generate_content", gerar)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "api_key": "teste"})
    assert res.status_code == status
    assert mensagem in res.get_json()["message"]
    assert len(chamadas) == chamadas_esperadas


def test_gravacao_agenda_indexacao_em_segundo_plano(client, monkeypatch):
    import main
    chamadas = []
    monkeypatch.setenv("GEMINI_API_KEY", "teste")
    monkeypatch.setitem(main.app.config, "TESTING", False)
    monkeypatch.setattr(main.threading, "Thread", lambda target, args, daemon: SimpleNamespace(start=lambda: chamadas.append(target)))
    monkeypatch.setitem(main._indexacao, "rodando", False)
    monkeypatch.setitem(main._indexacao, "pendente", False)

    _lancar(client, "1", "Posto", "Diesel")
    assert len(chamadas) == 1                       # lançamento novo agenda a indexação
    _lancar(client, "2", "Posto", "Gasolina")
    assert len(chamadas) == 1 and main._indexacao["pendente"]  # já rodando: só marca pendente
    client.get("/api/movimentos")
    assert len(chamadas) == 1                       # leitura não agenda nada
