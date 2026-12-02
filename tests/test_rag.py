"""Agent3 (RAG simples e RAG com embeddings) e a rota /api/rag/consulta, com o Gemini simulado."""
from datetime import date, timedelta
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


@pytest.fixture(autouse=True)
def modelos_com_cota(monkeypatch):
    """Cada teste começa sem modelos marcados como sem cota."""
    monkeypatch.setattr(agent_RAG, "_MODELOS_ESGOTADOS", {})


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

    resultado = Agent3(api_key="teste").run_query("Resuma minhas compras recentes", "simples")

    assert resultado["resposta"] == "Resposta gerada com base nos dados."
    assert len(resultado["fontes"]) == 20
    usados = [f["id_movimento_contas"] for f in resultado["fontes"]]
    assert ids[-1] not in usados                    # inativo fica fora
    assert usados[0] == ids[-2]                      # mais recente primeiro
    prompt = gemini.prompts[0]
    assert "Pergunta: Resuma minhas compras recentes\n" in prompt
    assert "Despesas (Contas a Pagar): 21 lançamentos ativos" in prompt
    assert gemini.textos_vetorizados == []           # modo simples não usa embeddings


def test_rag_embeddings_recupera_por_similaridade(client, gemini):
    id_diesel = _lancar(client, "1", "Posto Rio Verde", "Óleo diesel S10 para trator", valor=850)
    _lancar(client, "2", "Agro Sementes", "Semente de soja e adubo")
    _lancar(client, "3", "Cerealista", "Venda de milho", tipo="Receita")

    agente = Agent3(api_key="teste")
    assert agente.atualizar_indice()["atualizados_agora"] == 3
    resultado = agente.run_query("Resuma as compras de diesel", "embeddings")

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
            direta = pergunta.startswith(("Quanto custou", "Quais notas incluem"))
            assert (nf in dados["resposta"]) if direta else dados["resposta"].endswith("Resposta gerada com base nos dados.")
            fontes = [fonte["numero_nota_fiscal"] for fonte in dados["fontes"]]
            assert nf in fontes
            if modo == "embeddings":
                assert fontes[0] == nf
                assert gemini.textos_vetorizados == ([] if direta else [pergunta])
            consultas.append((fontes, dados["resposta"] if direta else gemini.prompts[-1]))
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
    # A nota pendente é indexada durante a própria consulta (poucas pendentes).
    assert corpo["busca"] == "semântica e textual"
    assert corpo["indice"]["pendentes"] == 0 and corpo["indice"]["atualizados_agora"] == 1


def test_indice_parcial_inclui_nota_pendente_por_texto(client, gemini):
    _lancar(client, "1", "Posto", "Diesel")
    agente = Agent3(api_key="teste")
    agente.atualizar_indice()
    _lancar(client, "2", "Fornecedor", "Adubo NPK")
    gemini.textos_vetorizados.clear()

    resultado = agente.run_query("Pesquisar adubo NPK", "embeddings")

    assert resultado["busca"] == "semântica e textual"
    assert resultado["indice"]["pendentes"] == 0 and resultado["indice"]["atualizados_agora"] == 1
    assert resultado["fontes"][0]["numero_nota_fiscal"] == "2"
    assert gemini.textos_vetorizados[-1] == "Pesquisar adubo NPK" and len(gemini.textos_vetorizados) == 2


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


def test_limite_de_uso_nos_embeddings_continua_pela_busca_textual(client, gemini, monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    id_diesel = _lancar(client, "1", "Posto", "Diesel")
    _lancar(client, "2", "Loja", "Rolamento")
    Agent3(api_key="teste").atualizar_indice()

    def embed(model, contents, config):
        raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    monkeypatch.setattr(gemini, "embed_content", embed)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "modo": "embeddings", "api_key": "teste"})
    dados = res.get_json()
    assert res.status_code == 200, dados
    assert dados["busca"] == "textual"                 # informa o método usado
    assert dados["fontes"][0]["id_movimento_contas"] == id_diesel


def test_sem_modelo_disponivel_devolve_os_dados_do_banco(client, gemini, monkeypatch):
    from google.genai import errors

    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    _lancar(client, "1", "Posto", "Diesel")
    modelo_principal = agent_RAG.MODELOS_GERACAO[0]

    def gerar(model, contents, config):
        codigo = 429 if model == modelo_principal else 404
        raise errors.ClientError(codigo, {"error": {"message": "Erro do provedor"}})

    monkeypatch.setattr(gemini, "generate_content", gerar)
    res = client.post("/api/rag/consulta", json={"pergunta": "diesel", "api_key": "teste"})
    assert res.status_code == 200
    dados = res.get_json()
    assert dados["sem_llm"] and dados["modelo"] is None
    assert dados["resposta"].startswith("O Gemini não respondeu a tempo")
    assert "Lançamento #1, NF 1, Posto" in dados["resposta"]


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
    ("timeout", 200, "não respondeu a tempo", len(agent_RAG.MODELOS_GERACAO)),
    ("vazia", 200, "não respondeu a tempo", len(agent_RAG.MODELOS_GERACAO)),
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
        assert config.http_options.timeout == agent_RAG.TIMEOUT_GERACAO_MS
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
    dados = res.get_json()
    assert mensagem in (dados["resposta"] if status == 200 else dados["message"])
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


@pytest.mark.parametrize("modo", ["simples", "embeddings"])
def test_consultas_completas_sem_chave(client, monkeypatch, modo):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for i in range(32):
        _lancar(client, str(i + 1), "Posto", "Diesel S10", valor=10, data="2026-10-01")
    _lancar(client, "100", "Cliente", "Diesel S10", valor=42, tipo="Receita", data="2026-10-31")
    _lancar(client, "200", "Posto", "Diesel S10", data="2026-11-01")
    agente = Agent3()
    compras = agente.run_query("Quanto gastei com diesel em outubro de 2026?", modo)
    assert len(compras["fontes"]) == 32 and "R$ 320,00" in compras["resposta"]
    vendas = agente.run_query("Quanto vendi de diesel em outubro de 2026", modo)
    assert len(vendas["fontes"]) == 1 and "R$ 42,00" in vendas["resposta"]
    assert len(agente.run_query("Quais notas incluem diesel S10?", modo)["fontes"]) == 34
    assert "R$ 42,00" in agente.run_query("Qual o total da NF 000.100?", modo)["resposta"]


def test_detalhes_danfe_sobrevivem_ate_consulta(client, nota_fiscal):
    nota_fiscal["itens"] = [
        {"descricao": "ROLAMENTO 6205", "quantidade": 2, "valorUnitario": 50.25, "valorTotal": 100.50},
        {"descricao": "BUCHA"},
    ]
    assert client.post("/api/confirmar-lancamento", json={"dados": nota_fiscal}).status_code == 200
    agente = Agent3()
    preco = agente.run_query("Quanto custou o rolamento da NF 84682?")["resposta"]
    assert "50,25" in preco and "R$ 100,50" in preco
    mensal = agente.run_query("Quanto gastei com rolamento em setembro de 2025")["resposta"]
    assert "R$ 100,50" in mensal and "R$ 350,00" in mensal
    assert "indisponível" in agente.run_query("Quanto custou a bucha da NF 84682")["resposta"]


def test_indice_retoma_do_lote_que_falhou(client, gemini, monkeypatch):
    monkeypatch.setattr(agent_RAG, "LOTE_EMBEDDING", 1)
    for nf in ("1", "2", "3"):
        _lancar(client, nf, "Posto", "Diesel")
    agente = Agent3(api_key="teste")
    embed = agente._embed
    chamadas = []

    def falhar_no_segundo(textos, tipo, prazo=None):
        chamadas.extend(textos)
        if len(chamadas) == 2:
            raise agent_RAG.ErroConsultaRAG("Quota", 503)
        return embed(textos, tipo, prazo)

    monkeypatch.setattr(agente, "_embed", falhar_no_segundo)
    with pytest.raises(agent_RAG.ErroConsultaRAG):
        agente.atualizar_indice()
    assert SessionLocal().query(RagEmbedding).count() == 1
    monkeypatch.setattr(agente, "_embed", embed)
    gemini.textos_vetorizados.clear()
    assert agente.atualizar_indice()["atualizados_agora"] == 2
    assert chamadas[0] not in gemini.textos_vetorizados


def test_busca_textual_apos_timeout_de_embedding(client, gemini, monkeypatch):
    _lancar(client, "1", "Oficina", "Correia dentada")
    agente = Agent3(api_key="teste")
    agente.atualizar_indice()

    def timeout(*args):
        raise agent_RAG.ErroConsultaRAG("Timeout", 504)

    monkeypatch.setattr(agente, "_embed", timeout)
    resposta = agente.run_query("Pesquisar correia", "embeddings")
    assert resposta["busca"] == "textual" and resposta["fontes"][0]["numero_nota_fiscal"] == "1"


@pytest.mark.parametrize("pergunta, esperado", [
    ("Quanto gastei com adubo em fevereiro/2026", ("Despesa", "adubo", date(2026, 2, 1), date(2026, 2, 28))),
    ("Quanto gastei com adubo no mês de fevereiro de 2026", ("Despesa", "adubo", date(2026, 2, 1), date(2026, 2, 28))),
    ("Quanto gastei com adubo em fev de 2026", ("Despesa", "adubo", date(2026, 2, 1), date(2026, 2, 28))),
    ("Quanto gastei em 10/2026", ("Despesa", None, date(2026, 10, 1), date(2026, 10, 31))),
    ("Quanto gastei com adubo em 2026", ("Despesa", "adubo", date(2026, 1, 1), date(2026, 12, 31))),
    ("Quanto recebi com arrendamento em abril de 2026", ("Receita", "arrendamento", date(2026, 4, 1), date(2026, 4, 30))),
    ("Quanto vendi de soja", ("Receita", "soja", None, None)),
    ("Quanto gastei com sementes de soja", ("Despesa", "sementes de soja", None, None)),
])
def test_interpreta_variacoes_de_pergunta_de_total(pergunta, esperado):
    r = agent_RAG.interpretar_pergunta_total(pergunta, hoje=date(2026, 11, 30))
    assert (r["tipo"], r["produto"], r["inicio"], r["fim"]) == esperado


@pytest.mark.parametrize("pergunta", ["Quanto gastei por fornecedor", "Qual fornecedor mais recebeu", "Resuma as compras"])
def test_perguntas_agrupadas_ou_abertas_seguem_para_o_gemini(pergunta):
    assert agent_RAG.interpretar_pergunta_total(pergunta) is None


def test_totais_por_periodo_somam_todas_as_notas_sem_chave(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for i in range(35):
        _lancar(client, f"{100 + i}", "Posto", "Diesel S10", valor=10, data=f"2026-{(i % 12) + 1:02d}-05")
    _lancar(client, "900", "Posto", "Diesel S10", valor=999, data="2025-06-05")      # fora do ano
    _lancar(client, "800", "Cliente", "Diesel S10", valor=777, tipo="Receita", data="2026-06-05")
    agente = Agent3()
    ano = agente.run_query("Quanto gastei com diesel em 2026?")
    assert len(ano["fontes"]) == 35 and "R$ 350,00" in ano["resposta"] and ano["busca"] == "produto e ano de emissão"
    mes = agente.run_query("Quanto gastei em junho/2026")
    assert len(mes["fontes"]) == 3 and "R$ 30,00" in mes["resposta"] and mes["busca"] == "mês de emissão"
    tudo = agente.run_query("Quanto gastei com diesel")
    assert len(tudo["fontes"]) == 36 and "R$ 1.349,00" in tudo["resposta"]


def test_parcelas_vencidas_e_por_vencimento_sem_chave(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "1", "Posto", "Diesel", valor=100, data="2020-01-10")          # vence em 2020: vencida
    _lancar(client, "2", "Cliente", "Soja", valor=200, tipo="Receita", data="2020-01-10")
    futura = (date.today().replace(day=1) + timedelta(days=62)).replace(day=10)
    _lancar(client, "3", "Posto", "Diesel", valor=50, data=futura.isoformat())
    agente = Agent3()
    pagar = agente.run_query("Quais contas a pagar estão vencidas?")
    assert pagar["busca"] == "parcelas vencidas" and "R$ 100,00" in pagar["resposta"] and len(pagar["fontes"]) == 1
    todas = agente.run_query("Tenho boletos atrasados?")
    assert "Subtotal contas a pagar: R$ 100,00" in todas["resposta"]
    assert "Subtotal contas a receber: R$ 200,00" in todas["resposta"]
    mes = f"{agent_RAG.MESES[futura.month - 1]} de {futura.year}"
    vencimento = agente.run_query(f"Quais contas vencem em {mes}?")
    assert vencimento["busca"] == "parcelas em aberto por vencimento" and len(vencimento["fontes"]) == 1


@pytest.mark.parametrize("pergunta, papel, documento, nome, inicio", [
    ('Qual o valor total das parcelas que vencerão a partir de outubro de 2025 do faturado "BELTRANO DE SOUZA"',
     "destinatario", None, "BELTRANO DE SOUZA", date(2025, 10, 1)),
    ("Quanto o faturado 123.456.789-09 tem de parcelas que vão vencer a partir de 10/2025",
     "destinatario", "12345678909", None, date(2025, 10, 1)),
    ("Parcelas do fornecedor 12.345.678/0001-95 desde 15/10/2025",
     "emitente", "12345678000195", None, date(2025, 10, 15)),
    ("Quais parcelas do cliente 'Cerealista' vencerá em outubro de 2025",
     "emitente", None, "Cerealista", date(2025, 10, 1)),
])
def test_interpreta_parcelas_por_pessoa(pergunta, papel, documento, nome, inicio):
    r = agent_RAG.interpretar_pergunta_parcelas(pergunta, hoje=date(2026, 11, 30))
    assert r["pessoa"] == {"documento": documento, "nome": nome, "papel": papel}
    assert r["inicio"] == inicio and r["situacao"] == "em aberto"


def test_a_partir_de_nao_tem_data_final():
    r = agent_RAG.interpretar_pergunta_parcelas("Parcelas a pagar a partir de outubro de 2025", hoje=date(2026, 11, 30))
    assert r["inicio"] == date(2025, 10, 1) and r["fim"] is None and r["periodo"] == "a partir de 01/10/2025"
    assert r["pessoa"] is None


def _lancar_faturado(client, nf, valor, data, faturado, documento, tipo="Despesa", emitente="Posto"):
    res = client.post("/api/movimentos", json={
        "tipo": tipo, "numero_nota_fiscal": nf, "valor_total": valor, "emitente_nome": emitente,
        "destinatario_nome": faturado, "destinatario_documento": documento, "quantidade_parcelas": 1,
        "data_emissao": data, "descricao_produtos": "Diesel",
        "categorias": ["MANUTENÇÃO E OPERAÇÃO"] if tipo == "Despesa" else ["VENDA DE PRODUÇÃO AGRÍCOLA"],
    })
    assert res.status_code == 201, res.get_json()


@pytest.mark.parametrize("modo", ["simples", "embeddings"])
def test_parcelas_do_faturado_a_partir_de_um_mes_sem_chave(client, monkeypatch, modo):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # A parcela única vence um dia depois da emissão.
    _lancar_faturado(client, "1", 1000, "2025-10-05", "BELTRANO DE SOUZA", "123.456.789-09")
    _lancar_faturado(client, "2", 500.50, "2026-03-10", "BELTRANO DE SOUZA", "123.456.789-09")
    _lancar_faturado(client, "3", 300, "2025-12-01", "BELTRANO DE SOUZA", "123.456.789-09",
                     tipo="Receita", emitente="Cerealista")
    _lancar_faturado(client, "4", 9999, "2025-09-10", "BELTRANO DE SOUZA", "123.456.789-09")  # vence antes
    _lancar_faturado(client, "5", 7777, "2025-11-10", "CICLANO DA SILVA", "987.654.321-00")    # outro faturado
    agente = Agent3()
    esperado = ("**Total das parcelas de BELTRANO DE SOUZA com vencimento a partir de 01/10/2025: "
                "R$ 1.800,50 (3 parcela(s))**")
    perguntas = [
        'Qual o valor total das parcelas que vencerão a partir de outubro de 2025 do faturado "BELTRANO DE SOUZA"?',
        "Qual o total das parcelas do faturado BELTRANO DE SOUZA, CPF 12345678909, que vão vencer a partir de 10/2025?",
        "Parcelas do faturado BELTRANO DE SOUZA a partir de outubro de 2025",
    ]
    for pergunta in perguntas:
        r = agente.run_query(pergunta, modo)
        assert r["resposta"].startswith(esperado), r["resposta"]
        assert "Contas a pagar:" in r["resposta"] and "Contas a receber:" in r["resposta"]
        assert sorted(f["numero_nota_fiscal"] for f in r["fontes"]) == ["1", "2", "3"]
        assert r["busca"] == "parcelas em aberto por vencimento por pessoa"


def test_faturado_fora_do_cadastro_avisa(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar_faturado(client, "1", 1000, "2025-10-05", "BELTRANO DE SOUZA", "123.456.789-09")
    agente = Agent3()
    r = agente.run_query('Parcelas que vencerão a partir de outubro de 2025 do faturado "FULANO DE TAL"')
    assert "Não encontrei FULANO DE TAL no cadastro" in r["resposta"] and r["fontes"] == []
    r = agente.run_query("Parcelas que vencerão a partir de outubro de 2025 do faturado FULANO DE TAL")
    assert "Não identifiquei o faturado" in r["resposta"] and r["fontes"] == []


@pytest.mark.parametrize("pergunta, tipos, inicio", [
    ("Quanto gastei no mês de outubro e quanto recebi", ["Despesa", "Receita"], date(2026, 10, 1)),
    ("Quanto gastei e quanto vendi em setembro de 2026", ["Despesa", "Receita"], date(2026, 9, 1)),
    ("Qual foi meu saldo em agosto", ["Despesa", "Receita"], date(2026, 8, 1)),
    ("Quais foram minhas compras de outubro", ["Despesa"], date(2026, 10, 1)),
    ("Quais foram as vendas de dezembro", ["Receita"], date(2025, 12, 1)),   # mês futuro: ano anterior
    ("Resumo de out/2025", ["Despesa", "Receita"], date(2025, 10, 1)),
])
def test_interpreta_perguntas_de_periodo(pergunta, tipos, inicio):
    r = agent_RAG.interpretar_pergunta_periodo(pergunta, hoje=date(2026, 11, 30))
    assert r["tipos"] == tipos and r["inicio"] == inicio


@pytest.mark.parametrize("pergunta", ["Quanto gastei com adubo", "Quem é meu maior fornecedor", "Tenho um set de chaves"])
def test_sem_periodo_nao_vira_resumo(pergunta):
    assert agent_RAG.interpretar_pergunta_periodo(pergunta, hoje=date(2026, 11, 30)) is None


def test_resumo_do_periodo_compras_vendas_e_saldo_sem_chave(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "1", "Posto", "Diesel", valor=300, data="2026-10-05")
    _lancar(client, "2", "Loja", "Peças", valor=200, data="2026-10-20")
    _lancar(client, "3", "Posto", "Diesel", valor=999, data="2026-09-30")              # outro mês
    _lancar(client, "4", "Cerealista", "Soja", valor=1000, tipo="Receita", data="2026-10-15")
    r = Agent3().run_query("Quanto gastei no mês de outubro de 2026 e quanto recebi?")
    assert r["busca"] == "resumo do período de emissão" and len(r["fontes"]) == 3
    assert "gastou R$ 500,00 em compras e vendeu R$ 1.000,00, com saldo de R$ 500,00" in r["resposta"]
    negativo = Agent3().run_query("Qual meu saldo em setembro de 2026")
    assert "-R$ 999,00" in negativo["resposta"]


def test_pergunta_aberta_com_periodo_so_envia_notas_do_periodo(client, gemini):
    _lancar(client, "1", "Posto", "Diesel", data="2026-10-05")
    _lancar(client, "2", "Loja", "Peças", data="2026-03-05")
    r = Agent3(api_key="teste").run_query("Quais fornecedores aparecem em outubro de 2026?")
    assert [f["numero_nota_fiscal"] for f in r["fontes"]] == ["1"]


def test_cota_diaria_esgotada_pula_o_modelo_nas_proximas_perguntas(client, gemini, monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(agent_RAG, "ESPERA_INICIAL", 0)
    monkeypatch.setattr(agent_RAG, "_MODELOS_ESGOTADOS", {})
    _lancar(client, "1", "Posto", "Diesel")
    principal = agent_RAG.MODELOS_GERACAO[0]
    chamadas = []
    gerar_original = gemini.generate_content

    def gerar(model, contents, config):
        chamadas.append(model)
        if model == principal:
            raise errors.ClientError(429, {"error": {"code": 429, "message": "quota",
                                                     "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})
        return gerar_original(model, contents, config)

    monkeypatch.setattr(gemini, "generate_content", gerar)
    agente = Agent3(api_key="teste")
    agente.run_query("Resuma as compras de diesel")
    assert chamadas.count(principal) == 1            # cota diária: sem nova tentativa
    chamadas.clear()
    assert agente.run_query("Resuma as compras de diesel")["modelo"] != principal
    assert principal not in chamadas                 # pulado na pergunta seguinte


def test_indexacao_espera_o_tempo_pedido_no_limite_por_minuto():
    from google.genai import errors
    erro = errors.ClientError(429, {"error": {"code": 429, "message": "Please retry in 5.9s."}})
    assert agent_RAG._espera_sugerida(erro) == 5.9
    assert not agent_RAG._cota_diaria(erro)


def test_busca_textual_usa_sinonimos_e_contexto_traz_maiores_lancamentos(client, gemini):
    _lancar(client, "1", "Nutrição Animal", "Sal mineral bovino 25 kg", valor=300)
    _lancar(client, "2", "Loja", "Parafuso", valor=50)
    _lancar(client, "3", "Cerealista", "Soja", valor=9000, tipo="Receita")
    r = Agent3(api_key="teste").run_query("O que comprei para o gado", "simples")
    assert r["fontes"][0]["numero_nota_fiscal"] == "1"
    assert "Maiores vendas:\n- Lançamento #3, NF 3, Cerealista" in gemini.prompts[0]


def test_gasto_com_maquinas_inclui_pecas_e_oficina(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "1", "Peças Trator", "Kit de buchas do trator", valor=500)
    _lancar(client, "2", "Oficina", "Correia para colheitadeira", valor=300)
    _lancar(client, "3", "Loja", "Arame farpado", valor=50)
    r = Agent3(api_key=None).run_query("Quanto gastei com máquinas", "simples")
    assert {f["numero_nota_fiscal"] for f in r["fontes"]} == {"1", "2"}
    assert "R$ 800,00" in r["resposta"]


def test_produto_inexistente_avisa_e_sugere_produtos(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "1", "Loja", "Arame farpado", valor=50)
    r = Agent3(api_key=None).run_query("Quanto gastei com caminhão", "simples")
    assert r["resposta"].startswith("Não encontrei nenhuma nota com caminhão")
    assert "- Arame farpado" in r["resposta"]
    assert r["fontes"] == []


def test_fontes_trazem_primeiro_os_lancamentos_citados(client, gemini, monkeypatch):
    for i in range(3):
        _lancar(client, str(i + 1), "Loja", "Parafuso", valor=10)
    venda = _lancar(client, "9", "Cerealista", "Soja", valor=9000, tipo="Receita", data="2020-01-01")
    monkeypatch.setattr(gemini, "generate_content",
                        lambda model, contents, config: SimpleNamespace(text=f"A maior venda foi o Lançamento #{venda}."))
    r = Agent3(api_key="teste").run_query("Qual foi minha maior venda", "simples")
    assert r["fontes"][0]["id_movimento_contas"] == venda and r["fontes"][0]["citado"]
    assert sum(1 for f in r["fontes"] if f.get("citado")) == 1


def test_prompt_pede_resposta_direta():
    assert "Nunca comece dizendo que os dados são insuficientes" in agent_RAG.SYSTEM_INSTRUCTION


def test_parcela_que_vence_nao_desatualiza_o_indice(client, gemini, monkeypatch):
    from datetime import date
    _lancar(client, "1", "Posto", "Diesel", data="2026-01-10")  # vencimento 30 dias depois
    agente = Agent3(api_key="teste")

    class Data(date):
        dia = date(2026, 1, 15)

        @classmethod
        def today(cls):
            return cls.dia

    monkeypatch.setattr(agent_RAG, "date", Data)
    agente.atualizar_indice()
    with agent_RAG.SessionLocal() as s:
        assert agente._estado_indice(s)[4] == []
        Data.dia = date(2026, 3, 1)  # a parcela passou a estar vencida
        assert agente._estado_indice(s)[4] == []
        assert "(vencida)" in agente._texto_movimento(agente._consulta_ativos(s).first())


def test_total_por_produto_ignora_artigos_local_e_plural(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _lancar(client, "1", "Auto Peças", "Pneu para caminhão", valor=500)
    _lancar(client, "2", "Auto Peças", "Lona de freio para caminhão", valor=200)
    _lancar(client, "3", "Seguros", "Seguro da caminhonete da fazenda", valor=90)
    for pergunta in ("Quanto gastei com o caminhão da fazenda", "Quanto gastei com caminhões"):
        r = Agent3(api_key=None).run_query(pergunta, "simples")
        assert {f["numero_nota_fiscal"] for f in r["fontes"]} == {"1", "2"}, pergunta
        assert "R$ 700,00" in r["resposta"]


@pytest.mark.parametrize("pergunta, notas", [
    ("Quanto gastei com combustível", {"1", "2"}),
    ("Quanto gastei com defensivos", {"3"}),
    ("Quanto gastei com EPI", {"4"}),
    ("Quanto gastei com vacinas para o gado", {"5"}),
    ("Quanto gastei com peças do trator", {"6"}),
])
def test_total_com_palavra_generica_soma_o_grupo(client, monkeypatch, pergunta, notas):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for nf, produto in (("1", "Gasolina comum (litro)"), ("2", "Arla 32 (balde 20 L)"), ("3", "Herbicida glifosato"),
                        ("4", "Botina de segurança"), ("5", "Vacina contra febre aftosa"), ("6", "Kit de buchas do trator"),
                        ("7", "Esterco bovino curtido")):
        _lancar(client, nf, f"Fornecedor {nf}", produto)
    r = Agent3(api_key=None).run_query(pergunta, "simples")
    assert {f["numero_nota_fiscal"] for f in r["fontes"]} == notas


def test_gastos_com_produto_entrega_todas_as_notas_e_soma_so_despesas(client, gemini, monkeypatch):
    ids = [_lancar(client, str(i), "Posto", "Arla 32 (balde 20 L)", valor=10 * i) for i in range(1, 4)]
    for i in range(4, 30):
        _lancar(client, str(i), "Loja", "Parafuso", valor=1)
    frete = _lancar(client, "99", "Vizinho", "Frete com caminhão próprio", valor=500, tipo="Receita")
    citar = " ".join(f"#{i}" for i in ids + [frete])
    monkeypatch.setattr(gemini, "generate_content",
                        lambda model, contents, config: SimpleNamespace(text=f"Lançamentos {citar}."))
    r = Agent3(api_key="teste").run_query("Quais foram meus gastos com combustível?", "simples")
    assert r["resposta"].startswith("**Total gasto com combustível: R$ 60,00 (3 lançamento(s))**")
    assert "Total recebido" not in r["resposta"]
    assert {f["id_movimento_contas"] for f in r["fontes"] if f.get("citado")} == set(ids)


def test_nota_extra_citada_pelo_modelo_nao_entra_no_total(client, gemini, monkeypatch):
    pneu = _lancar(client, "1", "Auto Peças", "Pneu para caminhão", valor=1000)
    lona = _lancar(client, "2", "Auto Peças", "Lona de freio para caminhão", valor=200)
    colheita = _lancar(client, "3", "Serviços", "Serviço de colheita de soja", valor=1427.52)
    monkeypatch.setattr(gemini, "generate_content", lambda model, contents, config: SimpleNamespace(
        text=f"Gastos: Lançamento #{pneu}, Lançamento #{colheita}."))
    for modo in ("simples", "embeddings"):
        r = Agent3(api_key="teste").run_query("Quais foram meus gastos com o caminhão da fazenda?", modo)
        assert r["resposta"].startswith("**Total gasto com o caminhão da fazenda: R$ 1.200,00 (2 lançamento(s))**")
        citados = {f["id_movimento_contas"] for f in r["fontes"] if f.get("citado")}
        assert citados == {pneu, lona}
    assert "Notas confirmadas no banco que citam" in gemini.prompts[-1] if gemini.prompts else True


def test_consulta_nao_espera_indexacao_em_andamento(client, gemini, monkeypatch):
    _lancar(client, "1", "Posto", "Diesel")
    agente = Agent3(api_key="teste")

    def ocupado(session, esperar=True):
        raise agent_RAG.IndiceOcupado()

    monkeypatch.setattr(agent_RAG.Agent3, "_travar_indice", staticmethod(ocupado))
    r = agente.run_query("Gastos com diesel", "embeddings")
    assert r["indice"]["pendentes"] == 1 and r["fontes"]


def test_pergunta_de_maior_venda_nao_ganha_total_somado(client, gemini, monkeypatch):
    venda = _lancar(client, "1", "Cerealista", "Soja", valor=900, tipo="Receita")
    monkeypatch.setattr(gemini, "generate_content",
                        lambda model, contents, config: SimpleNamespace(text=f"A maior venda foi o Lançamento #{venda}."))
    r = Agent3(api_key="teste").run_query("Qual foi minha maior venda?", "simples")
    assert r["resposta"] == f"A maior venda foi o Lançamento #{venda}."


def test_texto_do_indice_nao_depende_da_ordem_das_categorias(client):
    _lancar(client, "1", "Seguradora", "Seguro do caminhão", categorias=["SEGUROS E PROTEÇÃO", "MANUTENÇÃO E OPERAÇÃO"])
    with agent_RAG.SessionLocal() as s:
        m = Agent3._consulta_ativos(s).first()
        antes = Agent3._texto_movimento(m, para_indice=True)
        m.classificacoes_associadas.reverse()
        assert Agent3._texto_movimento(m, para_indice=True) == antes
        s.rollback()
