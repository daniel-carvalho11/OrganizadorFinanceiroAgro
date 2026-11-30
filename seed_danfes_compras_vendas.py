"""Importa 73 notas fictícias de compras e vendas para testar a gestão financeira."""
import argparse
import os
from collections import Counter
from datetime import date, timedelta
from random import Random

# Cada catálogo contém a classificação, a contraparte e itens com preço-base em centavos.
COMPRAS = (
    ("INSUMOS AGRÍCOLAS", "Adubos Vereda Bronze", (("Adubo NPK 20-05-20 (saco 50 kg)", 18990), ("Composto orgânico (saco 25 kg)", 4950))),
    ("MANUTENÇÃO E OPERAÇÃO", "Oficina Rotor Bronze", (("Filtro de óleo hidráulico", 14200), ("Rolamento de rolos cônicos", 28900))),
    ("RECURSOS HUMANOS", "Treinamentos Talhão Safira", (("Treinamento de operador de máquinas", 64000), ("Capacitação para trabalho rural", 32000))),
    ("SERVIÇOS OPERACIONAIS", "Serviços Safra Âmbar", (("Serviço de colheita de soja por hectare", 32000), ("Transporte de grãos por tonelada", 3450))),
    ("INFRAESTRUTURA E UTILIDADES", "Hidráulica Vereda Safira", (("Mangueira de irrigação 16 mm", 12400), ("Válvula de retenção 2 pol.", 9900))),
    ("ADMINISTRATIVAS", "Assessoria Rural Bronze", (("Honorários contábeis mensais", 58000), ("Material para escritório rural", 5500))),
    ("SEGUROS E PROTEÇÃO", "Seguros Campo Safira", (("Prêmio de seguro agrícola", 89000), ("Cobertura de maquinário rural", 72000))),
    ("IMPOSTOS E TAXAS", "Serviços de Arrecadação de Teste", (("Taxa de licenciamento rural simulada", 18000), ("Taxa de vistoria rural simulada", 12500))),
    ("INVESTIMENTOS", "Equipamentos Cerrado Âmbar", (("Reservatório de água 5000 L", 245900), ("Pulverizador de arrasto", 1795000))),
)
VENDAS = (
    ("VENDA DE PRODUÇÃO AGRÍCOLA", "Cerealista Horizonte Bronze", (("Soja em grãos (saca 60 kg)", 12300), ("Milho em grãos (saca 60 kg)", 6450))),
    ("VENDA DE ANIMAIS", "Pecuária Horizonte Safira", (("Bezerro nelore para recria", 235000), ("Novilha nelore para recria", 285000))),
    ("PRESTAÇÃO DE SERVIÇOS", "Produtores Vereda Âmbar", (("Plantio de milho por hectare", 21000), ("Serviço de preparo de solo por hectare", 17400))),
    ("ARRENDAMENTO RECEBIDO", "Agropecuária Horizonte Âmbar", (("Arrendamento de pastagem por hectare", 42000), ("Arrendamento de talhão por hectare", 52000))),
    ("OUTRAS RECEITAS", "Comercial Vereda Bronze", (("Esterco bovino curtido por tonelada", 11200), ("Paletes de madeira usados", 4500))),
)


def gerar_notas():
    rng = Random(20261126)
    lotes = (
        ("Despesa", COMPRAS, 40, 0, date(2026, 2, 9), 7),
        ("Receita", VENDAS, 33, 40, date(2026, 2, 13), 8),
    )
    for tipo, catalogo, quantidade, deslocamento, inicio, intervalo in lotes:
        for indice in range(quantidade):
            catalogo_indice = indice % len(catalogo)
            categoria, contraparte, produtos = catalogo[catalogo_indice]
            selecionados = produtos if indice % 3 == 0 else (produtos[(indice // len(catalogo)) % 2],)
            multiplicador = rng.randint(95, 108)
            itens = [
                (descricao, rng.randint(1, 7), preco * multiplicador // 100)
                for descricao, preco in selecionados
            ]
            emissao = inicio + timedelta(days=indice * intervalo)
            fazenda = "Fazenda Vereda Bronze" if indice % 2 == 0 else "Fazenda Horizonte Safira"
            nota = {
                "tipo": tipo,
                "numero_nota_fiscal": f"990.701.{deslocamento + indice + 1:03d}",
                "emitente_nome": contraparte,
                "emitente_documento": f"00000000{9201 + deslocamento + catalogo_indice}00",
                "destinatario_nome": fazenda,
                "destinatario_documento": f"00000000{9291 + indice % 2}00",
                "data_emissao": emissao.isoformat(),
                "data_vencimento": (emissao + timedelta(days=30)).isoformat(),
                "quantidade_parcelas": 1 + indice % 4,
                "categorias": [categoria],
                "descricao_produtos": "\n".join(descricao for descricao, _, _ in itens),
                "valor_total": sum(qtd * preco for _, qtd, preco in itens) / 100,
                "justificativa": "Nota fictícia para teste da gestão financeira.",
            }
            # No cadastro de receitas, o Agent2 usa o cliente no campo emitente.
            yield nota, itens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destino = parser.add_mutually_exclusive_group(required=True)
    destino.add_argument("--dry-run", action="store_true", help="Lista o lote sem conectar ao banco.")
    destino.add_argument("--servidor", action="store_true", help="Grava no PostgreSQL do servidor.")
    destino.add_argument("--local", action="store_true", help="Grava no banco local configurado.")
    args = parser.parse_args()
    notas = [nota for nota, _ in gerar_notas()]

    if args.dry_run:
        for nota in notas:
            print(f"NF {nota['numero_nota_fiscal']} | {nota['tipo']} | {nota['categorias'][0]} | R$ {nota['valor_total']:.2f}")
        tipos = Counter(nota["tipo"] for nota in notas)
        print(f"{len(notas)} notas: {tipos['Despesa']} compras e {tipos['Receita']} vendas.")
        return 0

    if args.servidor:
        url = os.environ.get("DATABASE_URL_SERVIDOR")
        if not url and os.environ.get("RENDER"):
            url = os.environ.get("DATABASE_URL")
        if not url:
            parser.error("Defina DATABASE_URL_SERVIDOR ou execute no ambiente Render.")
        os.environ["DATABASE_URL"] = url

    from database import descrever_banco, engine, init_db

    banco_local = engine.dialect.name == "sqlite" or engine.url.host in (None, "localhost", "127.0.0.1", "::1")
    if args.servidor and (banco_local or engine.dialect.name != "postgresql"):
        parser.error("O modo --servidor requer uma URL PostgreSQL remota.")
    if args.local and (not banco_local or os.environ.get("RENDER")):
        parser.error("Use --servidor para importar no PostgreSQL remoto.")
    if args.local:
        init_db()

    from agents.agent2 import Agent2
    from database import SessionLocal
    from models import MovimentoContas
    from servico_persistencia import buscar_movimento_duplicado, buscar_pessoa

    print(f"Banco em uso: {descrever_banco()}")
    agente = Agent2()
    gravadas = duplicadas = falhas = 0
    with SessionLocal() as session:
        antes = session.query(MovimentoContas).count()
    for nota in notas:
        numero = nota["numero_nota_fiscal"]
        with SessionLocal() as session:
            pessoa = buscar_pessoa(session, nota["emitente_documento"], nota["emitente_nome"])
            duplicada = buscar_movimento_duplicado(
                session, numero, nota["tipo"], pessoa.id_pessoa if pessoa else None
            ) is not None
        if duplicada:
            duplicadas += 1
            print(f"NF {numero} | já cadastrada")
            continue
        resultado = agente.criar_movimento_manual(nota)
        if resultado["status"] == "success":
            gravadas += 1
            print(f"NF {numero} | gravada")
        else:
            falhas += 1
            print(f"NF {numero} | {resultado['message']}")
    with SessionLocal() as session:
        total = session.query(MovimentoContas).count()
    print(f"{gravadas} gravadas, {duplicadas} já cadastradas, {falhas} com falha.")
    print(f"Total de lançamentos no banco: {antes} antes, {total} depois.")
    return int(falhas > 0)


if __name__ == "__main__":
    raise SystemExit(main())
