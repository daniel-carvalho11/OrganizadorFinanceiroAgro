"""Importa 50 notas fictícias variadas (30 compras e 20 vendas) com produtos e categorias novos."""
import argparse
import os
from collections import Counter
from datetime import date, timedelta
from random import Random

# Cada catálogo contém as classificações, a contraparte e itens com preço-base em centavos.
# Produtos e fornecedores novos em relação aos lotes anteriores (diesel, caminhão, vacinas, sementes...).
COMPRAS = (
    (["MANUTENÇÃO E OPERAÇÃO"], "Posto Rodovia Cerrado Azul", (("Óleo diesel S10 (litro)", 629), ("Arla 32 (balde 20 L)", 8900), ("Gasolina comum (litro)", 619))),
    (["MANUTENÇÃO E OPERAÇÃO"], "Auto Peças Caminhoneiro Topázio", (("Pneu para caminhão 295/80 R22.5", 248000), ("Lona de freio para caminhão", 18500), ("Bateria 150 Ah para caminhão", 92000))),
    (["INSUMOS AGRÍCOLAS"], "Sementes Planalto Topázio", (("Semente de soja RR (saco 40 kg)", 42000), ("Semente de milho híbrido (saco 60 mil sementes)", 98000), ("Semente de braquiária (saco 20 kg)", 31000))),
    (["INSUMOS AGRÍCOLAS"], "Defensivos Campo Turquesa", (("Herbicida glifosato (galão 20 L)", 54000), ("Fungicida para soja (galão 5 L)", 61000), ("Inseticida para lagarta (litro)", 18900))),
    (["INSUMOS AGRÍCOLAS"], "Veterinária Boi Turquesa", (("Vacina contra febre aftosa (frasco 50 doses)", 9800), ("Vermífugo ivermectina (frasco 1 L)", 27500), ("Sal mineral para bovinos (saco 30 kg)", 14200))),
    (["INFRAESTRUTURA E UTILIDADES"], "Energia Rural Cobalto", (("Fatura de energia elétrica rural", 385000), ("Manutenção de rede elétrica interna", 120000))),
    (["SERVIÇOS OPERACIONAIS"], "Transportes Estrada Topázio", (("Frete de calcário por tonelada", 6800), ("Frete de gado por viagem", 210000))),
    (["RECURSOS HUMANOS"], "Uniformes Lavoura Turquesa", (("Botina de segurança", 18900), ("Chapéu árabe com proteção UV", 6500), ("Luva nitrílica (par)", 1800))),
    (["SEGUROS E PROTEÇÃO", "MANUTENÇÃO E OPERAÇÃO"], "Seguradora Estrada Cobalto", (("Seguro do caminhão de carga", 540000), ("Seguro da caminhonete da fazenda", 310000))),
    (["INVESTIMENTOS"], "Máquinas Planalto Cobalto", (("Plantadeira 9 linhas", 8950000), ("Grade aradora 16 discos", 2450000))),
)
VENDAS = (
    (["VENDA DE PRODUÇÃO AGRÍCOLA"], "Cooperativa Planalto Turquesa", (("Soja em grãos (saca 60 kg)", 12800), ("Milho em grãos (saca 60 kg)", 6700))),
    (["VENDA DE PRODUÇÃO AGRÍCOLA"], "Torrefação Serra Topázio", (("Café arábica beneficiado (saca 60 kg)", 145000),)),
    (["VENDA DE ANIMAIS"], "Frigorífico Planalto Cobalto", (("Boi gordo (arroba)", 31500), ("Vaca de descarte (arroba)", 27800))),
    (["VENDA DE PRODUÇÃO AGRÍCOLA", "OUTRAS RECEITAS"], "Laticínio Vale Turquesa", (("Leite cru refrigerado (litro)", 245), ("Queijo minas artesanal (kg)", 3800))),
    (["PRESTAÇÃO DE SERVIÇOS"], "Vizinhos Agro Topázio", (("Frete com caminhão próprio por viagem", 180000), ("Pulverização terceirizada por hectare", 9500))),
)

# Faixa de quantidade realista de cada produto em uma nota.
QUANTIDADES = {
    'Óleo diesel S10 (litro)': (800, 5000),
    'Arla 32 (balde 20 L)': (5, 30),
    'Gasolina comum (litro)': (50, 400),
    'Pneu para caminhão 295/80 R22.5': (2, 8),
    'Lona de freio para caminhão': (4, 12),
    'Bateria 150 Ah para caminhão': (1, 2),
    'Semente de soja RR (saco 40 kg)': (20, 120),
    'Semente de milho híbrido (saco 60 mil sementes)': (10, 60),
    'Semente de braquiária (saco 20 kg)': (10, 50),
    'Herbicida glifosato (galão 20 L)': (5, 40),
    'Fungicida para soja (galão 5 L)': (5, 30),
    'Inseticida para lagarta (litro)': (10, 60),
    'Vacina contra febre aftosa (frasco 50 doses)': (4, 20),
    'Vermífugo ivermectina (frasco 1 L)': (2, 10),
    'Sal mineral para bovinos (saco 30 kg)': (20, 100),
    'Fatura de energia elétrica rural': (1, 1),
    'Manutenção de rede elétrica interna': (1, 2),
    'Frete de calcário por tonelada': (30, 200),
    'Frete de gado por viagem': (1, 4),
    'Botina de segurança': (5, 20),
    'Chapéu árabe com proteção UV': (5, 20),
    'Luva nitrílica (par)': (20, 100),
    'Seguro do caminhão de carga': (1, 1),
    'Seguro da caminhonete da fazenda': (1, 1),
    'Plantadeira 9 linhas': (1, 1),
    'Grade aradora 16 discos': (1, 1),
    'Soja em grãos (saca 60 kg)': (200, 1500),
    'Milho em grãos (saca 60 kg)': (300, 2000),
    'Café arábica beneficiado (saca 60 kg)': (20, 150),
    'Boi gordo (arroba)': (200, 900),
    'Vaca de descarte (arroba)': (60, 300),
    'Leite cru refrigerado (litro)': (8000, 30000),
    'Queijo minas artesanal (kg)': (50, 300),
    'Frete com caminhão próprio por viagem': (1, 5),
    'Pulverização terceirizada por hectare': (50, 300),
}


def gerar_notas():
    rng = Random(20261202)
    lotes = (
        ("Despesa", COMPRAS, 30, 0, date(2025, 12, 3), 11),
        ("Receita", VENDAS, 20, 30, date(2025, 12, 8), 17),
    )
    for tipo, catalogo, quantidade, deslocamento, inicio, intervalo in lotes:
        for indice in range(quantidade):
            catalogo_indice = indice % len(catalogo)
            categorias, contraparte, produtos = catalogo[catalogo_indice]
            # Varia de 1 a todos os produtos do catálogo em cada nota.
            selecionados = rng.sample(produtos, rng.randint(1, len(produtos)))
            multiplicador = rng.randint(92, 112)
            itens = [
                (descricao, rng.randint(*QUANTIDADES[descricao]), preco * multiplicador // 100)
                for descricao, preco in selecionados
            ]
            emissao = inicio + timedelta(days=indice * intervalo)
            fazenda = "Fazenda Vereda Bronze" if indice % 2 == 0 else "Fazenda Horizonte Safira"
            nota = {
                "tipo": tipo,
                "numero_nota_fiscal": f"990.702.{deslocamento + indice + 1:03d}",
                "emitente_nome": contraparte,
                "emitente_documento": f"00000000{9401 + deslocamento + catalogo_indice}00",
                "destinatario_nome": fazenda,
                "destinatario_documento": f"00000000{9291 + indice % 2}00",
                "data_emissao": emissao.isoformat(),
                "data_vencimento": (emissao + timedelta(days=30)).isoformat(),
                "quantidade_parcelas": 1 + indice % 5,
                "categorias": list(categorias),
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
            print(f"NF {nota['numero_nota_fiscal']} | {nota['tipo']} | {', '.join(nota['categorias'])} | R$ {nota['valor_total']:.2f}")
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
