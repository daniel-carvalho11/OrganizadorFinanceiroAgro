"""Importa os lançamentos sintéticos do lote DANFE para o banco selecionado."""
import argparse
import os

# Dados do lote danfes-ficticios-teste-rag.zip, na ordem dos números de NF.
# Os valores monetários estão em centavos.
FORNECEDORES = [
    ("Sementes Talhão Beta LTDA", "INSUMOS AGRÍCOLAS"),
    ("Fertilizantes Campo Cobalto LTDA", "INSUMOS AGRÍCOLAS"),
    ("Peças Trator Horizonte Beta LTDA", "MANUTENÇÃO E OPERAÇÃO"),
    ("Irrigação Gota Índigo LTDA", "INFRAESTRUTURA E UTILIDADES"),
    ("Oficina Engrenagem Beta LTDA", "MANUTENÇÃO E OPERAÇÃO"),
    ("Cerca e Curral Cobalto LTDA", "INFRAESTRUTURA E UTILIDADES"),
    ("Nutrição Bovina Campo Beta LTDA", "INSUMOS AGRÍCOLAS"),
    ("Proteção Rural Âmbar LTDA", "SEGUROS E PROTEÇÃO"),
    ("Armazém Safra Índigo LTDA", "MANUTENÇÃO E OPERAÇÃO"),
    ("Elétrica Rural Cobalto LTDA", "INFRAESTRUTURA E UTILIDADES"),
]

# NF (sufixo), índice do fornecedor, destinatário, emissão, total, produtos e parcelas.
NOTAS = [
    (1, 0, 'Alfa', '2025-11-03', 619246,
     ['Sementes de soja (saco 40 kg)', 'Sementes de braquiária'],
     [('2025-12-03', 619246)]),
    (2, 1, 'Alfa', '2025-11-12', 278345,
     ['Cloreto de potássio (saco 50 kg)', 'Gesso agrícola (saco 25 kg)', 'Ureia granulada (saco 50 kg)'],
     [('2025-12-12', 139172), ('2026-01-11', 139173)]),
    (3, 2, 'Alfa', '2025-11-21', 736085,
     ['Rolamento de rolos cônicos', 'Correia para colheitadeira', 'Filtro de óleo hidráulico', 'Kit de buchas do trator'],
     [('2025-12-21', 245361), ('2026-01-20', 245361), ('2026-02-19', 245363)]),
    (4, 3, 'Gama', '2025-11-30', 365420,
     ['Válvula de retenção 2 pol.', 'Mangueira de irrigação 16 mm'],
     [('2025-12-30', 365420)]),
    (5, 4, 'Alfa', '2025-12-09', 3329161,
     ['Graxa de lítio 400 g', 'Retentor de eixo', 'Anel de vedação'],
     [('2026-01-08', 1664580), ('2026-02-07', 1664581)]),
    (6, 5, 'Alfa', '2025-12-18', 854185,
     ['Isolador para cerca elétrica', 'Mourão tratado 2,2 m', 'Grampo galvanizado 1 kg', 'Rolo de arame liso 500 m'],
     [('2026-01-17', 284728), ('2026-02-16', 284728), ('2026-03-18', 284729)]),
    (7, 6, 'Alfa', '2025-12-27', 993300,
     ['Mistura mineral para bezerros', 'Suplemento proteico 25 kg'],
     [('2026-01-26', 993300)]),
    (8, 7, 'Alfa', '2026-01-05', 709170,
     ['Óculos de proteção', 'Botina de segurança', 'Luva nitrílica'],
     [('2026-02-04', 354585), ('2026-03-06', 354585)]),
    (9, 8, 'Alfa', '2026-01-14', 543823,
     ['Fita para lacre', 'Saco de ráfia 60 kg', 'Lona para cobertura 8 x 10 m', 'Palete de madeira'],
     [('2026-02-13', 181274), ('2026-03-15', 181274), ('2026-04-14', 181275)]),
    (10, 9, 'Gama', '2026-01-23', 376930,
     ['Boia elétrica de nível', 'Cabo elétrico 4 mm² (rolo)'],
     [('2026-02-22', 376930)]),
    (11, 0, 'Alfa', '2026-02-01', 627170,
     ['Sementes de braquiária', 'Sementes de sorgo granífero', 'Sementes de milho híbrido'],
     [('2026-03-03', 313585), ('2026-04-02', 313585)]),
    (12, 1, 'Alfa', '2026-02-10', 518480,
     ['Ureia granulada (saco 50 kg)', 'Gesso agrícola (saco 25 kg)', 'Adubo NPK 04-30-10 (saco 50 kg)', 'Cloreto de potássio (saco 50 kg)'],
     [('2026-03-12', 172826), ('2026-04-11', 172826), ('2026-05-11', 172828)]),
    (13, 2, 'Alfa', '2026-02-19', 548602,
     ['Filtro de óleo hidráulico', 'Kit de buchas do trator'],
     [('2026-03-21', 548602)]),
    (14, 3, 'Alfa', '2026-02-28', 246270,
     ['Filtro de disco 120 mesh', 'Mangueira de irrigação 16 mm', 'Conector para gotejamento'],
     [('2026-03-30', 123135), ('2026-04-29', 123135)]),
    (15, 4, 'Alfa', '2026-03-09', 599825,
     ['Disco de corte 7 pol.', 'Graxa de lítio 400 g', 'Retentor de eixo', 'Anel de vedação'],
     [('2026-04-08', 199941), ('2026-05-08', 199941), ('2026-06-07', 199943)]),
    (16, 5, 'Gama', '2026-03-18', 100520,
     ['Grampo galvanizado 1 kg', 'Mourão tratado 2,2 m'],
     [('2026-04-17', 100520)]),
    (17, 6, 'Alfa', '2026-03-27', 539173,
     ['Sal mineral bovino 25 kg', 'Mistura mineral para bezerros', 'Suplemento proteico 25 kg'],
     [('2026-04-26', 269586), ('2026-05-26', 269587)]),
    (18, 7, 'Alfa', '2026-04-05', 1653670,
     ['Óculos de proteção', 'Botina de segurança', 'Protetor auricular', 'Luva nitrílica'],
     [('2026-05-05', 551223), ('2026-06-04', 551223), ('2026-07-04', 551224)]),
    (19, 8, 'Alfa', '2026-04-14', 1922440,
     ['Fita para lacre', 'Saco de ráfia 60 kg'],
     [('2026-05-14', 1922440)]),
    (20, 9, 'Alfa', '2026-04-23', 775065,
     ['Disjuntor bipolar 32 A', 'Boia elétrica de nível', 'Contator trifásico 25 A'],
     [('2026-05-23', 387532), ('2026-06-22', 387533)]),
    (21, 0, 'Alfa', '2026-05-02', 1206089,
     ['Sementes de soja (saco 40 kg)', 'Sementes de sorgo granífero', 'Sementes de milho híbrido', 'Sementes de braquiária'],
     [('2026-06-01', 402029), ('2026-07-01', 402029), ('2026-07-31', 402031)]),
    (22, 1, 'Gama', '2026-05-11', 454500,
     ['Gesso agrícola (saco 25 kg)', 'Cloreto de potássio (saco 50 kg)'],
     [('2026-06-10', 454500)]),
    (23, 2, 'Alfa', '2026-05-20', 1990650,
     ['Kit de buchas do trator', 'Filtro de óleo hidráulico', 'Correia para colheitadeira'],
     [('2026-06-19', 995325), ('2026-07-19', 995325)]),
    (24, 3, 'Alfa', '2026-05-29', 574900,
     ['Filtro de disco 120 mesh', 'Válvula de retenção 2 pol.', 'Conector para gotejamento', 'Mangueira de irrigação 16 mm'],
     [('2026-06-28', 191633), ('2026-07-28', 191633), ('2026-08-27', 191634)]),
    (25, 4, 'Alfa', '2026-06-07', 597717,
     ['Retentor de eixo', 'Disco de corte 7 pol.'],
     [('2026-07-07', 597717)]),
    (26, 5, 'Alfa', '2026-06-16', 510105,
     ['Isolador para cerca elétrica', 'Rolo de arame liso 500 m', 'Grampo galvanizado 1 kg'],
     [('2026-07-16', 255052), ('2026-08-15', 255053)]),
    (27, 6, 'Alfa', '2026-06-25', 1037575,
     ['Suplemento proteico 25 kg', 'Ração de manutenção 30 kg', 'Mistura mineral para bezerros', 'Sal mineral bovino 25 kg'],
     [('2026-07-25', 345858), ('2026-08-24', 345858), ('2026-09-23', 345859)]),
    (28, 7, 'Gama', '2026-07-04', 280520,
     ['Botina de segurança', 'Luva nitrílica'],
     [('2026-08-03', 280520)]),
    (29, 8, 'Alfa', '2026-07-13', 206872,
     ['Fita para lacre', 'Saco de ráfia 60 kg', 'Palete de madeira'],
     [('2026-08-12', 103436), ('2026-09-11', 103436)]),
    (30, 9, 'Alfa', '2026-07-22', 354375,
     ['Boia elétrica de nível', 'Disjuntor bipolar 32 A', 'Cabo elétrico 4 mm² (rolo)', 'Contator trifásico 25 A'],
     [('2026-08-21', 118125), ('2026-09-20', 118125), ('2026-10-20', 118125)]),
    (31, 0, 'Alfa', '2026-07-31', 223600,
     ['Sementes de braquiária', 'Sementes de soja (saco 40 kg)'],
     [('2026-08-30', 223600)]),
    (32, 1, 'Alfa', '2026-08-09', 544575,
     ['Ureia granulada (saco 50 kg)', 'Gesso agrícola (saco 25 kg)', 'Cloreto de potássio (saco 50 kg)'],
     [('2026-09-08', 272287), ('2026-10-08', 272288)]),
    (33, 2, 'Alfa', '2026-08-18', 836680,
     ['Kit de buchas do trator', 'Rolamento de rolos cônicos', 'Correia para colheitadeira', 'Filtro de óleo hidráulico'],
     [('2026-09-17', 278893), ('2026-10-17', 278893), ('2026-11-16', 278894)]),
    (34, 3, 'Gama', '2026-08-27', 69935,
     ['Mangueira de irrigação 16 mm', 'Válvula de retenção 2 pol.'],
     [('2026-09-26', 69935)]),
    (35, 4, 'Alfa', '2026-09-05', 654080,
     ['Retentor de eixo', 'Anel de vedação', 'Graxa de lítio 400 g'],
     [('2026-10-05', 327040), ('2026-11-04', 327040)]),
    (36, 5, 'Alfa', '2026-09-14', 832515,
     ['Mourão tratado 2,2 m', 'Grampo galvanizado 1 kg', 'Isolador para cerca elétrica', 'Rolo de arame liso 500 m'],
     [('2026-10-14', 277505), ('2026-11-13', 277505), ('2026-12-13', 277505)]),
    (37, 6, 'Alfa', '2026-09-23', 453787,
     ['Suplemento proteico 25 kg', 'Sal mineral bovino 25 kg'],
     [('2026-10-23', 453787)]),
    (38, 7, 'Alfa', '2026-10-02', 90480,
     ['Óculos de proteção', 'Protetor auricular', 'Botina de segurança'],
     [('2026-11-01', 45240), ('2026-12-01', 45240)]),
    (39, 8, 'Alfa', '2026-10-11', 1638575,
     ['Lona para cobertura 8 x 10 m', 'Saco de ráfia 60 kg', 'Palete de madeira', 'Fita para lacre'],
     [('2026-11-10', 546191), ('2026-12-10', 546191), ('2027-01-09', 546193)]),
    (40, 9, 'Gama', '2026-10-20', 61260,
     ['Boia elétrica de nível', 'Cabo elétrico 4 mm² (rolo)'],
     [('2026-11-19', 61260)]),
]


def dados_das_notas():
    for numero, fornecedor, faturado, emissao, total, produtos, parcelas in NOTAS:
        nome, categoria = FORNECEDORES[fornecedor]
        yield {
            "numeroNotaFiscal": f"990.700.{numero:03d}",
            "dataEmissao": emissao,
            "fornecedor": {
                "razaoSocial": nome,
                "cnpj": f"00.000.000/{9001 + fornecedor}-00",
            },
            "faturado": {
                "nomeCompleto": f"Fazenda Talhão {faturado} LTDA",
                "cpf": f"00.000.000/{9901 if faturado == 'Alfa' else 9902}-00",
            },
            "descricaoProdutos": produtos,
            "quantidadeParcelas": len(parcelas),
            "dataVencimento": parcelas[0][0],
            "parcelas": [
                {"numeroParcela": indice, "dataVencimento": data, "valorParcela": valor / 100}
                for indice, (data, valor) in enumerate(parcelas, start=1)
            ],
            "valorTotal": total / 100,
            "classificacaoDespesa": [{"categoria": categoria}],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Lista as notas sem acessar o banco.")
    parser.add_argument(
        "--servidor", action="store_true",
        help="Usa DATABASE_URL_SERVIDOR ou a DATABASE_URL do ambiente Render.",
    )
    args = parser.parse_args()

    if args.dry_run:
        for nota in dados_das_notas():
            print(f"NF {nota['numeroNotaFiscal']} | {nota['fornecedor']['razaoSocial']} | "
                  f"R$ {nota['valorTotal']:.2f} | {nota['quantidadeParcelas']} parcela(s)")
        print(f"{len(NOTAS)} notas para importar.")
        return 0

    if args.servidor:
        url_servidor = os.environ.get("DATABASE_URL_SERVIDOR")
        if os.environ.get("RENDER") and not url_servidor:
            url_servidor = os.environ.get("DATABASE_URL")
        if not url_servidor:
            parser.error("Defina DATABASE_URL_SERVIDOR ou execute no ambiente Render.")
        os.environ["DATABASE_URL"] = url_servidor

    from database import descrever_banco, engine, init_db

    url = engine.url
    banco_local = url.get_backend_name() == "sqlite" or url.host in ("localhost", "127.0.0.1", "::1")
    if args.servidor:
        if banco_local or url.get_backend_name() != "postgresql":
            parser.error("O modo --servidor requer o PostgreSQL remoto.")
    elif os.environ.get("RENDER") or not banco_local:
        parser.error("Use --servidor para importar no PostgreSQL remoto.")

    from agents.agent2 import Agent2

    print(f"Banco em uso: {descrever_banco()}")
    if not args.servidor:
        init_db()
    agente = Agent2()
    gravadas = duplicadas = falhas = 0
    for nota in dados_das_notas():
        resultado = agente.salvar_nota_fiscal(nota)
        consulta = resultado.get("resposta_consulta", {}).get("nota_fiscal", {})
        if resultado["status"] == "success":
            gravadas += 1
            status = "gravada"
        elif consulta.get("duplicada"):
            duplicadas += 1
            status = "já cadastrada"
        else:
            falhas += 1
            status = resultado["message"]
        print(f"NF {nota['numeroNotaFiscal']} | {status}")

    print(f"{gravadas} gravadas, {duplicadas} já cadastradas, {falhas} com falha.")
    return int(falhas > 0)


if __name__ == "__main__":
    raise SystemExit(main())
