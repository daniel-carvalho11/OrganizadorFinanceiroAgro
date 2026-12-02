import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, event, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker, scoped_session
from models import Base, Classificacao

# Carrega o .env da pasta do projeto ANTES de ler a DATABASE_URL.
# Não sobrescreve variáveis já definidas: no Render vale a variável configurada no painel.
PASTA_PROJETO = Path(__file__).resolve().parent
load_dotenv(PASTA_PROJETO / ".env")

# DATABASE_URL definida -> PostgreSQL (local via .env ou produção no Render)
# DATABASE_URL ausente  -> SQLite em arquivo (fallback; também usado pelos testes)
DATABASE_URL = os.environ.get("DATABASE_URL") or f"sqlite:///{PASTA_PROJETO / 'financeiro.db'}"

# Ajuste no prefixo postgres:// se necessário (para compatibilidade com SQLAlchemy 2.0)
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(
    DATABASE_URL,
    # PostgreSQL: desiste da conexão em 10 s para o servidor nunca travar na inicialização.
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {"connect_timeout": 10},
    pool_pre_ping=True  # descarta conexões derrubadas pelo servidor (comum em bancos gerenciados)
)


if engine.dialect.name == "sqlite":
    from servico_persistencia import normalizar_numero_nf

    @event.listens_for(engine, "connect")
    def registrar_normalizacao_nf(conexao, _):
        conexao.create_function("numero_nf_normalizado", 1, normalizar_numero_nf, deterministic=True)


def descrever_banco() -> str:
    """Descrição do banco em uso para exibir na tela (sem usuário ou senha)."""
    url = engine.url
    if url.get_backend_name() == "sqlite":
        return "SQLite (arquivo local)"
    local = url.host in ("localhost", "127.0.0.1", "::1")
    return f"PostgreSQL {'local' if local else 'remoto'} ({url.database})"

SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))

INDICES_NF_ATIVA = (
    "uq_movimento_despesa_nf_ativa",
    "uq_movimento_receita_nf_ativa",
)


def criar_indices_nf_postgresql():
    """Aplica a migração de unicidade no PostgreSQL configurado para esta instância."""
    if engine.dialect.name != "postgresql":
        return

    numero = "ltrim(regexp_replace(numero_nota_fiscal, '[^0-9]', '', 'g'), '0')"
    try:
        with engine.begin() as conexao:
            existentes = set(conexao.execute(text(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'movimento_contas'")).scalars())
            if set(INDICES_NF_ATIVA) <= existentes:
                return  # já aplicados: não pede lock na tabela (o deploy não espera transações abertas)
            # Nunca espera indefinidamente por locks: o app precisa abrir a porta no deploy.
            conexao.execute(text("SET LOCAL lock_timeout = '5s'"))
            conexao.execute(text("SET LOCAL statement_timeout = '30s'"))
            # Serializa a criação dos índices quando vários workers iniciam juntos.
            conexao.execute(text("SELECT pg_advisory_xact_lock(13572468)"))
            for nome, tipo, colunas in (
                (INDICES_NF_ATIVA[0], "Despesa", f"id_pessoa_emitente, ({numero})"),
                (INDICES_NF_ATIVA[1], "Receita", f"({numero})"),
            ):
                if nome in existentes:
                    continue
                conexao.execute(text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {nome} ON movimento_contas ({colunas}) "
                    f"WHERE status = 'ativo' AND tipo = '{tipo}' AND {numero} <> ''"
                ))
    except IntegrityError as erro:
        raise RuntimeError(
            "Há notas fiscais ativas duplicadas. Confira os lançamentos antes de aplicar os índices."
        ) from erro


def init_db():
    """Cria todas as tabelas no banco de dados e popula as categorias iniciais de despesa e receita."""
    Base.metadata.create_all(bind=engine)
    criar_indices_nf_postgresql()
    
    session = SessionLocal()
    try:
        categorias_padrao = {
            "Despesa": [
                "INSUMOS AGRÍCOLAS",
                "MANUTENÇÃO E OPERAÇÃO",
                "RECURSOS HUMANOS",
                "SERVIÇOS OPERACIONAIS",
                "INFRAESTRUTURA E UTILIDADES",
                "ADMINISTRATIVAS",
                "SEGUROS E PROTEÇÃO",
                "IMPOSTOS E TAXAS",
                "INVESTIMENTOS"
            ],
            "Receita": [
                "VENDA DE PRODUÇÃO AGRÍCOLA",
                "VENDA DE ANIMAIS",
                "PRESTAÇÃO DE SERVIÇOS",
                "ARRENDAMENTO RECEBIDO",
                "OUTRAS RECEITAS"
            ]
        }

        for tipo, nomes in categorias_padrao.items():
            for cat_nome in nomes:
                existente = session.query(Classificacao).filter_by(descricao=cat_nome).first()
                if not existente:
                    session.add(Classificacao(tipo=tipo, descricao=cat_nome, status="ativo"))

        # Padroniza o tipo das classificações gravadas em caixa alta por versões anteriores
        for tipo in ("Despesa", "Receita"):
            session.query(Classificacao).filter(
                Classificacao.tipo != tipo, func.upper(Classificacao.tipo) == tipo.upper()
            ).update({Classificacao.tipo: tipo}, synchronize_session=False)

        session.commit()
    except Exception as e:
        session.rollback()
        print(f"Erro ao inicializar banco de dados: {e}")
    finally:
        session.close()

def get_db():
    """Gerenciador de contexto para obter uma sessão do banco de dados."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
