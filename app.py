import streamlit as st
import joblib
import pandas as pd
import numpy as np
from openai import OpenAI
import unidecode
from sklearn.base import BaseEstimator, TransformerMixin


# Configuração da página
st.set_page_config(
    page_title="Preditor de Performance de Vídeos",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Definir classes customizadas usadas no modelo (necessário para desserializar o pickle)
class EmbeddingToArrayTransformer(BaseEstimator, TransformerMixin):
    """Transformer para converter lista de embeddings em array NumPy"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # X é um DataFrame de 1 coluna (ex: X[['Video_Title_Embedding']])
        # .iloc[:, 0] pega a coluna como uma Series
        X_series = X.iloc[:, 0]
        
        # ETAPA 1: Converter de string para lista (se necessário)
        # Verifica se o primeiro item da coluna é uma string
        if isinstance(X_series.iloc[0], str):
            import ast
            try:
                # Usa ast.literal_eval para converter com segurança
                X_series = X_series.apply(ast.literal_eval)
            except (ValueError, SyntaxError) as e:
                raise TypeError(f"A coluna de embedding parece ser uma string, mas falhou ao converter. Verifique os dados. Erro: {e}")
        
        # ETAPA 2: Empilhar as listas em um array 2D
        # np.stack pega a Series de listas e cria uma matriz (N_samples, N_features_embedding)
        return np.stack(X_series.values)


# Carregar modelo com cache
@st.cache_resource
def load_model():
    """Carrega o modelo treinado (cached)"""
    model = joblib.load('modelo_xgboost.pkl')
    # Configurar o modelo para usar CPU (evita warning de device mismatch)
    try:
        # Tenta acessar o estimador final do pipeline
        if hasattr(model, 'named_steps'):
            # Pega o último step (o classificador)
            classifier = model.steps[-1][1]
        else:
            classifier = model
        
        # Configura para CPU se tiver o método set_params
        if hasattr(classifier, 'set_params'):
            classifier.set_params(device='cpu')
    except Exception as e:
        pass  # Se falhar, continua sem modificar
    return model


# Configurar cliente OpenAI
@st.cache_resource
def get_openai_client(token):
    """Retorna cliente OpenAI (cached)"""
    return OpenAI(api_key=token)


# Inicializar modelo
model = load_model()

def gerar_embedding(texto, client):
    """Gera embedding para um único texto usando OpenAI"""
    try:
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=[texto],
            encoding_format="float"
        )
        return response.data[0].embedding
    except Exception as e:
        st.error(f"Erro ao gerar embedding: {e}")
        return None


def prever_performance(video_title, categories, platform, creator_genre, follower_count, post_month, post_hour, openai_token):
    """Prevê se o vídeo terá alta performance"""
    
    # Validações
    if not video_title or not categories:
        return None, "❌ Erro: Título e Categorias são obrigatórios!"
    
    if not openai_token:
        return None, "❌ Erro: Token da OpenAI é obrigatório!"
    
    if follower_count < 0:
        return None, "❌ Erro: Número de seguidores não pode ser negativo!"
    
    if not (1 <= post_month <= 12):
        return None, "❌ Erro: Mês deve estar entre 1 e 12!"
    
    if not (0 <= post_hour <= 23):
        return None, "❌ Erro: Hora deve estar entre 0 e 23!"
    
    try:
        # Criar cliente OpenAI com o token fornecido
        client = get_openai_client(openai_token)
        
        # Pré-processar título
        video_title_clean = unidecode.unidecode(video_title.lower())
        
        # Gerar embeddings
        with st.spinner("🔄 Gerando embeddings..."):
            video_title_embedding = gerar_embedding(video_title_clean, client)
            categories_embedding = gerar_embedding(categories, client)
        
        if video_title_embedding is None or categories_embedding is None:
            return None, "❌ Erro ao gerar embeddings. Verifique a API Key da OpenAI."
        
        # Criar DataFrame
        input_data = pd.DataFrame({
            'Platform': [platform],
            'Creator_Genre': [creator_genre],
            'Creator_FollowerCount_or_YouTube_Subscribers': [follower_count],
            'Post_Month': [post_month],
            'Post_Hour': [post_hour],
            'Video_Title_Embedding': [video_title_embedding],
            'Categories_Embedding': [categories_embedding],
            'TaxaEngajamento': [0.0]
        })
        print("Realizando predição")
        # Predição
        with st.spinner("🤖 Fazendo predição..."):
            predicao = model.predict(input_data)[0]
            probabilidade = model.predict_proba(input_data)[0]
        
        return probabilidade[1], predicao
        
    except Exception as e:
        return None, f"❌ Erro: {str(e)}"


# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

# Cabeçalho
st.title("🎬 Preditor de Performance de Vídeos")
st.markdown("""
Utilize este sistema para prever se um vídeo terá **alta performance** com base em suas características.

O modelo foi treinado com dados de vídeos do YouTube, TikTok e Instagram, e utiliza embeddings da OpenAI para analisar o conteúdo.
""")

# Token OpenAI
st.markdown("### 🔑 Configuração")
openai_token = st.text_input(
    "Token da OpenAI",
    type="password",
    placeholder="sk-proj-...",
    help="Insira seu token da API OpenAI. Você pode obtê-lo em https://platform.openai.com/api-keys"
)

st.markdown("---")

# Layout principal
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📝 Informações do Vídeo")
    
    video_title = st.text_area(
        "Título do Vídeo",
        placeholder="Ex: Como fazer bolo de chocolate delicioso",
        height=100
    )
    
    categories = st.text_area(
        "Categorias",
        placeholder="Ex: Culinária, Receitas, Doces",
        height=100
    )
    
    platform = st.selectbox(
        "Plataforma",
        options=["YouTube", "TikTok", "Instagram"],
        index=0
    )
    
    creator_genre = st.text_input(
        "Gênero do Criador",
        placeholder="Ex: Entertainment, Education, Gaming, etc.",
        value="Entertainment"
    )

with col2:
    st.markdown("### 📊 Métricas e Agenda")
    
    follower_count = st.number_input(
        "Número de Seguidores/Inscritos",
        min_value=0,
        value=10000,
        step=1000
    )
    
    post_month = st.slider(
        "Mês da Publicação",
        min_value=1,
        max_value=12,
        value=6,
        step=1
    )
    
    post_hour = st.slider(
        "Hora da Publicação (0-23h)",
        min_value=0,
        max_value=23,
        value=18,
        step=1
    )

# Botões de ação
col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
with col_btn1:
    btn_prever = st.button("🚀 Prever Performance", type="primary", use_container_width=True)
with col_btn2:
    btn_limpar = st.button("🔄 Limpar", use_container_width=True)

# Área de resultados
if btn_prever:
    if not video_title or not categories:
        st.warning("⚠️ Por favor, preencha o título do vídeo e as categorias.")
    elif not openai_token:
        st.warning("⚠️ Por favor, insira seu token da OpenAI.")
    else:
        resultado_texto, probabilidade = prever_performance(
            video_title, categories, platform, creator_genre, 
            follower_count, post_month, post_hour, openai_token
        )
        
        # Exibir resultado
        col_res1, col_res2 = st.columns([2, 1])
        print(f"Resultados: {resultado_texto} - {probabilidade}")
        with col_res1:
            texto = 'Alta performance' if probabilidade >= 0.5 else 'Baixa performance'
            st.markdown(texto)
        with col_res2:
            st.metric("Probabilidade", f"{resultado_texto:.2%}")

if btn_limpar:
    st.rerun()

# Exemplos pré-definidos na sidebar
st.sidebar.markdown("### 💡 Exemplos")
st.sidebar.markdown("Clique para carregar:")

exemplos = {
    "📈 Produtividade": {
        "titulo": "5 dicas incríveis para aumentar sua produtividade",
        "categorias": "Produtividade, Negócios, Desenvolvimento Pessoal",
        "platform": "YouTube",
        "genre": "Education",
        "followers": 50000,
        "month": 3,
        "hour": 14
    },
    "💻 Python Tutorial": {
        "titulo": "Tutorial completo de Python para iniciantes",
        "categorias": "Programação, Python, Tutorial",
        "platform": "YouTube",
        "genre": "Education",
        "followers": 100000,
        "month": 9,
        "hour": 10
    },
    "💃 TikTok Viral": {
        "titulo": "Danço até cair! Trend viral do TikTok",
        "categorias": "Dança, Entretenimento, Viral",
        "platform": "TikTok",
        "genre": "Entertainment",
        "followers": 250000,
        "month": 7,
        "hour": 20
    },
    "🍰 Receita": {
        "titulo": "Receita fácil de bolo de chocolate",
        "categorias": "Culinária, Receitas, Doces",
        "platform": "Instagram",
        "genre": "Food",
        "followers": 30000,
        "month": 12,
        "hour": 16
    }
}

for nome, dados in exemplos.items():
    if st.sidebar.button(nome, use_container_width=True):
        st.session_state.exemplo = dados
        st.rerun()

# Carregar exemplo se selecionado
if 'exemplo' in st.session_state:
    ex = st.session_state.exemplo
    del st.session_state.exemplo  # Limpar para próxima execução

# Informações sobre o modelo
st.markdown("---")
st.markdown("""
### ℹ️ Sobre o Modelo

- **Algoritmo**: XGBoost com GPU
- **Features**: Embeddings OpenAI (text-embedding-ada-002), dados numéricos e categóricos
- **Target**: Alta Performance = Taxa de Engajamento acima da mediana

**Nota**: A predição é baseada em padrões históricos e não garante resultados futuros.

**Desenvolvido por Guilherme Bilonia - InovaSensor**
""")

# comando para rodar: pipenv run streamlit run modelo_globo/app.py