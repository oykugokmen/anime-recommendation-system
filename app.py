import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Streamlit sayfa başlığı, ikon ve geniş ekran düzeni ayarları
st.set_page_config(
    page_title="Anime-Planet Content-Based Recommender",
    page_icon="🎬",
    layout="wide"
)

# Model verisini önbelleğe (cache) alarak her tıklamada dosyanın tekrar okunmasını önlüyoruz
@st.cache_resource
def load_model_data():
    with open('model_data.pkl', 'rb') as f:
        return pickle.load(f)

# Notebook'ta eğitilip kaydedilen model bileşenlerini yüklüyoruz:
# - anime_df       : Animelerin temel bilgileri (ID, isim, tür, etiketler, puan)
# - tfidf_matrix   : L2-normalize edilmiş seyrek TF-IDF matrisi (16.621 x 5.000)
# - id_to_idx      : Anime-PlanetID -> matris satır indeksi eşleştirme sözlüğü
# - train_histories: En aktif 5.000 kullanıcının eğitim setindeki izleme/puan geçmişi
data = load_model_data()
anime_df = data['anime_df']
tfidf_matrix = data['tfidf_matrix']
id_to_idx = data['id_to_idx']
train_histories = data['train_histories']
valid_users = set(train_histories.keys())

def recommend_for_user(user_id, top_k=5):
    """Verilen kullanıcı ID'si için içerik tabanlı (TF-IDF + Cosine Similarity) Top-K öneri üretir."""
    if user_id not in train_histories:
        return None

    # 1. Kullanıcının geçmişte izlediği animeleri ve verdiği puanları alıyoruz
    items, ratings = train_histories[user_id]

    # 2. Kullanıcının kendi puan ortalamasının üzerindeki animeleri "beğenilenler" olarak seçiyoruz
    #    (Her kullanıcının puanlama sertliği farklı olduğu için kişisel ortalama eşik olarak kullanılır)
    threshold = ratings.mean()
    mask = ratings >= threshold
    liked_items = items[mask] if mask.any() else items
    liked_ratings = ratings[mask] if mask.any() else ratings

    # 3. Beğenilen animelerin TF-IDF matrisindeki satır indekslerini ve puanlarını eşleştiriyoruz
    liked_indices = [id_to_idx[i] for i in liked_items if i in id_to_idx]
    valid_ratings = np.array([r for i, r in zip(liked_items, liked_ratings) if i in id_to_idx], dtype=np.float32)

    # 4. Kullanıcı zevk profili vektörü: Beğenilen animelerin TF-IDF vektörlerinin puan ağırlıklı toplamı
    user_profile = tfidf_matrix[liked_indices].T @ valid_ratings

    # 5. Tüm animelerle benzerlik (Cosine Similarity) skorlarını tek bir seyrek matris çarpımıyla hesaplıyoruz
    #    (TF-IDF vektörleri L2-normalize olduğu için nokta çarpım doğrudan kosinüs benzerliğini verir)
    scores = np.asarray(tfidf_matrix @ user_profile).ravel()

    # 6. Kullanıcının daha önce izlediği animeleri tekrar önermemek için skorlarını -1.0 yapıp eliyoruz
    watched_indices = [id_to_idx[i] for i in items if i in id_to_idx]
    scores[watched_indices] = -1.0

    # 7. En yüksek skorlu ilk K (varsayılan 5) animeyi hızlıca seçip büyükten küçüğe sıralıyoruz
    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return anime_df.iloc[top_indices][['Anime-PlanetID', 'Name', 'Type', 'Tags', 'Rating Score']]

# --- ARAYÜZ (GUI) ÜST BİLGİ ---
st.title("🎬 Content-Based Anime Recommendation System")
st.markdown(
    "This system recommends **Top-5 personalized anime** based on user interaction history "
    "using **TF-IDF Vectorization** and **Cosine Similarity**."
)
st.divider()

# Ekranı 2 sütuna bölüyoruz: Sol sütun (giriş kontrolü), Sağ sütun (öneri tablosu)
col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("User Input")
    # Kullanıcıdan sayısal User ID girişi alıyoruz (sunum için varsayılan örnek: 20365)
    user_input = st.text_input("Enter User ID (e.g., 20365):", value="20365")
    generate_btn = st.button("Generate Recommendations", type="primary", use_container_width=True)
    # Test etmeyi kolaylaştırmak için aktif 5.000 kullanıcıdan örnek ID'ler gösteriyoruz
    st.caption("Sample valid User IDs (Active 5,000 cohort): 20365, " + ", ".join(map(str, list(valid_users)[:4])))

with col2:
    st.subheader("Top-5 Recommended Anime")
    if generate_btn:
        # Girdi doğrulama 1: Sayısal olmayan (geçersiz) girişlerde hata mesajı göster
        if not user_input.strip().isdigit():
            st.error("Invalid Input! Please enter a numeric User ID (e.g., 20365).")
        else:
            uid = int(user_input.strip())
            # Girdi doğrulama 2: Aktif 5.000 kullanıcı kohortunda olmayan ID'lerde uyarı göster
            if uid not in valid_users:
                st.warning(f"Unknown User ID ({uid}): Not found in the active 5,000 user training cohort.")
            else:
                # Geçerli kullanıcı için Top-5 öneriyi hesapla ve 1'den 5'e numaralandırarak tabloda göster
                recs = recommend_for_user(uid, top_k=5)
                if recs is not None and not recs.empty:
                    st.success(f"Personalized Top-5 recommendations generated for User ID: {uid}")
                    recs_display = recs.reset_index(drop=True)
                    recs_display.index = recs_display.index + 1
                    st.dataframe(recs_display, use_container_width=True)
                else:
                    st.warning("Could not generate recommendations for this user.")
