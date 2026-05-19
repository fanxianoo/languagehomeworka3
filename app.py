"""
自然语言处理课程演示应用 - Streamlit 多标签页实现
包含四个模块：
1. 传统统计模型（TF-IDF 与 LSA）
2. Word2Vec 训练与对比（CBOW vs Skip-Gram）
3. 预训练 GloVe 模型（词类比与相似度）
4. FastText 与句向量（子词特征、OOV 处理、句子平均池化）
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from gensim import downloader
from gensim.models import FastText, Word2Vec
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
NLTK_DATA_DIR = CACHE_DIR / "nltk_data"
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.append(str(NLTK_DATA_DIR))

os.environ.setdefault("NLTK_DATA", str(NLTK_DATA_DIR))


@st.cache_resource
def _ensure_nltk():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for finder, pkg in resources:
        try:
            nltk.data.find(finder)
        except LookupError:
            nltk.download(pkg, download_dir=str(NLTK_DATA_DIR), quiet=True)


_ensure_nltk()


st.set_page_config(page_title="NLP 课程演示", layout="wide")

if "sentences" not in st.session_state:
    st.session_state.sentences = []
if "word2vec_model" not in st.session_state:
    st.session_state.word2vec_model = None
if "fasttext_model" not in st.session_state:
    st.session_state.fasttext_model = None


tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 传统统计模型 (TF‑IDF & LSA)",
        "🧠 Word2Vec (CBOW vs Skip‑Gram)",
        "🌐 预训练 GloVe (词类比)",
        "🔤 FastText & 句向量",
    ]
)


with tab1:
    st.header("模块1：传统统计模型 - TF‑IDF 与 LSA 降维可视化")

    text_input = st.text_area("请输入英文语料（多行，包含若干句子）", height=200, key="corpus_input")

    if st.button("处理语料并生成结果", key="process1"):
        if not text_input.strip():
            st.warning("请先输入英文语料")
        else:
            sentences = nltk.sent_tokenize(text_input)
            sentences = [s.strip() for s in sentences if s.strip()]
            st.session_state.sentences = sentences
            st.success(f"成功切分为 {len(sentences)} 个句子")

            docs = sentences

            tfidf = TfidfVectorizer(stop_words="english")
            tfidf_matrix = tfidf.fit_transform(docs)
            feature_names = tfidf.get_feature_names_out()

            tfidf_sum = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
            top_indices = tfidf_sum.argsort()[-5:][::-1]
            top_keywords = [(feature_names[i], tfidf_sum[i]) for i in top_indices]

            st.subheader("TF‑IDF 矩阵信息")
            st.write(f"矩阵形状：`{tfidf_matrix.shape}` （文档数 × 词汇数）")
            tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)
            st.dataframe(tfidf_df.iloc[:5, :10], use_container_width=True)

            st.subheader("全局权重最高的 5 个关键词")
            for word, score in top_keywords:
                st.write(f"**{word}** : {score:.4f}")

            vectorizer = CountVectorizer(stop_words="english")
            count_matrix = vectorizer.fit_transform(docs)
            word_doc_matrix = count_matrix.T
            words = vectorizer.get_feature_names_out()

            svd = TruncatedSVD(n_components=2, random_state=42)
            word_coords = svd.fit_transform(word_doc_matrix)

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(word_coords[:, 0], word_coords[:, 1], alpha=0.6, s=30)
            n_label = min(30, len(words))
            top_word_indices = tfidf_sum.argsort()[-n_label:]
            for idx in top_word_indices:
                ax.annotate(words[idx], (word_coords[idx, 0], word_coords[idx, 1]), fontsize=8, alpha=0.8)
            ax.set_title("Word Embedding Visualization (TruncatedSVD, 2D Projection)")
            ax.set_xlabel("SVD Dimension 1")
            ax.set_ylabel("SVD Dimension 2")
            st.pyplot(fig)

    if st.session_state.sentences:
        st.info(f"💡 当前已存储 {len(st.session_state.sentences)} 个句子，可供模块2和模块4使用。")


with tab2:
    st.header("模块2：Word2Vec 训练与对比 (CBOW vs Skip‑Gram)")

    if not st.session_state.sentences:
        st.warning("⚠️ 请先在「模块1」中输入语料并点击「处理语料」，然后返回此处训练模型。")
    else:
        sentences_words = [nltk.word_tokenize(sent.lower()) for sent in st.session_state.sentences]
        sentences_words = [s for s in sentences_words if len(s) > 0]

        col1, col2 = st.columns(2)
        with col1:
            sg_choice = st.radio("训练架构", ["CBOW (sg=0)", "Skip‑Gram (sg=1)"], index=0)
            sg = 0 if sg_choice == "CBOW (sg=0)" else 1
        with col2:
            window = st.slider("上下文窗口大小 (window)", min_value=2, max_value=10, value=5, step=1)

        vector_size = st.slider("词向量维度 (vector_size)", min_value=50, max_value=300, value=100, step=50)
        min_count = st.number_input("忽略低频词 (min_count)", min_value=1, value=1, step=1)
        epochs = st.slider("训练轮数 (epochs)", min_value=5, max_value=20, value=5, step=1)

        if st.button("🚀 训练 Word2Vec 模型", key="train_w2v"):
            with st.spinner("训练中，请稍候..."):
                model = Word2Vec(
                    sentences=sentences_words,
                    vector_size=vector_size,
                    window=window,
                    sg=sg,
                    min_count=min_count,
                    epochs=epochs,
                    workers=1,
                )
                st.session_state.word2vec_model = model
                st.success("训练完成！")

        if st.session_state.word2vec_model is not None:
            st.subheader("查找相似词")
            word_input = st.text_input("输入一个英文单词", key="w2v_word")
            if word_input:
                try:
                    sims = st.session_state.word2vec_model.wv.most_similar(word_input, topn=5)
                    st.write("余弦相似度最高的 5 个词：")
                    for w, s in sims:
                        st.write(f"**{w}** : {s:.4f}")
                except KeyError:
                    st.error(f"词「{word_input}」不在词汇表中，请尝试其他单词。")
        else:
            st.info("尚未训练模型，请先点击上方按钮训练。")


with tab3:
    st.header("模块3：预训练 GloVe 模型 (词类比与相似度)")

    @st.cache_resource
    def load_glove_model():
        return downloader.load("glove-twitter-25")

    try:
        glove = load_glove_model()
        st.success("✅ 预训练模型 glove-twitter-25 加载成功（首次运行会自动下载）")
    except Exception as e:
        st.error(f"加载模型失败：{e}")
        glove = None

    if glove is not None:
        st.subheader("🔍 词类比 (Word Analogy)")
        st.markdown("计算 `A : B :: C : ?`  即 `Result = vec(A) - vec(B) + vec(C)`")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            a = st.text_input("A (例如: king)", key="glove_a")
        with col_b:
            b = st.text_input("B (例如: man)", key="glove_b")
        with col_c:
            c = st.text_input("C (例如: woman)", key="glove_c")

        if st.button("计算词类比", key="analogy"):
            if a and b and c:
                try:
                    vec_result = glove[a] - glove[b] + glove[c]
                    similar = glove.similar_by_vector(vec_result, topn=5)
                    st.write("最接近的单词（包括可能原词）：")
                    for word, score in similar:
                        st.write(f"**{word}** : {score:.4f}")
                except KeyError as e:
                    st.error(f"词汇「{e}」不在 GloVe 词汇表中")
            else:
                st.warning("请完整填写 A, B, C 三个单词")

        st.subheader("📏 词义相似度")
        w1 = st.text_input("单词 1", key="sim1")
        w2 = st.text_input("单词 2", key="sim2")
        if st.button("计算相似度", key="sim_calc"):
            if w1 and w2:
                try:
                    sim_score = glove.similarity(w1, w2)
                    st.write(f"余弦相似度：**{sim_score:.4f}**")
                except KeyError as e:
                    st.error(f"词汇「{e}」不在 GloVe 词汇表中")
            else:
                st.warning("请输入两个单词")


with tab4:
    st.header("模块4：FastText 与句向量 (子词特征 + 平均池化)")

    if not st.session_state.sentences:
        st.warning("⚠️ 请先在「模块1」中输入语料并点击「处理语料」，再返回此处训练 FastText。")
    else:
        sentences_words = [nltk.word_tokenize(sent.lower()) for sent in st.session_state.sentences]
        sentences_words = [s for s in sentences_words if len(s) > 0]

        if st.button("训练 FastText 模型", key="train_ft"):
            with st.spinner("训练 FastText 模型中..."):
                ft_model = FastText(sentences=sentences_words, vector_size=100, window=5, min_count=1, workers=1)
                st.session_state.fasttext_model = ft_model
                st.success("FastText 训练完成！")

        if st.session_state.fasttext_model is None:
            if st.button("快速训练默认 FastText (用于演示)"):
                with st.spinner("训练默认 FastText..."):
                    ft_model = FastText(sentences_words, vector_size=100, window=5, min_count=1, workers=1)
                    st.session_state.fasttext_model = ft_model
                    st.success("默认 FastText 训练完成")

        st.subheader("🧪 OOV 测试 (未登录词)")
        oov_word = st.text_input("输入一个可能拼写错误的词（如 'computeer'）", key="oov")
        if oov_word:
            w2v_model = st.session_state.word2vec_model
            if w2v_model is not None:
                try:
                    w2v_vec = w2v_model.wv[oov_word]
                    st.success(f"✅ Word2Vec 成功提取向量（形状 {w2v_vec.shape}）")
                except KeyError:
                    st.error("❌ Word2Vec: 未登录词 (KeyError)")
            else:
                st.warning("Word2Vec 模型未训练，请在模块2训练后再试")

            ft_model = st.session_state.fasttext_model
            if ft_model is not None:
                try:
                    ft_vec = ft_model.wv[oov_word]
                    st.success(f"✅ FastText 成功提取向量（形状 {ft_vec.shape}）")
                    sims = ft_model.wv.most_similar(oov_word, topn=5)
                    st.write("FastText 推测的最相似词：")
                    for w, s in sims:
                        st.write(f"**{w}** : {s:.4f}")
                except Exception as e:
                    st.error(f"FastText 处理异常: {e}")
            else:
                st.warning("FastText 模型未训练，请先点击上方训练按钮")

        st.subheader("📄 句向量相似度 (基于 FastText 词向量平均)")
        sent1 = st.text_area("句子 1", value="The quick brown fox jumps over the lazy dog.", height=80)
        sent2 = st.text_area("句子 2", value="A fast brown fox leaps over a sleepy dog.", height=80)

        if st.button("计算句向量相似度", key="sent_sim"):
            if st.session_state.fasttext_model is None:
                st.warning("请先训练 FastText 模型")
            else:
                ft_model = st.session_state.fasttext_model

                def sentence_vector(sentence: str):
                    words = nltk.word_tokenize(sentence.lower())
                    vectors = []
                    for w in words:
                        try:
                            vec = ft_model.wv.get_vector(w)
                            vectors.append(vec)
                        except Exception:
                            continue
                    if not vectors:
                        return np.zeros(ft_model.vector_size)
                    return np.mean(vectors, axis=0)

                vec1 = sentence_vector(sent1)
                vec2 = sentence_vector(sent2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                sim = 0.0 if norm1 == 0 or norm2 == 0 else float(np.dot(vec1, vec2) / (norm1 * norm2))
                st.write(f"余弦相似度：**{sim:.4f}**")
