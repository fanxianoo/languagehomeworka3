# NLP 课程演示（Streamlit）

四个模块：

1. 传统统计模型（TF‑IDF 与 LSA）
2. Word2Vec（CBOW vs Skip‑Gram）
3. 预训练 GloVe（词类比与相似度）
4. FastText（OOV 处理）与句向量相似度

## 在线使用（Streamlit Community Cloud）

1. 将本目录作为一个独立仓库推到 GitHub（仓库根目录包含 `app.py`）。
2. 打开 https://streamlit.io/cloud ，选择该仓库并部署。
3. 部署成功后会得到一个公开链接，其他人无需你本机开机即可直接访问。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 模型/资源下载与缓存

- NLTK 资源（`punkt` 等）：首次运行自动下载到本项目 `.cache/nltk_data/`，后续无需重复下载。
- GloVe 预训练模型（`glove-twitter-25`）：首次运行会自动下载并缓存（由 gensim 管理缓存目录），后续无需重复下载。
