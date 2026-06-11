"""
app.py  –  English → Telugu Translator  |  Frontend only
══════════════════════════════════════════════════════════
This file contains ONLY the Streamlit UI and inference logic.
All model architecture, training, and saving lives in the notebook:
    tra_e-t_.ipynb

Before running this app, execute the notebook end-to-end so that
the following files are generated in the same directory:
    translator_model.keras  ← trained Keras model
    src_vocab.json          ← English tokenizer vocabulary
    tgt_vocab.json          ← Telugu tokenizer vocabulary
    vec_config.json         ← vocab_size & sequence_length

Run:
    streamlit run app.py
"""

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.models import load_model

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="English → Telugu Translator",
    page_icon="🌐",
    layout="centered",
)

# ── Training phrases (for quick-pick UI and reference table) ──
TRAINING_PAIRS = [
    ("i am a student",          "నేను ఒక విద్యార్థిని"),
    ("how are you",             "మీరు ఎలా ఉన్నారు"),
    ("i love machine learning", "నాకు మెషిన్ లెర్నింగ్ అంటే ఇష్టం"),
    ("good morning",            "శుభోదయం"),
    ("thank you",               "ధన్యవాదాలు"),
    ("see you later",           "తర్వాత కలుద్దాం"),
    ("what is your name",       "మీ పేరు ఏమిటి"),
    ("where are you going",     "మీరు ఎక్కడికి వెళుతున్నారు"),
    ("i like coffee",           "నాకు కాఫీ ఇష్టం"),
    ("welcome",                 "స్వాగతం"),
]

# ─────────────────────────────────────────────────────────────
# LOAD ARTIFACTS  (cached for the entire Streamlit session)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_backend():
    """
    Loads the .keras model and reconstructs both TextVectorization
    layers from the JSON vocab files saved by the notebook.

    Returns
    -------
    model       : loaded Keras model
    src_vec     : English TextVectorization layer
    tgt_vec     : Telugu TextVectorization layer
    idx_lookup  : dict  { token_id -> Telugu word }
    seq_len     : int   max sequence length
    """
    # 1. Vectorizer config (vocab_size, sequence_length)
    with open("vec_config.json", "r") as f:
        cfg = json.load(f)
    vocab_size      = cfg["vocab_size"]
    sequence_length = cfg["sequence_length"]

    # 2. Reconstruct English vectorizer from saved vocabulary
    with open("src_vocab.json", "r", encoding="utf-8") as f:
        src_vocab = json.load(f)
    src_vec = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    src_vec.set_vocabulary(src_vocab)

    # 3. Reconstruct Telugu vectorizer from saved vocabulary
    with open("tgt_vocab.json", "r", encoding="utf-8") as f:
        tgt_vocab = json.load(f)
    tgt_vec = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    tgt_vec.set_vocabulary(tgt_vocab)

    # 4. Token-id → Telugu word lookup table
    idx_lookup = dict(enumerate(tgt_vocab))

    # 5. Load the trained model saved by the notebook
    #    custom_objects needed because the model uses custom Keras layers
    #    defined in the notebook (PositionalEmbedding, TransformerEncoder,
    #    TransformerDecoder).  Keras serialises their configs into the .keras
    #    file, so passing custom_objects lets it reconstruct them correctly.
    from tensorflow.keras.layers import (
        MultiHeadAttention, LayerNormalization, Embedding, Dense
    )

    # Re-declare the custom layers so Keras can deserialise them
    class PositionalEmbedding(tf.keras.layers.Layer):
        def __init__(self, vocab_size, embed_dim, sequence_length, **kw):
            super().__init__(**kw)
            self.token_emb      = Embedding(input_dim=vocab_size, output_dim=embed_dim)
            self.pos_emb        = Embedding(input_dim=sequence_length, output_dim=embed_dim)
            self.sequence_length = sequence_length
            # store for get_config
            self._vocab_size    = vocab_size
            self._embed_dim     = embed_dim

        def call(self, inputs):
            length    = tf.shape(inputs)[-1]
            positions = tf.range(start=0, limit=length, delta=1)
            return self.token_emb(inputs) + self.pos_emb(positions)

        def get_config(self):
            cfg = super().get_config()
            cfg.update(vocab_size=self._vocab_size,
                       embed_dim=self._embed_dim,
                       sequence_length=self.sequence_length)
            return cfg

    class TransformerEncoder(tf.keras.layers.Layer):
        def __init__(self, embed_dim, num_heads, dense_dim, **kw):
            super().__init__(**kw)
            self.attention  = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
            self.dense_proj = tf.keras.Sequential([
                Dense(dense_dim, activation="relu"),
                Dense(embed_dim),
            ])
            self.layernorm1 = LayerNormalization()
            self.layernorm2 = LayerNormalization()
            self._embed_dim = embed_dim
            self._num_heads = num_heads
            self._dense_dim = dense_dim

        def call(self, inputs):
            attn  = self.attention(inputs, inputs)
            x     = self.layernorm1(inputs + attn)
            proj  = self.dense_proj(x)
            return self.layernorm2(x + proj)

        def get_config(self):
            cfg = super().get_config()
            cfg.update(embed_dim=self._embed_dim,
                       num_heads=self._num_heads,
                       dense_dim=self._dense_dim)
            return cfg

    class TransformerDecoder(tf.keras.layers.Layer):
        def __init__(self, embed_dim, dense_dim, num_heads, **kw):
            super().__init__(**kw)
            self.self_attention  = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
            self.cross_attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
            self.ffn = tf.keras.Sequential([
                Dense(dense_dim, activation="relu"),
                Dense(embed_dim),
            ])
            self.layernorm1 = LayerNormalization()
            self.layernorm2 = LayerNormalization()
            self.layernorm3 = LayerNormalization()
            self._embed_dim = embed_dim
            self._dense_dim = dense_dim
            self._num_heads = num_heads

        def call(self, inputs, encoder_outputs):
            a1   = self.self_attention(query=inputs, value=inputs,
                                       key=inputs, use_causal_mask=True)
            out1 = self.layernorm1(inputs + a1)
            a2   = self.cross_attention(out1, encoder_outputs)
            out2 = self.layernorm2(out1 + a2)
            ffn  = self.ffn(out2)
            return self.layernorm3(out2 + ffn)

        def get_config(self):
            cfg = super().get_config()
            cfg.update(embed_dim=self._embed_dim,
                       dense_dim=self._dense_dim,
                       num_heads=self._num_heads)
            return cfg

    model = load_model(
        "translator_model.keras",
        custom_objects={
            "PositionalEmbedding": PositionalEmbedding,
            "TransformerEncoder":  TransformerEncoder,
            "TransformerDecoder":  TransformerDecoder,
        },
    )

    return model, src_vec, tgt_vec, idx_lookup, sequence_length


# ─────────────────────────────────────────────────────────────
# INFERENCE  –  greedy auto-regressive decoding
# (mirrors the prediction loop from the notebook exactly)
# ─────────────────────────────────────────────────────────────

def translate(sentence: str, model, src_vec, tgt_vec, idx_lookup, seq_len) -> str:
    enc_in  = src_vec([sentence.lower()])
    decoded = "Start"

    for i in range(seq_len):
        tok_target  = tgt_vec([decoded])
        predictions = model.predict([enc_in, tok_target], verbose=0)
        token_id    = int(np.argmax(predictions[0, i, :]))
        token       = idx_lookup.get(token_id, "")

        if token.lower() == "end":
            break
        decoded += " " + token

    result = decoded.replace("Start", "").strip()
    return result or "⚠️  Could not decode — try one of the training phrases."


# ─────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────

st.markdown(
    """
    <h1 style='text-align:center; font-size:2.2rem;'>🌐 English → Telugu Translator</h1>
    <p style='text-align:center; color:gray; margin-top:-10px;'>
        Custom Transformer built from scratch &nbsp;·&nbsp; TensorFlow &nbsp;·&nbsp; Celebal Technologies
    </p>
    """,
    unsafe_allow_html=True,
)
st.divider()

# ── Load model artifacts ──────────────────────────────────────
try:
    with st.spinner("Loading model from notebook artifacts…"):
        model, src_vec, tgt_vec, idx_lookup, seq_len = load_backend()
    st.success("✅  Model loaded successfully!")

except FileNotFoundError as e:
    st.error(
        "**Model artifacts not found.**\n\n"
        "Run all cells in `tra_e-t_.ipynb` — including the final "
        "**Save Artifacts** cell — so that `translator_model.keras`, "
        "`src_vocab.json`, `tgt_vocab.json`, and `vec_config.json` "
        "appear in the same folder as `app.py`.\n\n"
        f"Missing: `{e.filename}`"
    )
    st.stop()

# ── Quick-pick buttons ────────────────────────────────────────
st.markdown("#### 💡 Try a Training Phrase")
cols = st.columns(5)
clicked_phrase = None
for i, (eng, _) in enumerate(TRAINING_PAIRS):
    if cols[i % 5].button(eng, key=f"qp_{i}", use_container_width=True):
        clicked_phrase = eng

# ── Free-text input ───────────────────────────────────────────
st.markdown("#### ✍️  Or Type Your Own")
user_input = st.text_input(
    label="English sentence",
    value=clicked_phrase or "",
    placeholder="e.g.  good morning",
    label_visibility="collapsed",
)

translate_btn = st.button("Translate  ➜", type="primary", use_container_width=True)

# ── Run translation ───────────────────────────────────────────
query = (user_input or clicked_phrase or "").strip()

if (translate_btn or clicked_phrase) and query:
    with st.spinner("Translating…"):
        result = translate(query, model, src_vec, tgt_vec, idx_lookup, seq_len)

    st.divider()
    col_en, col_te = st.columns(2)
    with col_en:
        st.markdown("**🇬🇧 English**")
        st.info(query)
    with col_te:
        st.markdown("**🇮🇳 Telugu**")
        st.success(result)

elif (translate_btn or clicked_phrase) and not query:
    st.warning("Please enter a sentence or click one of the quick-pick buttons above.")

# ── Training pairs reference ──────────────────────────────────
with st.expander("📚 View Training Pairs (10 sentences)"):
    st.markdown("The Transformer was trained on these English ↔ Telugu pairs:")
    for eng, tel in TRAINING_PAIRS:
        st.markdown(f"- **{eng}** → {tel}")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:gray; font-size:0.8rem;'>"
    "Transformer from scratch &nbsp;·&nbsp; TensorFlow &nbsp;·&nbsp; Streamlit &nbsp;·&nbsp;"
    " <em>Backend: tra_e-t_.ipynb</em>"
    "</p>",
    unsafe_allow_html=True,
)