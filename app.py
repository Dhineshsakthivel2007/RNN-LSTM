import streamlit as st
import numpy as np
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# 🔹 App Title
# -----------------------------
st.title("🌐 Seq2Seq LSTM Translator (Working Inference Version)")

# -----------------------------
# 🔹 Load Model & Tokenizer
# -----------------------------
try:
    model = load_model("model.keras", compile=False)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    model = None

try:
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer_json = f.read()
        tokenizer = tokenizer_from_json(tokenizer_json)
    st.info("🔠 Tokenizer loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading tokenizer: {e}")
    tokenizer = None

# -----------------------------
# 🔹 User Input
# -----------------------------
user_text = st.text_input("Enter a sentence to translate:")

# -----------------------------
# 🔹 Inference (Word-by-Word Decoding)
# -----------------------------
if st.button("Translate"):
    if not user_text.strip():
        st.warning("⚠️ Please enter text to translate.")
    elif model is None or tokenizer is None:
        st.error("🚫 Model or tokenizer not loaded properly.")
    else:
        try:
            input_shapes = [inp.shape for inp in model.inputs]
            max_len_src = input_shapes[0][1] or 80
            max_len_trg = input_shapes[1][1] or 80 # adjust to your target length

            # Encode input text
            seq = tokenizer.texts_to_sequences([user_text])
            encoder_input = pad_sequences(seq, maxlen=max_len_src, padding="post")

            # Prepare initial decoder input: start token
            start_token = tokenizer.word_index.get('<start>', 1)
            end_token = tokenizer.word_index.get('<end>', 2)

            decoder_input = np.zeros((1, max_len_trg))
            decoder_input[0, 0] = start_token

            # Initialize result
            output_tokens = []

            for i in range(1, max_len_trg):
                preds = model.predict([encoder_input, decoder_input], verbose=0)
                pred_id = np.argmax(preds[0, i - 1, :])  # predict next token

                if pred_id == 0:
                    break
                output_tokens.append(pred_id)

                # Feed predicted token back into decoder
                decoder_input[0, i] = pred_id

                # Stop if end token found
                if pred_id == end_token:
                    break

            # Convert tokens → words
            inv_map = {v: k for k, v in tokenizer.word_index.items()}
            predicted_words = [inv_map.get(t, '') for t in output_tokens if t != 0]

            translated_text = " ".join(predicted_words)
            st.subheader("🟩 Translated Sentence:")
            st.write(translated_text if translated_text.strip() else "(empty output)")

        except Exception as e:
            st.error(f"🚨 Error during translation: {e}")
