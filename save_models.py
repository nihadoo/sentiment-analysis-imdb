"""
╔══════════════════════════════════════════════════════════════╗
║  save_models.py                                              ║
║  Run this ONCE after training to save all models to disk.   ║
║  Place this file in the same folder as your notebook.       ║
╚══════════════════════════════════════════════════════════════╝

Add this cell at the END of your training notebook,
or run this as a standalone Python script.
"""

import pickle

# ── Save Keras Models ─────────────────────────────────────────
model_ann.save("model_ann.h5")
model_lstm.save("model_lstm.h5")
model_lstm_sgd.save("model_lstm_sgd.h5")

# ── Save Sklearn / Keras preprocessing objects ────────────────
with open("tfidf.pkl",     "wb") as f: pickle.dump(tfidf,     f)
with open("tokenizer.pkl", "wb") as f: pickle.dump(tokenizer, f)

print("✓ All models and preprocessors saved successfully.")
print("  Files created:")
print("    model_ann.h5")
print("    model_lstm.h5")
print("    model_lstm_sgd.h5")
print("    tfidf.pkl")
print("    tokenizer.pkl")
