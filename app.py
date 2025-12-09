import os

os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load model/tokenizer once at startup
model_name = "facebook/nllb-200-1.3B"
tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=False)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, force_download=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Supported languages
LANGUAGES = {
    "English": "eng_Latn",
    "Spanish": "spa_Latn",
    "Catalan": "cat_Latn",
    "Italian": "ita_Latn",
}


def translate(text, source_lang, target_lang):
    if not text.strip():
        return ""

    if source_lang == target_lang:
        return text

    tokenizer.src_lang = LANGUAGES[source_lang]
    encoded = tokenizer(text, return_tensors="pt").to(device)

    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids([LANGUAGES[target_lang]]),
        max_length=100,
    )

    translated_text = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
    return translated_text


# Gradio Interface
with gr.Blocks(title="Translator") as demo:
    gr.Markdown("## 🌍 Local Translator")

    with gr.Row():
        source_lang = gr.Dropdown(
            choices=list(LANGUAGES.keys()), value="Italian", label="Source Language"
        )
        target_lang = gr.Dropdown(
            choices=list(LANGUAGES.keys()), value="Catalan", label="Target Language"
        )

    input_text = gr.Textbox(lines=4, placeholder="Enter text to translate...", label="Input")
    output_text = gr.Textbox(lines=4, label="Translation")

    translate_btn = gr.Button("Translate")

    translate_btn.click(
        fn=translate, inputs=[input_text, source_lang, target_lang], outputs=output_text
    )

# Launch the app
if __name__ == "__main__":
    demo.launch()
