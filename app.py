import os
import json
import io
import warnings
import pandas as pd
from PIL import Image, ImageEnhance
import fitz  # PyMuPDF
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics import f1_score
import re

warnings.filterwarnings('ignore')

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Document Intelligence System", layout="wide")
st.title("📄 Advanced Document Processing System")
st.write("Загрузите документ для извлечения структурированных данных и расчета метрик")

load_dotenv()
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")

# ---------------- OCR + GEMINI ----------------
@st.cache_resource
def load_easyocr():
    try:
        import easyocr
        reader = easyocr.Reader(['en', 'ru'], gpu=False)
        return reader
    except Exception as e:
        st.sidebar.error(f"❌ OCR load error: {e}")
        return None


@st.cache_resource
def load_gemini_model(api_key):
    if not api_key:
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("models/gemini-1.5-flash")
    except Exception as e:
        st.sidebar.warning(f"⚠️ Gemini not available: {e}")
        return None


# ---------------- PROCESSOR ----------------
class DocumentProcessor:
    def __init__(self, ocr_reader, gemini_model):
        self.ocr_reader = ocr_reader
        self.gemini_model = gemini_model

    def preprocess_image(self, image: Image.Image):
        if image.mode != 'RGB':
            image = image.convert('RGB')
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.8)
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.8)
        return image

    def extract_text_easyocr(self, image):
        import numpy as np
        image_np = np.array(image)
        results = self.ocr_reader.readtext(image_np, detail=0, paragraph=True)
        return "\n".join(results)

    def enhance_text_with_gemini(self, text: str) -> str:
        """Улучшение OCR-текста через Gemini"""
        if not self.gemini_model:
            return text
        try:
            response = self.gemini_model.generate_content(
                f"Исправь OCR ошибки и приведи текст к читаемому виду:\n{text[:2000]}"
            )
            return response.text
        except Exception:
            return text

    def fallback_regex_extraction(self, text: str):
        """Резервное извлечение данных, если Gemini вернул NULL"""
        data = {
            "document_type": None,
            "sender": None,
            "receiver": None,
            "date": None,
            "amount": None,
            "description": None,
            "contract_number": None,
            "currency": None,
        }

        m = re.search(r"ДОГОВОР\s+[А-Яа-яA-Za-z\s]+", text)
        if m:
            data["document_type"] = m.group(0).strip()

        m = re.search(r"№\s*[\w-]+", text)
        if m:
            data["contract_number"] = m.group(0).replace("№", "").strip()

        m = re.search(r"(\d{1,2}\s+[А-Яа-я]+(?:\s+\d{4})?)", text)
        if m:
            data["date"] = m.group(0).strip()

        m = re.search(r"(\d+[.,]?\d*)\s*(тенге|руб|₸|KZT|RUB|USD)", text, re.IGNORECASE)
        if m:
            data["amount"] = m.group(1).replace(",", ".")
            data["currency"] = m.group(2)

        return {k: (v if v else "NULL") for k, v in data.items()}

    def extract_structured_data(self, text: str):
        """Попытка через Gemini, если не удалось — fallback"""
        if not self.gemini_model:
            return self.fallback_regex_extraction(text)

        prompt = f"""
        Извлеки данные в JSON (без ``` и других символов):
        {{
          "document_type": "...",
          "sender": "...",
          "receiver": "...",
          "date": "...",
          "amount": "...",
          "description": "...",
          "contract_number": "...",
          "currency": "..."
        }}

        Текст:
        {text[:2500]}
        """

        try:
            response = self.gemini_model.generate_content(prompt)
            txt = response.text.strip()
            txt = txt.replace("```json", "").replace("```", "").strip()
            data = json.loads(txt)

            # если Gemini вернул NULL — fallback
            if all(v in ["", "NULL", None] for v in data.values()):
                return self.fallback_regex_extraction(text)
            return data
        except Exception:
            return self.fallback_regex_extraction(text)


# ---------------- METRICS ----------------
def cer(ref, hyp):
    return levenshtein_distance(ref, hyp) / max(1, len(ref))


def wer(ref, hyp):
    ref_words, hyp_words = ref.split(), hyp.split()
    return levenshtein_distance(ref_words, hyp_words) / max(1, len(ref_words))


def levenshtein_distance(a, b):
    import numpy as np
    if isinstance(a, list):
        n, m = len(a), len(b)
        dp = np.zeros((n + 1, m + 1))
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        return int(dp[n][m])
    else:
        return levenshtein_distance(list(a), list(b))


def check_json_validity(data):
    try:
        json.dumps(data)
        return True
    except:
        return False


def check_schema_consistency(data):
    required = ["document_type", "sender", "receiver", "date", "amount", "description", "contract_number", "currency"]
    return all(k in data for k in required)


def evaluate_extraction(pred, gold):
    fields = gold.keys()
    results = {}
    y_true, y_pred = [], []
    for f in fields:
        gt = str(gold[f])
        pr = str(pred.get(f, ""))
        acc = int(gt == pr)
        results[f] = {"accuracy": acc}
        y_true.append(gt)
        y_pred.append(pr)
    f1 = f1_score(y_true, y_pred, average='micro')
    exact_match = int(all(gold[f] == pred.get(f, "") for f in fields))
    return results, f1, exact_match


# ---------------- FILE HANDLING ----------------
def process_pdf_file(uploaded_file):
    pdf_data = uploaded_file.getvalue()
    doc = fitz.open(stream=pdf_data, filetype="pdf")
    images = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap()
        image = Image.open(io.BytesIO(pix.tobytes("ppm")))
        images.append(image)
    doc.close()
    return images


def process_excel_file(uploaded_file):
    df = pd.read_excel(uploaded_file, engine='openpyxl', nrows=50)
    df = df.astype(str)  # фикс для Arrow
    text = "\n".join([f"{c}: {df[c].dropna().head(3).tolist()}" for c in df.columns])
    return text, df


def process_word_file(uploaded_file):
    from docx import Document
    doc = Document(io.BytesIO(uploaded_file.getvalue()))
    return "\n".join(p.text for p in doc.paragraphs)


# ---------------- MAIN ----------------
def main():
    gemini_key = st.sidebar.text_input("Gemini API Key", value=GEMINI_API_KEY or "", type="password")
    ocr_reader = load_easyocr()
    gemini_model = load_gemini_model(gemini_key)
    processor = DocumentProcessor(ocr_reader, gemini_model)

    uploaded_file = st.sidebar.file_uploader(
        "Загрузите документ", type=['png', 'jpg', 'jpeg', 'pdf', 'xlsx', 'xls', 'csv', 'txt', 'doc', 'docx']
    )
    gold_json = st.sidebar.text_area("Эталонный JSON (для метрик)")

    if uploaded_file:
        if uploaded_file.type.startswith('image/'):
            image = Image.open(uploaded_file)
            st.image(image, caption="Документ")
            text = processor.extract_text_easyocr(image)

        elif uploaded_file.type == 'application/pdf':
            images = process_pdf_file(uploaded_file)
            text_list = []
            for i, img in enumerate(images):
                st.image(img, caption=f"PDF страница {i + 1}")
                page_text = processor.extract_text_easyocr(img)
                text_list.append(page_text)
            text = "\n\n".join(text_list)

        elif 'excel' in uploaded_file.type or uploaded_file.name.endswith(('xls', 'xlsx', 'csv')):
            text, df = process_excel_file(uploaded_file)
            st.dataframe(df.head())

        elif 'word' in uploaded_file.type or uploaded_file.name.endswith(('doc', 'docx')):
            text = process_word_file(uploaded_file)

        elif uploaded_file.type in ["text/plain", "text/csv"]:
            text = uploaded_file.getvalue().decode("utf-8", errors="ignore")

        else:
            st.error("❌ Неподдерживаемый тип файла")
            return

        # сначала улучшаем текст
        enhanced_text = processor.enhance_text_with_gemini(text)

        st.subheader("🔍 Извлечённый текст")
        st.text_area("OCR", enhanced_text, height=200)

        structured = processor.extract_structured_data(enhanced_text)
        st.subheader("📊 Структурированные данные")
        st.json(structured)

        # Метрики
        if gold_json:
            try:
                gold = json.loads(gold_json)
                results, f1, exact = evaluate_extraction(structured, gold)
                st.write("### Метрики по извлечению")
                st.json(results)
                st.info(f"F1-score: {f1:.2f}, Exact Match: {exact}")
            except Exception as e:
                st.error(f"Ошибка разбора эталона: {e}")

        st.write("### Структурность")
        st.write("JSON Validity:", check_json_validity(structured))
        st.write("Schema Consistency:", check_schema_consistency(structured))


if __name__ == "__main__":
    main()
