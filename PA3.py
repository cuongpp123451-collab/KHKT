import os
import json
import hashlib
from io import BytesIO
import re
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from PIL import Image
import pytesseract
from typing import List, Dict, Optional

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

load_dotenv()

try:
    from groq import Groq
except Exception:
    Groq = None

# =========================
# CẤU HÌNH GIAO DIỆN CHUNG
# =========================
st.set_page_config(
    page_title="Hệ thống Trợ lý Học tập THPT (Toán 10 & Vật lý 11)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
MODEL_DISPLAY_NAME = MODEL_NAME.rsplit("/", 1)[-1]


def render_math_text(text: str) -> str:
    """Render plain text safely without converting normal Vietnamese sentences into malformed math blocks."""
    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Keep explicit LaTeX fragments, but avoid auto-wrapping ordinary Vietnamese prose.
    text = text.replace(r"\[", "$$").replace(r"\]", "$$")
    text = text.replace(r"\(", "$").replace(r"\)", "$")

    # Fix common spacing issues from OCR or model output without breaking formulas.
    text = re.sub(r"(?<=[A-Za-zÀ-ỹ0-9])\s*=\s*(?=[A-Za-z0-9ΔαβγδϵπωΩ])", " = ", text)
    text = re.sub(r"(?<=\d)\s*(?=[A-Za-zÀ-ỹμ°%])", " ", text)
    text = re.sub(r"(?<=[A-Za-zÀ-ỹ])\s*(?=[.,;:?!])", "", text)
    text = re.sub(r"(?<=[.,;:?!])(?=\S)", " ", text)
    return text


def safe_render_markdown(text: str):
    """Safely render markdown; fall back to plain text if rendering fails."""
    rendered = render_math_text(text)
    try:
        st.markdown(rendered)
    except Exception:
        st.text(rendered)


def get_secret_or_env(key: str) -> str:
    val = os.getenv(key, "").strip()
    if not val:
        try:
            val = str(st.secrets.get(key, "")).strip()
        except Exception:
            val = ""
    return val


def extract_text_from_image(uploaded_file) -> str:
    """Extract Vietnamese text and formulas from an uploaded image."""
    image = Image.open(BytesIO(uploaded_file.getvalue()))
    text = pytesseract.image_to_string(image, lang="vie+eng")
    return text.strip()


def transcribe_audio(audio_file) -> str:
    """Transcribe a recorded audio clip with Groq Whisper."""
    api_key = get_secret_or_env("GROQ_API_KEY")
    if not api_key or Groq is None:
        return ""
    audio_bytes = audio_file.getvalue()
    transcription = Groq(api_key=api_key).audio.transcriptions.create(
        file=(audio_file.name or "recording.wav", audio_bytes),
        model="whisper-large-v3-turbo",
        language="vi",
        response_format="json",
    )
    return transcription.text.strip()


# =========================
# DỮ LIỆU GỐC & LOCAL RAG HOÀN CHỈNH CHO TOÁN 10 & VẬT LÝ 11
# =========================
CURRICULUM_BY_SUBJECT: Dict[str, Dict[str, Dict]] = {
    "Toán 10": {
        "Chương I - Mệnh đề toán học, tập hợp": {
            "summary": "Nền tảng logic của Toán 10: mệnh đề, tập hợp, phép toán trên tập hợp.",
            "sections": [
                "Mệnh đề toán học",
                "Tập hợp. Các phép toán trên tập hợp",
                "Bài tập vận dụng",
            ],
            "cheat_sheet": [
                "Mệnh đề: câu khẳng định có tính đúng hoặc sai (không vừa đúng vừa sai).",
                "Tập hợp: ký hiệu $x \\in A$ (phần tử thuộc tập hợp), $A \\subset B$ (tập con).",
                "Các phép toán: Giao ($A \\cap B$), Hợp ($A \\cup B$), Hiệu ($A \\setminus B$).",
            ],
            "keywords": ["mệnh đề", "tập hợp", "giao", "hợp", "phần bù"],
            "sample_questions": [
                "Lập mệnh đề phủ định của mệnh đề: 'Mọi số thực bình phương đều không âm' và xét tính đúng sai?",
                "Cho hai tập hợp A = [-2; 3] và B = (1; 5]. Tìm giao, hợp và hiệu của hai tập hợp A và B?",
            ],
        },
        "Chương II - Bất phương trình và hệ BPT bậc nhất hai ẩn": {
            "summary": "Biểu diễn miền nghiệm và xử lý bất phương trình, hệ bất phương trình bậc nhất hai ẩn.",
            "sections": [
                "Bất phương trình bậc nhất hai ẩn",
                "Hệ bất phương trình bậc nhất hai ẩn",
                "Miền nghiệm trên mặt phẳng tọa độ",
            ],
            "cheat_sheet": [
                "BPT bậc nhất hai ẩn có dạng $ax + by \\le c$ (hoặc $<, >, \\ge$).",
                "Miền nghiệm là nửa mặt phẳng bờ là đường thẳng $ax + by = c$.",
            ],
            "keywords": ["bất phương trình", "hệ bất phương trình", "miền nghiệm"],
            "sample_questions": [
                "Trình bày các bước biểu diễn miền nghiệm của bất phương trình 2x - y + 4 >= 0 trên mặt phẳng tọa độ Oxy?",
                "Tìm giá trị lớn nhất của biểu thức F(x; y) = 3x + 2y trên miền đa giác nghiệm của hệ bất phương trình bậc nhất hai ẩn?",
            ],
        },
        "Chương III - Hàm số và đồ thị": {
            "summary": "Hàm số, đồ thị, hàm số bậc hai, tam thức bậc hai và ứng dụng.",
            "sections": [
                "Hàm số và đồ thị",
                "Hàm số bậc hai, đồ thị hàm số bậc hai",
                "Dấu của tam thức bậc hai",
                "Bất phương trình bậc hai một ẩn",
            ],
            "cheat_sheet": [
                "Hàm số bậc hai: $y = ax^2 + bx + c$ ($a \\ne 0$), đỉnh Parabol: $x_I = -\\frac{b}{2a}, y_I = -\\frac{\\Delta}{4a}$.",
                "Tam thức bậc hai $f(x) = ax^2 + bx + c$: cùng dấu với $a$ với mọi $x \\in \\mathbb{R}$ khi $a$ và $\\Delta < 0$.",
            ],
            "keywords": ["hàm số", "đồ thị", "bậc hai", "tam thức", "parabol"],
            "sample_questions": [
                "Xác định tọa độ đỉnh, trục đối xứng và khoảng đồng biến, nghịch biến của hàm số y = -x² + 4x - 3?",
                "Tìm tất cả các giá trị của tham số m để tam thức bậc hai f(x) = x² - 2(m - 1)x + m + 5 luôn dương với mọi x thuộc R?",
            ],
        },
        "Chương IV - Hệ thức lượng trong tam giác, vectơ": {
            "summary": "Hệ thức lượng giác, định lí cosin/sin và các phép toán vectơ.",
            "sections": [
                "Giá trị lượng giác của góc từ 0° đến 180°",
                "Định lí cosin và định lí sin",
                "Khái niệm vectơ và các phép toán vectơ",
                "Tích vô hướng của hai vectơ",
            ],
            "cheat_sheet": [
                "Định lí cosin: $a^2 = b^2 + c^2 - 2bc\\cos A$.",
                "Định lí sin: $\\frac{a}{\\sin A} = \\frac{b}{\\sin B} = \\frac{c}{\\sin C} = 2R$.",
                "Tích vô hướng: $\\vec{a}\\cdot\\vec{b} = |\\vec{a}|\\cdot|\\vec{b}|\\cdot\\cos(\\vec{a}, \\vec{b})$.",
            ],
            "keywords": ["lượng giác", "cosin", "sin", "vectơ", "tích vô hướng"],
            "sample_questions": [
                "Cho tam giác ABC có b = 7, c = 5 và góc A = 60°. Tính độ dài cạnh a, diện tích S và bán kính đường tròn ngoại tiếp R?",
                "Chứng minh rằng với 4 điểm A, B, C, D bất kì, ta luôn có vectơ AB + vectơ CD = vectơ AD + vectơ CB?",
            ],
        },
        "Chương V - Đại số tổ hợp": {
            "summary": "Quy tắc đếm, hoán vị, chỉnh hợp, tổ hợp và nhị thức Newton.",
            "sections": [
                "Quy tắc cộng và quy tắc nhân",
                "Hoán vị, chỉnh hợp, tổ hợp",
                "Nhị thức Newton",
            ],
            "cheat_sheet": [
                "Hoán vị: $P_n = n!$; Chỉnh hợp: $A_n^k = \\frac{n!}{(n-k)!}$; Tổ hợp: $C_n^k = \\frac{n!}{k!(n-k)!}$.",
                "Khai triển nhị thức Newton bậc 4 và bậc 5: $(a + b)^n = \\sum_{k=0}^{n} C_n^k a^{n-k} b^k$.",
            ],
            "keywords": ["tổ hợp", "hoán vị", "chỉnh hợp", "nhị thức newton"],
            "sample_questions": [
                "Khi nào dùng chỉnh hợp, khi nào dùng tổ hợp? Cho ví dụ phân biệt thực tế?",
                "Tìm hệ số của x³ trong khai triển nhị thức Newton của biểu thức (2x - 3)⁵?",
            ],
        },
        "Chương VI - Thống kê và xác suất": {
            "summary": "Số gần đúng, sai số, thống kê mô tả, xác suất biến cố.",
            "sections": [
                "Số gần đúng và sai số",
                "Các số đo xu thế trung tâm (Trung bình, trung vị, tứ phân vị, mốt)",
                "Các số đo mức độ phân tán (Khoảng biến thiên, khoảng tứ phân vị, phương sai, độ lệch chuẩn)",
                "Xác suất của biến cố",
            ],
            "cheat_sheet": [
                "Sai số tuyệt đối: $\\Delta_a = |\\bar{a} - a| \\le d$; Sai số tương đối: $\\delta_a = \\frac{\\Delta_a}{|a|} \\le \\frac{d}{|a|}$.",
                "Xác suất cổ điển: $P(A) = \\frac{n(A)}{n(\\Omega)}$; Biến cố đối: $P(\\bar{A}) = 1 - P(A)$.",
            ],
            "keywords": ["thống kê", "xác suất", "sai số", "trung bình", "phân tán"],
            "sample_questions": [
                "Giải thích ý nghĩa của khoảng tứ phân vị và độ lệch chuẩn trong việc đánh giá độ đồng đều của điểm thi?",
                "Một hộp có 5 bi đỏ và 4 bi xanh. Lấy ngẫu nhiên 3 viên bi. Tính xác suất để lấy được ít nhất 1 viên bi đỏ?",
            ],
        },
        "Chương VII - Phương pháp tọa độ trong mặt phẳng": {
            "summary": "Tọa độ vectơ, phương trình đường thẳng, đường tròn và ba đường conic.",
            "sections": [
                "Tọa độ của vectơ và điểm",
                "Phương trình đường thẳng",
                "Phương trình đường tròn",
                "Ba đường conic (Elip, Hypebol, Parabol)",
            ],
            "cheat_sheet": [
                "Đường thẳng tổng quát: $ax + by + c = 0$ có vectơ pháp tuyến $\\vec{n} = (a; b)$ và vectơ chỉ phương $\\vec{u} = (-b; a)$.",
                "Đường tròn tâm $I(a; b)$, bán kính $R$: $(x - a)^2 + (y - b)^2 = R^2$ (hoặc $x^2 + y^2 - 2ax - 2by + c = 0$ với $a^2 + b^2 - c > 0$).",
            ],
            "keywords": ["tọa độ", "đường thẳng", "đường tròn", "conic", "vectơ"],
            "sample_questions": [
                "Viết phương trình tổng quát của đường thẳng đi qua điểm M(2; -1) và vuông góc với đường thẳng 3x - 4y + 5 = 0?",
                "Tìm tọa độ tâm và bán kính của đường tròn (C): x² + y² - 6x + 8y - 11 = 0?",
            ],
        },
    },
    "Vật lý 11": {
        "Chương I - Dao động": {
            "summary": "Nghiên cứu dao động điều hòa, con lắc lò xo, con lắc đơn, sự chuyển hóa năng lượng, dao động tắt dần, cưỡng bức và hiện tượng cộng hưởng.",
            "sections": [
                "Bài 1. Dao động điều hoà",
                "Bài 2. Mô tả dao động điều hoà",
                "Bài 3. Vận tốc, gia tốc trong dao động điều hoà",
                "Bài 4. Bài tập về dao động điều hoà",
                "Bài 5. Động năng. Thế năng. Sự chuyển hoá năng lượng",
                "Bài 6. Dao động tắt dần. Dao động cưỡng bức. Cộng hưởng",
                "Bài 7. Bài tập về sự chuyển hoá năng lượng",
            ],
            "cheat_sheet": [
                "Phương trình li độ: $x = A\\cos(\\omega t + \\varphi)$ (với $A > 0$; $\\omega = \\frac{2\\pi}{T} = 2\\pi f$).",
                "Vận tốc: $v = -\\omega A\\sin(\\omega t + \\varphi) = \\pm\\omega\\sqrt{A^2 - x^2}$ ($v$ sớm pha $\\frac{\\pi}{2}$ so với $x$; $v_{\\max} = \\omega A$ tại VTCB).",
                "Gia tốc: $a = -\\omega^2 A\\cos(\\omega t + \\varphi) = -\\omega^2 x$ ($a$ ngược pha với $x$; $|a|_{\\max} = \\omega^2 A$ tại biên).",
                "Hệ thức độc lập thời gian: $\\left(\\frac{x}{A}\\right)^2 + \\left(\\frac{v}{\\omega A}\\right)^2 = 1 \\Rightarrow A = \\sqrt{x^2 + \\frac{v^2}{\\omega^2}}$.",
                "Cơ năng bảo toàn: $W = W_{\\text{đ}} + W_{\\text{t}} = \\frac{1}{2}m\\omega^2 x^2 + \\frac{1}{2}mv^2 = \\frac{1}{2}m\\omega^2 A^2 = \\frac{1}{2}kA^2$.",
                "Chu kì con lắc lò xo: $T = 2\\pi\\sqrt{\\frac{m}{k}}$; độ dãn tại VTCB thẳng đứng: $\\Delta l_0 = \\frac{mg}{k}$.",
                "Chu kì con lắc đơn ($\\alpha_0 \\le 10^\\circ$): $T = 2\\pi\\sqrt{\\frac{l}{g}}$; thế năng: $W_{\\text{t}} = mgl(1 - \\cos\\alpha) \\approx \\frac{1}{2}mgl\\alpha^2$.",
                "Dao động tắt dần trên mặt ngang: Độ giảm biên độ sau nửa chu kì $\\Delta A_{1/2} = \\frac{2\\mu mg}{k}$; Cộng hưởng khi $f = f_0$.",
            ],
            "keywords": ["dao động điều hòa", "li độ", "biên độ", "pha ban đầu", "con lắc lò xo", "con lắc đơn", "cơ năng", "cộng hưởng"],
            "sample_questions": [
                "Tại sao tần số riêng của hệ lò xo trong máy đo địa chấn phải nhỏ hơn rất nhiều tần số sóng địa chấn (30-40 Hz)?",
                "Một con lắc lò xo có k = 100 N/m, m = 200 g dao động với biên độ A = 5 cm. Tìm li độ khi động năng bằng 3 lần thế năng?",
            ],
        },
        "Chương II - Sóng": {
            "summary": "Khảo sát quá trình truyền sóng cơ, sóng âm, thang sóng điện từ, giao thoa sóng mặt nước, giao thoa ánh sáng khe Young và sóng dừng.",
            "sections": [
                "Bài 8. Mô tả sóng",
                "Bài 9. Sóng ngang. Sóng dọc. Sự truyền năng lượng của sóng cơ",
                "Bài 10. Thực hành: Đo tần số của sóng âm",
                "Bài 11. Sóng điện từ",
                "Bài 12. Giao thoa sóng",
                "Bài 13. Sóng dừng",
                "Bài 14. Bài tập về sóng",
                "Bài 15. Thực hành: Đo tốc độ truyền âm",
            ],
            "cheat_sheet": [
                "Bước sóng: $\\lambda = vT = \\frac{v}{f}$ ($v$ chỉ phụ thuộc bản chất môi trường: $v_{\\text{rắn}} > v_{\\text{lỏng}} > v_{\\text{khí}}$).",
                "Cường độ sóng: $I = \\frac{E}{S\\cdot\\Delta t}$ (đơn vị $\\text{W/m}^2$); Độ lệch pha hai điểm cách nhau $d$: $\\Delta\\varphi = \\frac{2\\pi d}{\\lambda}$.",
                "Thang sóng điện từ ($c = 3\\cdot 10^8\\text{ m/s}$): Sóng vô tuyến ($>1\\text{ mm}$) $\\rightarrow$ Hồng ngoại ($0,76\\text{ }\\mu\\text{m} - 1\\text{ mm}$) $\\rightarrow$ Ánh sáng nhìn thấy ($0,38 - 0,76\\text{ }\\mu\\text{m}$) $\\rightarrow$ Tử ngoại ($1 - 380\\text{ nm}$) $\\rightarrow$ Tia X ($30\\text{ pm} - 3\\text{ nm}$) $\\rightarrow$ Tia gamma ($<0,1\\text{ nm}$).",
                "Giao thoa hai nguồn cùng pha: Cực đại khi $d_2 - d_1 = k\\lambda$; Cực tiểu khi $d_2 - d_1 = (k + 0,5)\\lambda$.",
                "Giao thoa ánh sáng Young: Khoảng vân $i = \\frac{\\lambda D}{a}$; Vị trí vân sáng $x_s = ki$; Vị trí vân tối $x_t = (k + 0,5)i$.",
                "Sóng dừng hai đầu cố định: $L = n\\frac{\\lambda}{2}$ ($n = 1, 2, 3\\dots$ là số bụng sóng; số nút $= n + 1$).",
                "Sóng dừng một đầu cố định, một đầu tự do (ống khí một đầu kín, một đầu hở): $L = (2n + 1)\\frac{\\lambda}{4}$.",
            ],
            "keywords": ["bước sóng", "sóng ngang", "sóng dọc", "cường độ sóng", "sóng điện từ", "giao thoa Young", "khoảng vân", "sóng dừng"],
            "sample_questions": [
                "Giải thích nguyên tắc tạo sóng dừng trong đàn K'lông pút và sáo trúc?",
                "Trong thí nghiệm Young với a = 2 mm, D = 1,2 m, chiếu đồng thời hai bức xạ λ1 = 0,66 μm và λ2 = 0,55 μm. Tìm khoảng cách ngắn nhất giữa hai vân sáng cùng màu vân trung tâm?",
            ],
        },
        "Chương III - Điện trường": {
            "summary": "Tương tác tĩnh điện Coulomb, cường độ điện trường, chuyển động của hạt mang điện trong điện trường đều, thế năng điện, điện thế và tụ điện.",
            "sections": [
                "Bài 16. Lực tương tác giữa các điện tích",
                "Bài 17. Khái niệm điện trường",
                "Bài 18. Điện trường đều",
                "Bài 19. Thế năng điện",
                "Bài 20. Điện thế",
                "Bài 21. Tụ điện",
            ],
            "cheat_sheet": [
                "Định luật Coulomb: $F = k\\frac{|q_1 q_2|}{\\varepsilon r^2}$ với $k = \\frac{1}{4\\pi\\varepsilon_0} = 9\\cdot 10^9\\text{ Nm}^2/\\text{C}^2, \\varepsilon_0 = 8,85\\cdot 10^{-12}\\text{ C}^2/\\text{Nm}^2$.",
                "Cường độ điện trường: $E = \\frac{F}{|q|} = k\\frac{|Q|}{\\varepsilon r^2}$ ($\\text{V/m}$); Nguyên lí chồng chất: $\\vec{E} = \\vec{E}_1 + \\vec{E}_2$.",
                "Điện trường đều giữa hai bản phẳng: $E = \\frac{U}{d}$; Quỹ đạo hạt điện tích $q$ bay vuông góc vào $\\vec{E}$ đều là parabol: $y = \\frac{1}{2}\\frac{|q|U}{md}\\left(\\frac{x}{v_0}\\right)^2$.",
                "Công của lực điện: $A_{MN} = qEd = W_M - W_N = q(V_M - V_N) = qU_{MN}$ (không phụ thuộc hình dạng đường đi).",
                "Điện thế và Thế năng điện: $V_M = \\frac{A_{M\\infty}}{q} = \\frac{W_M}{q}$; Liên hệ cường độ điện trường và điện thế: $E = \\frac{U_{MN}}{d_{MN}}$.",
                "Điện dung tụ điện: $C = \\frac{Q}{U}$ ($1\\text{ }\\mu\\text{F} = 10^{-6}\\text{ F}, 1\\text{ nF} = 10^{-9}\\text{ F}, 1\\text{ pF} = 10^{-12}\\text{ F}$).",
                "Ghép tụ nối tiếp: $Q = Q_1 = Q_2, U = U_1 + U_2, \\frac{1}{C} = \\frac{1}{C_1} + \\frac{1}{C_2}$; Ghép song song: $U = U_1 = U_2, Q = Q_1 + Q_2, C = C_1 + C_2$.",
                "Năng lượng điện trường trong tụ điện: $W = \\frac{1}{2}QU = \\frac{1}{2}CU^2 = \\frac{Q^2}{2C}$.",
            ],
            "keywords": ["định luật Coulomb", "cường độ điện trường", "đường sức điện", "điện trường đều", "thế năng điện", "điện thế", "tụ điện", "điện dung"],
            "sample_questions": [
                "Giải thích cơ chế lọc bụi mịn PM2.5 bằng công nghệ phát ion âm OH- kết hợp với điện trường đều của Trái Đất?",
                "Hai bản phẳng cách nhau d = 12 cm, hiệu điện thế U = 24 V. Một electron bay vào chính giữa hai bản theo phương vuông góc đường sức với v_0 = 20000 m/s. Tính tầm xa theo phương Ox?",
            ],
        },
        "Chương IV - Dòng điện, mạch điện": {
            "summary": "Bản chất dòng điện, mật độ hạt tải điện, định luật Ohm, sự phụ thuộc nhiệt độ của điện trở (NTC/PTC), nguồn điện, năng lượng và công suất điện.",
            "sections": [
                "Bài 22. Cường độ dòng điện",
                "Bài 23. Điện trở. Định luật Ohm",
                "Bài 24. Nguồn điện",
                "Bài 25. Năng lượng và công suất điện",
                "Bài 26. Thực hành: Đo suất điện động và điện trở trong của pin điện hoá",
            ],
            "cheat_sheet": [
                "Cường độ dòng điện: $I = \\frac{\\Delta q}{\\Delta t} = Snve$ ($S$: tiết diện, $n$: mật độ hạt, $v$: tốc độ dịch chuyển có hướng, $e = 1,6\\cdot 10^{-19}\\text{ C}$).",
                "Định luật Ohm cho đoạn mạch: $I = \\frac{U}{R}$; Đường đặc trưng Vôn - Ampe của điện trở là đường thẳng qua gốc tọa độ có độ dốc $k = \\frac{1}{R}$.",
                "Sự phụ thuộc nhiệt độ của điện trở kim loại: $R = R_0[1 + \\alpha(t - t_0)]$; Nhiệt điện trở NTC có $R$ giảm khi $T$ tăng, PTC có $R$ tăng khi $T$ tăng.",
                "Suất điện động của nguồn điện: $\\mathcal{E} = \\frac{A_{\\text{lạ}}}{q}$; Công của nguồn: $A_{\\text{ng}} = \\mathcal{E}It$; Định luật Ohm toàn mạch: $I = \\frac{\\mathcal{E}}{R_N + r}$; Hiệu điện thế mạch ngoài: $U_N = \\mathcal{E} - Ir$.",
                "Điện năng tiêu thụ: $A = UIt$; Công suất điện: $P = UI$; Công suất tỏa nhiệt trên điện trở (Joule - Lenz): $P_{\\text{nhiệt}} = I^2 R = \\frac{U^2}{R}$.",
                "Công suất mạch ngoài cực đại: Khi $R_N = r$ thì $P_{\\max} = \\frac{\\mathcal{E}^2}{4r}$; Hiệu suất nguồn điện: $H = \\frac{U_N}{\\mathcal{E}} = \\frac{R_N}{R_N + r}$.",
            ],
            "keywords": ["cường độ dòng điện", "tốc độ dịch chuyển", "định luật Ohm", "điện trở nhiệt NTC", "suất điện động", "điện trở trong", "công suất điện"],
            "sample_questions": [
                "Trong một dây dẫn kim loại đường kính d = 2 mm có dòng điện I = 5 A, mật độ electron n = 8,45.10²⁸ hạt/m³. Tính tốc độ dịch chuyển có hướng của electron?",
                "Một nguồn điện có suất điện động E = 6 V, điện trở trong r = 2 Ω. Tìm giá trị điện trở mạch ngoài R để công suất tiêu thụ mạch ngoài đạt cực đại?",
            ],
        },
        "Chuyên đề I - Trường hấp dẫn": {
            "summary": "Định luật vạn vật hấp dẫn của Newton, cường độ trường hấp dẫn, thế năng hấp dẫn, thế hấp dẫn, vệ tinh địa tĩnh và các tốc độ vũ trụ.",
            "sections": [
                "Bài 1. Trường hấp dẫn",
                "Bài 2. Cường độ trường hấp dẫn",
                "Bài 3. Thế hấp dẫn và thế năng hấp dẫn",
            ],
            "cheat_sheet": [
                "Định luật vạn vật hấp dẫn: $F_{\\text{hd}} = G\\frac{m_1 m_2}{r^2}$ với hằng số hấp dẫn $G = 6,68\\cdot 10^{-11}\\text{ Nm}^2/\\text{kg}^2$.",
                "Cường độ trường hấp dẫn (gia tốc trọng trường): $g = \\frac{F_{\\text{hd}}}{m} = \\frac{GM}{r^2} = \\frac{GM_{\\text{TĐ}}}{(R + h)^2}$ (tại mặt đất $g_0 = \\frac{GM_{\\text{TĐ}}}{R^2} \\approx 9,81\\text{ m/s}^2$).",
                "Thế năng hấp dẫn (mốc ở vô cực): $W = -G\\frac{Mm}{r}$; Thế hấp dẫn: $\\Phi = \\frac{W}{m} = -\\frac{GM}{r}$ (đơn vị $\\text{J/kg}$ hoặc $\\text{m}^2/\\text{s}^2$).",
                "Tốc độ vũ trụ cấp 1 (bay tròn sát mặt đất): $v_1 = \\sqrt{\\frac{GM_{\\text{TĐ}}}{R}} = \\sqrt{gR} \\approx 7,9\\text{ km/s}$.",
                "Tốc độ vũ trụ cấp 2 (thoát khỏi trường hấp dẫn Trái Đất): $v_2 = \\sqrt{2}v_1 = \\sqrt{2gR} \\approx 11,2\\text{ km/s}$; Quỹ đạo địa tĩnh GEO ở độ cao $h = 35\\,786\\text{ km}$, chu kì $T = 24\\text{ h}$.",
            ],
            "keywords": ["lực hấp dẫn", "cân xoắn Cavendish", "cường độ trường hấp dẫn", "thế hấp dẫn", "mặt đẳng thế", "vệ tinh địa tĩnh", "tốc độ vũ trụ"],
            "sample_questions": [
                "Tại sao vệ tinh địa tĩnh Vinasat-1 và Vinasat-2 chuyển động quanh Trái Đất ở độ cao 35 786 km mà không bị rơi xuống mặt đất?",
                "Từ định luật II Newton và biểu thức lực hấp dẫn, hãy chứng minh công thức tính tốc độ vũ trụ cấp 1 của Trái Đất (v1 ≈ 7,9 km/s)?",
            ],
        },
        "Chuyên đề II - Truyền thông tin bằng sóng vô tuyến": {
            "summary": "Kĩ thuật biến điệu biên độ (AM), biến điệu tần số (FM), chuyển đổi tín hiệu tương tự - số (ADC/DAC) và bài toán suy giảm tín hiệu theo đơn vị Decibel.",
            "sections": [
                "Bài 4. Biến điệu",
                "Bài 5. Tín hiệu tương tự và tín hiệu số",
                "Bài 6. Suy giảm tín hiệu",
            ],
            "cheat_sheet": [
                "Biến điệu AM: Thay đổi biên độ sóng mang theo tín hiệu âm tần, giữ nguyên tần số và pha; Băng thông $B_{\\text{AM}} = 2f_m$ (kênh AM cách nhau $9 - 10\\text{ kHz}$, dải $526,5 - 1606,5\\text{ kHz}$).",
                "Biến điệu FM: Thay đổi tần số sóng mang theo biên độ âm tần bằng bộ VCO; Băng thông $B_{\\text{FM}} = 2(1 + \\beta)B$ (dải VHF $87,5 - 108\\text{ MHz}$, ít nhiễu hơn AM nhưng vùng phủ hẹp hơn).",
                "Tín hiệu tương tự (Analog) liên tục theo thời gian; Tín hiệu số (Digital) rời rạc theo các mức điện áp nhị phân ($0$ và $1$), chuyển đổi qua bộ ADC và DAC.",
                "Độ lợi / Suy giảm công suất tín hiệu: $L(\\text{B}) = \\lg\\left(\\frac{P_2}{P_1}\\right)$ (Bel); $L(\\text{dB}) = 10\\lg\\left(\\frac{P_2}{P_1}\\right)$ (Decibel).",
                "Công suất tính theo mW: $L(\\text{dBm}) = 10\\lg\\left(\\frac{P}{1\\text{ mW}}\\right)$; Suy hao trên đường cáp dài $L$ (km) với hệ số $\\alpha$ (dB/km): $\\Delta L = \\alpha\\cdot L$.",
            ],
            "keywords": ["biến điệu AM", "biến điệu FM", "sóng mang", "băng thông", "tín hiệu tương tự", "tín hiệu số", "ADC và DAC", "suy giảm tín hiệu", "Decibel"],
            "sample_questions": [
                "So sánh ưu, nhược điểm giữa biến điệu AM và biến điệu FM về chất lượng âm thanh, khả năng chống nhiễu và phạm vi phủ sóng?",
                "Cho công suất tín hiệu đầu vào cáp sợi quang là P1 = 2 mW, hệ số suy giảm là 0,3 dB/km. Tính công suất tín hiệu ở đầu ra sau khi truyền đi 5 km?",
            ],
        },
        "Chuyên đề III - Mở đầu điện tử học": {
            "summary": "Nguyên lí hoạt động của cảm biến (quang điện trở, nhiệt điện trở), bộ khuếch đại thuật toán (Op-Amp), thiết bị đầu ra (Relay, LED) và thiết kế mạch tự động.",
            "sections": [
                "Bài 7. Cảm biến",
                "Bài 8. Bộ khuếch đại thuật toán và thiết bị đầu ra",
                "Bài 9. Mạch điện ứng dụng đơn giản có sử dụng thiết bị đầu ra",
            ],
            "cheat_sheet": [
                "Quang điện trở (LDR): Điện trở giảm mạnh (từ vài $\\text{M}\\Omega$ xuống vài trăm $\\Omega$) khi cường độ ánh sáng chiếu vào tăng.",
                "Nhiệt điện trở (Thermistor): Loại NTC giảm điện trở khi nhiệt độ tăng (dùng đo/kiểm soát nhiệt); loại PTC tăng điện trở khi nhiệt độ tăng (bảo vệ quá nhiệt).",
                "Mạch phân áp cảm biến: $U_{R_s} = \\mathcal{E}\\cdot\\frac{R_s}{R + R_s}$ biến sự thay đổi điện trở $R_s$ thành tín hiệu điện áp đưa vào Op-Amp.",
                "Bộ khuếch đại thuật toán (Op-Amp): Hệ số khuếch đại $K = \\frac{U_{\\text{ra}}}{U_{\\text{vào}}}$ rất lớn; So sánh điện áp lối vào không đảo ($V_+$) và lối vào đảo ($V_-$): Nếu $V_+ > V_-$ thì $U_{\\text{ra}} = +V_{cc}$ (mức cao), ngược lại $U_{\\text{ra}} = -V_{cc}$ (mức thấp).",
                "Ghép nối thiết bị đầu ra: Mắc nối tiếp Diode trước cuộn dây Relay để chặn dòng khi $U_{\\text{ra}}$ âm; Mắc nối tiếp điện trở hạn dòng $R$ với đèn LED để tránh cháy LED (do $U_{\\text{LED}} \\approx 2\\text{ V}$).",
            ],
            "keywords": ["cảm biến", "quang điện trở", "nhiệt điện trở NTC", "khuếch đại thuật toán", "Op-Amp", "relay điện từ", "diode phát quang LED", "mạch tự động"],
            "sample_questions": [
                "Giải thích nguyên lí hoạt động của mạch điện tự động bật đèn khi trời tối sử dụng quang điện trở, bộ khuếch đại thuật toán (Op-Amp) và relay?",
                "Tại sao trong mạch điều khiển bằng Op-Amp, người ta phải mắc thêm một diode trước relay điện từ và mắc nối tiếp một điện trở với đèn LED?",
            ],
        },
    },
}


# =========================
# BỘ DỮ LIỆU CHUYÊN SÂU: QUY TẮC BẪY TƯ DUY & NGÂN HÀNG ĐÚNG/SAI (TOÁN 10 & VẬT LÝ 11)
# =========================
TRUE_FALSE_DATA_BY_SUBJECT: Dict[str, Dict[str, Dict]] = {
    "Vật lý 11": {
        "Chương I - Dao động": {
            "trap_rules": [
                "Bẫy 1 (Vận tốc vs Tốc độ): Vận tốc $v$ là đại lượng đại số (có âm, dương; $v_{\\max} = \\omega A$ tại VTCB theo chiều dương, $v_{\\min} = -\\omega A$ tại VTCB theo chiều âm). Tốc độ $|v|$ luôn không âm ($|v|_{\\max} = \\omega A$ tại VTCB, $|v|_{\\min} = 0$ tại hai biên).",
                "Bẫy 2 (Gia tốc vs Độ lớn gia tốc): Gia tốc $a = -\\omega^2 x$ có giá trị cực đại $a_{\\max} = \\omega^2 A$ tại biên âm ($x = -A$) và giá trị cực tiểu $a_{\\min} = -\\omega^2 A$ tại biên dương ($x = +A$). Còn độ lớn gia tốc $|a| = \\omega^2 |x|$ đạt cực tiểu bằng $0$ tại VTCB và cực đại bằng $\\omega^2 A$ tại cả hai biên.",
                "Bẫy 3 (Chu kì biến thiên năng lượng): Li độ $x$, vận tốc $v$, gia tốc $a$ biến thiên điều hòa với tần số $f$, tần số góc $\\omega$, chu kì $T$. Nhưng Động năng $W_{\\text{đ}}$ và Thế năng $W_{\\text{t}}$ biến thiên tuần hoàn với tần số $f' = 2f$, tần số góc $\\omega' = 2\\omega$, chu kì $T' = \\frac{T}{2}$. Cơ năng $W$ bảo toàn (không biến thiên) nếu bỏ qua ma sát.",
                "Bẫy 4 (Pha của các đại lượng): Vận tốc $v$ sớm pha $\\frac{\\pi}{2}$ so với li độ $x$; Gia tốc $a$ sớm pha $\\frac{\\pi}{2}$ so với vận tốc $v$; Gia tốc $a$ và lực kéo về $F_{\\text{kv}}$ ngược pha (lệch pha $\\pi$) so với li độ $x$.",
                "Bẫy 5 (Dao động cưỡng bức): Khi ổn định, tần số dao động cưỡng bức luôn bằng tần số của ngoại lực cưỡng bức ($f = f_{\\text{ngoại lực}}$), KHÔNG phải bằng tần số riêng $f_0$ của hệ. Biên độ cưỡng bức phụ thuộc vào biên độ ngoại lực, lực cản môi trường và độ chênh lệch $|f - f_0|$.",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_C1_01",
                    "stem": "Một chất điểm có khối lượng $m = 200\\text{ g}$ dao động điều hòa dọc theo trục $Ox$ với phương trình $x = 6\\cos\\left(10\\pi t - \\frac{\\pi}{3}\\right)\\text{ (cm)}$, trong đó $t$ tính bằng giây. Lấy $\\pi^2 = 10$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Tại thời điểm ban đầu ($t = 0$), chất điểm đang ở vị trí có li độ $x = 3\\text{ cm}$ và chuyển động theo chiều dương của trục $Ox$.",
                            "is_true": True,
                            "explanation": "Thay $t = 0$ vào phương trình: $x = 6\\cos\\left(-\\frac{\\pi}{3}\\right) = 3\\text{ cm}$. Vì pha ban đầu $\\varphi = -\\frac{\\pi}{3} < 0$ nên $v = -\\omega A\\sin\\left(-\\frac{\\pi}{3}\\right) > 0$, vật đang đi theo chiều dương.",
                        },
                        {
                            "label": "b",
                            "text": "Gia tốc của chất điểm có giá trị cực tiểu bằng $0$ khi vật đi qua vị trí cân bằng.",
                            "is_true": False,
                            "explanation": "Bẫy khái niệm: Tại VTCB ($x = 0$), độ lớn gia tốc $|a|$ cực tiểu bằng $0$, nhưng giá trị đại số của gia tốc đạt cực tiểu là $a_{\\min} = -\\omega^2 A = -(10\\pi)^2 \\cdot 0,06 = -60\\text{ m/s}^2$ tại vị trí biên dương ($x = +6\\text{ cm}$).",
                        },
                        {
                            "label": "c",
                            "text": "Động năng và thế năng của chất điểm biến thiên tuần hoàn với tần số bằng $5\\text{ Hz}$.",
                            "is_true": False,
                            "explanation": "Tần số dao động của vật là $f = \\frac{\\omega}{2\\pi} = \\frac{10\\pi}{2\\pi} = 5\\text{ Hz}$. Tuy nhiên, động năng và thế năng biến thiên với tần số gấp đôi tần số dao động: $f' = 2f = 10\\text{ Hz}$.",
                        },
                        {
                            "label": "d",
                            "text": "Trong mỗi chu kì dao động, khoảng thời gian để độ lớn gia tốc của vật không vượt quá $30\\text{ m/s}^2$ là $\\frac{1}{15}\\text{ s}$.",
                            "is_true": True,
                            "explanation": "Ta có $a_{\\max} = \\omega^2 A = 100 \\cdot 10 \\cdot 0,06 = 60\\text{ m/s}^2$. Điều kiện $|a| \\le 30\\text{ m/s}^2 = \\frac{a_{\\max}}{2}$ tương đương $|x| \\le \\frac{A}{2}$. Trong 1 chu kì ($T = \\frac{1}{f} = 0,2\\text{ s}$), thời gian vật đi trong đoạn $[-\\frac{A}{2}; \\frac{A}{2}]$ là $\\Delta t = 4 \\cdot \\frac{T}{12} = \\frac{T}{3} = \\frac{0,2}{3} = \\frac{1}{15}\\text{ s}$.",
                        },
                    ],
                },
                {
                    "id": "VL11_C1_02",
                    "stem": "Một con lắc lò xo treo thẳng đứng tại nơi có gia tốc trọng trường $g = 10\\text{ m/s}^2$. Khi vật ở vị trí cân bằng, lò xo dãn một đoạn $\\Delta l_0 = 4\\text{ cm}$. Kéo vật xuống dưới vị trí cân bằng $8\\text{ cm}$ rồi thả nhẹ cho vật dao động điều hòa. Lấy $\\pi^2 = 10$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Chu kì dao động riêng của con lắc lò xo là $0,4\\text{ s}$.",
                            "is_true": True,
                            "explanation": "Áp dụng công thức $T = 2\\pi\\sqrt{\\frac{\\Delta l_0}{g}} = 2\\pi\\sqrt{\\frac{0,04}{10}} = 0,4\\text{ s}$ (với $\\pi = \\sqrt{10}$).",
                        },
                        {
                            "label": "b",
                            "text": "Trong suốt quá trình dao động, lò xo luôn ở trạng thái dãn.",
                            "is_true": False,
                            "explanation": "Vì biên độ dao động $A = 8\\text{ cm}$ lớn hơn độ dãn của lò xo tại vị trí cân bằng ($\\Delta l_0 = 4\\text{ cm}$), nên khi vật đi từ vị trí li độ $-4\\text{ cm}$ đến biên trên ($-8\\text{ cm}$), lò xo bị nén.",
                        },
                        {
                            "label": "c",
                            "text": "Thời gian lò xo bị nén trong một chu kì dao động là $\\frac{2}{15}\\text{ s}$.",
                            "is_true": True,
                            "explanation": "Chọn chiều dương hướng xuống, lò xo bị nén khi $x < -\\Delta l_0 = -\\frac{A}{2}$. Thời gian đi từ $-\\frac{A}{2}$ đến $-A$ rồi quay lại $-\\frac{A}{2}$ trong 1 chu kì là $\\Delta t_{\\text{nén}} = 2\\cdot\\frac{T}{6} = \\frac{T}{3} = \\frac{0,4}{3} = \\frac{2}{15}\\text{ s}$.",
                        },
                        {
                            "label": "d",
                            "text": "Nếu tác dụng vào hệ một ngoại lực cưỡng bức tuần hoàn $F = F_0\\cos(8\\pi t)\\text{ (N)}$ thì hệ sẽ xảy ra hiện tượng cộng hưởng cơ.",
                            "is_true": False,
                            "explanation": "Tần số góc riêng của hệ là $\\omega_0 = \\frac{2\\pi}{T} = \\frac{2\\pi}{0,4} = 5\\pi\\text{ rad/s}$. Ngoại lực có $\\omega = 8\\pi\\text{ rad/s} \\ne \\omega_0$ nên không xảy ra cộng hưởng.",
                        },
                    ],
                },
            ],
        },
        "Chương II - Sóng": {
            "trap_rules": [
                "Bẫy 1 (Bản chất truyền sóng): Khi sóng cơ truyền từ môi trường này sang môi trường khác, TẦN SỐ ($f$) và CHU KÌ ($T$) luôn KHÔNG ĐỔI; chỉ có tốc độ truyền sóng ($v$) và bước sóng ($\\lambda = \\frac{v}{f}$) thay đổi.",
                "Bẫy 2 (Môi trường truyền sóng): Sóng cơ KHÔNG truyền được trong chân không ($v_{\\text{rắn}} > v_{\\text{lỏng}} > v_{\\text{khí}}$). Ngược lại, sóng điện từ truyền được trong chân không với tốc độ lớn nhất $c = 3\\cdot 10^8\\text{ m/s}$ ($v_{\\text{chân không}} > v_{\\text{khí}} > v_{\\text{lỏng}} > v_{\\text{rắn}}$).",
                "Bẫy 3 (Phần tử môi trường): Quá trình truyền sóng là truyền pha dao động và năng lượng, các phần tử vật chất của môi trường chỉ dao động quanh vị trí cân bằng của chúng chứ KHÔNG truyền đi theo sóng.",
                "Bẫy 4 (Khoảng cách trong sóng dừng vs sóng đơn): Trên một phương truyền sóng thông thường, hai điểm gần nhất dao động cùng pha cách nhau $\\lambda$, ngược pha cách nhau $\\frac{\\lambda}{2}$. Nhưng trong SÓNG DỪNG, khoảng cách giữa hai nút liên tiếp hoặc hai bụng liên tiếp là $\\frac{\\lambda}{2}$; các điểm thuộc cùng một bó sóng luôn dao động CÙNG PHA, hai bó sóng liền kề luôn dao động NGƯỢC PHA.",
                "Bẫy 5 (Giao thoa ánh sáng Young): Nếu thay không khí bằng môi trường chiết suất $n > 1$ thì bước sóng giảm ($\\lambda' = \\frac{\\lambda}{n}$) dẫn đến khoảng vân giảm ($i' = \\frac{i}{n}$).",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_C2_01",
                    "stem": "Một sợi dây đàn hồi $AB$ dài $L = 1,2\\text{ m}$ có hai đầu $A, B$ cố định. Kích thích cho dây dao động với tần số $f = 50\\text{ Hz}$ thì trên dây xuất hiện sóng dừng ổn định với $4$ bụng sóng.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Số nút sóng trên toàn bộ sợi dây $AB$ (kể cả hai đầu $A, B$) là $5$ nút.",
                            "is_true": True,
                            "explanation": "Với sóng dừng hai đầu cố định, số nút sóng luôn nhiều hơn số bụng sóng là $1$: $\\text{Số nút} = k + 1 = 4 + 1 = 5$ nút.",
                        },
                        {
                            "label": "b",
                            "text": "Bước sóng của sóng truyền trên dây là $0,3\\text{ m}$.",
                            "is_true": False,
                            "explanation": "Bẫy công thức: Chiều dài dây hai đầu cố định là $L = k\\frac{\\lambda}{2} \\Rightarrow 1,2 = 4\\cdot\\frac{\\lambda}{2} \\Rightarrow \\frac{\\lambda}{2} = 0,3\\text{ m} \\Rightarrow \\lambda = 0,6\\text{ m}$ ($0,3\\text{ m}$ chỉ là chiều dài 1 bó sóng).",
                        },
                        {
                            "label": "c",
                            "text": "Tốc độ truyền sóng trên sợi dây là $30\\text{ m/s}$.",
                            "is_true": True,
                            "explanation": "Ta có $v = \\lambda f = 0,6 \\cdot 50 = 30\\text{ m/s}$.",
                        },
                        {
                            "label": "d",
                            "text": "Hai điểm $M$ và $N$ trên dây cách đầu $A$ lần lượt là $20\\text{ cm}$ và $40\\text{ cm}$ luôn dao động cùng pha với nhau.",
                            "is_true": False,
                            "explanation": "Chiều dài mỗi bó sóng là $\\frac{\\lambda}{2} = 30\\text{ cm}$. Các nút sóng cách $A$ lần lượt là $0, 30, 60, 90, 120\\text{ cm}$. Điểm $M$ ($20\\text{ cm}$) thuộc bó thứ 1, điểm $N$ ($40\\text{ cm}$) thuộc bó thứ 2. Hai bó sóng liền kề luôn dao động NGƯỢC PHA nhau.",
                        },
                    ],
                },
                {
                    "id": "VL11_C2_02",
                    "stem": "Trong thí nghiệm Young về giao thoa ánh sáng, khoảng cách giữa hai khe là $a = 1,5\\text{ mm}$, khoảng cách từ mặt phẳng chứa hai khe đến màn quan sát là $D = 2\\text{ m}$. Chiếu vào hai khe ánh sáng đơn sắc có bước sóng $\\lambda = 0,6\\text{ }\\mu\\text{m}$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Ánh sáng dùng trong thí nghiệm là sóng điện từ thuộc vùng ánh sáng nhìn thấy và là sóng ngang.",
                            "is_true": True,
                            "explanation": "Bước sóng $0,6\\text{ }\\mu\\text{m}$ nằm trong vùng khả kiến ($0,38 - 0,76\\text{ }\\mu\\text{m}$). Mọi sóng điện từ đều là sóng ngang.",
                        },
                        {
                            "label": "b",
                            "text": "Khoảng vân giao thoa đo được trên màn quan sát là $0,8\\text{ mm}$.",
                            "is_true": True,
                            "explanation": "Khoảng vân $i = \\frac{\\lambda D}{a} = \\frac{0,6 \\cdot 2}{1,5} = 0,8\\text{ mm}$.",
                        },
                        {
                            "label": "c",
                            "text": "Tại điểm $M$ trên màn cách vân sáng trung tâm một đoạn $2,8\\text{ mm}$ là một vân sáng bậc $3$.",
                            "is_true": False,
                            "explanation": "Xét tỉ số $\\frac{x_M}{i} = \\frac{2,8}{0,8} = 3,5 = 3 + 0,5$. Vậy tại $M$ là vân tối thứ 4 (ứng với $k = 3$), không phải vân sáng.",
                        },
                        {
                            "label": "d",
                            "text": "Trên một vùng giao thoa đối xứng qua vân trung tâm có bề rộng $L = 10\\text{ mm}$, tổng số vân sáng quan sát được là $13$ vân.",
                            "is_true": True,
                            "explanation": "Ta có $\\frac{L}{2i} = \\frac{10}{2 \\cdot 0,8} = 6,25$. Số vân sáng trên trường đối xứng là $N_s = 2\\cdot [6,25] + 1 = 2\\cdot 6 + 1 = 13$ vân sáng.",
                        },
                    ],
                },
            ],
        },
        "Chương III - Điện trường": {
            "trap_rules": [
                "Bẫy 1 (Dấu của điện tích trong công thức): Khi tính độ lớn lực Coulomb $F$ và cường độ điện trường $E$, ta luôn lấy TRỊ TUYỆT ĐỐI của điện tích ($|q|$). Nhưng khi tính Công của lực điện ($A_{MN} = qEd = qU_{MN}$), Thế năng điện ($W_M = qV_M$) và Điện thế ($V_M$), bắt buộc phải thay CẢ DẤU ÂM/DƯƠNG của điện tích $q$.",
                "Bẫy 2 (Hình chiếu $d$ trong công thức $A = qEd$): Đại lượng $d$ là hình chiếu của đường đi lên phương của một đường sức điện ($d > 0$ nếu đi cùng chiều đường sức, $d < 0$ nếu đi ngược chiều đường sức), KHÔNG PHẢI là chiều dài quãng đường đi được. Công của lực điện trường trên đường cong kín luôn bằng $0$.",
                "Bẫy 3 (Cắt tụ điện khỏi nguồn vs Giữ nguyên nguồn): Nếu tụ điện vẫn nối với nguồn điện một chiều thì HIỆU ĐIỆN THẾ ($U$) không đổi. Nếu tích điện cho tụ rồi NGẮT KHỎI NGUỒN thì ĐIỆN TÍCH ($Q$) của tụ không đổi.",
                "Bẫy 4 (Chiều chuyển động của hạt mang điện): Điện tích dương ($q > 0$) chịu lực điện cùng chiều với $\\vec{E}$. Điện tích âm (như electron, $q < 0$) chịu lực điện NGƯỢC CHIỀU với $\\vec{E}$ (electron thả nhẹ sẽ chuyển động từ nơi có điện thế thấp sang nơi có điện thế cao).",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_C3_01",
                    "stem": "Hai bản kim loại phẳng đặt song song, nằm ngang, cách nhau một đoạn $d = 4\\text{ cm}$, được nối với một nguồn điện một chiều có hiệu điện thế $U = 120\\text{ V}$. Bản trên tích điện dương, bản dưới tích điện âm. Bỏ qua tác dụng của trọng lực. Cho điện tích của electron là $q_e = -1,6\\cdot 10^{-19}\\text{ C}$ và khối lượng $m_e = 9,1\\cdot 10^{-31}\\text{ kg}$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Điện trường giữa hai bản phẳng là điện trường đều có các đường sức hướng thẳng đứng từ trên xuống dưới và cường độ $E = 3000\\text{ V/m}$.",
                            "is_true": True,
                            "explanation": "Đường sức điện đi từ bản dương (trên) sang bản âm (dưới). Cường độ $E = \\frac{U}{d} = \\frac{120}{0,04} = 3000\\text{ V/m}$.",
                        },
                        {
                            "label": "b",
                            "text": "Nếu đặt một electron đứng yên ở chính giữa hai bản phẳng, electron sẽ dịch chuyển thẳng nhanh dần đều về phía bản âm (bản dưới).",
                            "is_true": False,
                            "explanation": "Bẫy dấu điện tích: Electron mang điện âm ($q < 0$) nên lực điện $\\vec{F} = q\\vec{E}$ hướng ngược chiều đường sức, tức là hướng lên trên về phía bản dương.",
                        },
                        {
                            "label": "c",
                            "text": "Khi một electron di chuyển từ bản dưới (bản âm) lên đến bản trên (bản dương), công của lực điện trường thực hiện có giá trị là $-1,92\\cdot 10^{-17}\\text{ J}$.",
                            "is_true": False,
                            "explanation": "Electron đi từ bản âm lên bản dương là đi ngược chiều đường sức ($d = -0,04\\text{ m}$). Công của lực điện: $A = qEd = (-1,6\\cdot 10^{-19}) \\cdot 3000 \\cdot (-0,04) = +1,92\\cdot 10^{-17}\\text{ J} > 0$.",
                        },
                        {
                            "label": "d",
                            "text": "Nếu bắn một electron bay vào chính giữa hai bản theo phương ngang với tốc độ $v_0 = 2\\cdot 10^7\\text{ m/s}$ thì electron sẽ bay thoát ra khỏi hai bản mà không chạm vào bản cực (biết chiều dài mỗi bản là $L = 5\\text{ cm}$).",
                            "is_true": True,
                            "explanation": "Gia tốc $a = \\frac{|q|E}{m} \\approx 5,27\\cdot 10^{14}\\text{ m/s}^2$. Thời gian bay qua bản $t = \\frac{L}{v_0} = 2,5\\cdot 10^{-9}\\text{ s}$. Độ lệch $y = \\frac{1}{2}at^2 \\approx 0,165\\text{ cm} < \\frac{d}{2} = 2\\text{ cm}$, nên electron thoát ra ngoài.",
                        },
                    ],
                },
                {
                    "id": "VL11_C3_02",
                    "stem": "Một tụ điện phẳng không khí có điện dung $C = 5\\text{ }\\mu\\text{F}$ được tích điện đến hiệu điện thế $U = 100\\text{ V}$ bằng một nguồn điện một chiều.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Điện tích mà tụ điện tích được là $Q = 0,5\\text{ mC}$.",
                            "is_true": True,
                            "explanation": "Áp dụng công thức $Q = CU = 5\\cdot 10^{-6} \\cdot 100 = 5\\cdot 10^{-4}\\text{ C} = 0,5\\text{ mC}$.",
                        },
                        {
                            "label": "b",
                            "text": "Năng lượng điện trường dự trữ trong tụ điện khi đó là $0,05\\text{ J}$.",
                            "is_true": False,
                            "explanation": "Bẫy thiếu hệ số $\\frac{1}{2}$: Năng lượng tụ điện là $W = \\frac{1}{2}CU^2 = 0,5 \\cdot 5\\cdot 10^{-6} \\cdot 100^2 = 0,025\\text{ J}$.",
                        },
                        {
                            "label": "c",
                            "text": "Nếu giữ nguyên tụ nối với nguồn rồi tăng khoảng cách giữa hai bản tụ lên gấp đôi thì điện tích của tụ giảm đi một nửa.",
                            "is_true": True,
                            "explanation": "Giữ nguyên nguồn nên $U = 100\\text{ V}$ không đổi. Tăng khoảng cách $d$ gấp đôi thì điện dung giảm một nửa ($C' = \\frac{C}{2}$), suy ra $Q' = C'U = \\frac{Q}{2}$.",
                        },
                        {
                            "label": "d",
                            "text": "Nếu ngắt tụ điện khỏi nguồn rồi nhúng hoàn toàn tụ vào chất điện môi lỏng có hằng số điện môi $\\varepsilon = 2$ thì hiệu điện thế giữa hai bản tụ giảm xuống còn $50\\text{ V}$.",
                            "is_true": True,
                            "explanation": "Ngắt tụ khỏi nguồn nên $Q$ không đổi. Nhúng vào điện môi $\\varepsilon = 2$ thì $C' = \\varepsilon C = 2C \\Rightarrow U' = \\frac{Q}{C'} = \\frac{U}{2} = 50\\text{ V}$.",
                        },
                    ],
                },
            ],
        },
        "Chương IV - Dòng điện, mạch điện": {
            "trap_rules": [
                "Bẫy 1 (Đường đặc trưng Vôn - Ampe): Nếu đồ thị biểu diễn $I$ theo $U$ (trục tung là $I$, trục hoành là $U$) thì hệ số góc (độ dốc) của đường thẳng là $k = \\frac{I}{U} = \\frac{1}{R}$ (đường nào dốc hơn thì điện trở NHỎ hơn). Ngược lại, nếu trục tung là $U$, trục hoành là $I$ thì độ dốc mới là $R$.",
                "Bẫy 2 (Nhiệt điện trở NTC vs PTC): Nhiệt điện trở NTC (Negative Temperature Coefficient) có điện trở GIẢM khi nhiệt độ tăng. Nhiệt điện trở PTC và dây dẫn kim loại có điện trở TĂNG khi nhiệt độ tăng.",
                "Bẫy 3 (Hiệu điện thế mạch ngoài và Đoản mạch): Ta có $U_N = \\mathcal{E} - Ir$. Khi mạch ngoài hở ($R_N = \\infty \\Rightarrow I = 0$) thì $U_N = \\mathcal{E}$. Khi xảy ra đoản mạch ($R_N \\approx 0$) thì cường độ dòng điện đạt cực đại $I_{\\max} = \\frac{\\mathcal{E}}{r}$ và hiệu điện thế hai cực nguồn $U_N \\approx 0$.",
                "Bẫy 4 (Bài toán cực trị công suất mạch ngoài): Công suất tiêu thụ mạch ngoài $P_N = I^2 R_N = \\frac{\\mathcal{E}^2 R_N}{(R_N + r)^2}$ đạt cực đại $P_{\\max} = \\frac{\\mathcal{E}^2}{4r}$ khi $R_N = r$. Khi đó hiệu suất của nguồn chỉ đạt $H = 50\\%$ (chứ không phải $100\\%$).",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_C4_01",
                    "stem": "Cho một mạch điện kín gồm nguồn điện có suất điện động $\\mathcal{E} = 12\\text{ V}$, điện trở trong $r = 2\\text{ }\\Omega$ mắc nối tiếp với mạch ngoài gồm một điện trở $R_1 = 4\\text{ }\\Omega$ và một biến trở $R_b$ mắc nối tiếp.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Khi điều chỉnh biến trở có giá trị $R_b = 6\\text{ }\\Omega$ thì cường độ dòng điện chạy trong mạch chính là $1\\text{ A}$.",
                            "is_true": True,
                            "explanation": "Điện trở mạch ngoài $R_N = R_1 + R_b = 4 + 6 = 10\\text{ }\\Omega$. Theo định luật Ohm toàn mạch: $I = \\frac{\\mathcal{E}}{R_N + r} = \\frac{12}{10 + 2} = 1\\text{ A}$.",
                        },
                        {
                            "label": "b",
                            "text": "Khi tăng giá trị của biến trở $R_b$ thì cường độ dòng điện trong mạch giảm nhưng hiệu điện thế giữa hai cực của nguồn điện lại tăng lên.",
                            "is_true": True,
                            "explanation": "Khi $R_b$ tăng $\\Rightarrow R_N$ tăng $\\Rightarrow I$ giảm. Vì $U_N = \\mathcal{E} - Ir$, do $I$ giảm nên độ sụt thế $Ir$ giảm, dẫn đến $U_N$ tăng.",
                        },
                        {
                            "label": "c",
                            "text": "Công suất tiêu thụ của toàn bộ mạch ngoài đạt giá trị cực đại khi biến trở được điều chỉnh về giá trị $R_b = 2\\text{ }\\Omega$.",
                            "is_true": False,
                            "explanation": "Bẫy điều kiện cực trị: Công suất mạch ngoài cực đại khi $R_N = r \\Leftrightarrow R_1 + R_b = r \\Leftrightarrow 4 + R_b = 2 \\Rightarrow R_b = -2\\text{ }\\Omega$ (vô lý vì $R_b \\ge 0$). Vì $R_1 = 4\\text{ }\\Omega > r = 2\\text{ }\\Omega$ nên $P_N$ đạt cực đại khi $R_b = 0\\text{ }\\Omega$.",
                        },
                        {
                            "label": "d",
                            "text": "Để công suất tỏa nhiệt riêng trên biến trở $R_b$ đạt giá trị cực đại thì phải điều chỉnh $R_b = 6\\text{ }\\Omega$, khi đó công suất cực đại trên biến trở là $6\\text{ W}$.",
                            "is_true": True,
                            "explanation": "Gộp $R_1$ vào điện trở trong tương đương $r' = r + R_1 = 2 + 4 = 6\\text{ }\\Omega$. Công suất trên $R_b$ cực đại khi $R_b = r' = 6\\text{ }\\Omega$, và $P_{b\\max} = \\frac{\\mathcal{E}^2}{4r'} = \\frac{12^2}{4 \\cdot 6} = 6\\text{ W}$.",
                        },
                    ],
                },
                {
                    "id": "VL11_C4_02",
                    "stem": "Một nhóm học sinh tiến hành thí nghiệm đo suất điện động $\\mathcal{E}$ và điện trở trong $r$ của một viên pin cũ bằng cách mắc mạch kín gồm viên pin, biến trở $R$, ampe kế lí tưởng mắc nối tiếp và vôn kế lí tưởng mắc vào hai cực của nguồn. Khi biến trở ở vị trí $I_1 = 0,5\\text{ A}$ thì vôn kế chỉ $U_1 = 1,4\\text{ V}$; khi điều chỉnh biến trở để $I_2 = 1,0\\text{ A}$ thì vôn kế chỉ $U_2 = 1,3\\text{ V}$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Số chỉ của vôn kế trong thí nghiệm chính là hiệu điện thế mạch ngoài $U_N = \\mathcal{E} - Ir$.",
                            "is_true": True,
                            "explanation": "Vôn kế lí tưởng mắc vào hai cực của nguồn đo hiệu điện thế hai đầu mạch ngoài $U_N = \\mathcal{E} - Ir$.",
                        },
                        {
                            "label": "b",
                            "text": "Đồ thị biểu diễn sự phụ thuộc của số chỉ vôn kế $U$ vào số chỉ ampe kế $I$ là một đường thẳng đi qua gốc tọa độ.",
                            "is_true": False,
                            "explanation": "Phương trình $U = \\mathcal{E} - rI$ là hàm bậc nhất có hệ số góc âm $(-r)$, cắt trục tung tại $U = \\mathcal{E} \\ne 0$, không đi qua gốc tọa độ.",
                        },
                        {
                            "label": "c",
                            "text": "Từ số liệu thực nghiệm, suất điện động của viên pin là $\\mathcal{E} = 1,5\\text{ V}$ và điện trở trong là $r = 0,2\\text{ }\\Omega$.",
                            "is_true": True,
                            "explanation": "Giải hệ phương trình: $\\mathcal{E} - 0,5r = 1,4$ và $\\mathcal{E} - 1,0r = 1,3 \\Rightarrow 0,5r = 0,1 \\Rightarrow r = 0,2\\text{ }\\Omega$ và $\\mathcal{E} = 1,5\\text{ V}$.",
                        },
                        {
                            "label": "d",
                            "text": "Nếu nối tắt hai cực của viên pin này bằng một dây dẫn có điện trở không đáng kể (đoản mạch) thì dòng điện qua pin có cường độ cực đại là $7,5\\text{ A}$.",
                            "is_true": True,
                            "explanation": "Cường độ dòng điện đoản mạch: $I_{\\max} = \\frac{\\mathcal{E}}{r} = \\frac{1,5}{0,2} = 7,5\\text{ A}$.",
                        },
                    ],
                },
            ],
        },
        "Chuyên đề I - Trường hấp dẫn": {
            "trap_rules": [
                "Bẫy 1 (Độ cao $h$ so với mặt đất): Trong công thức $g = \\frac{GM}{(R + h)^2}$, mẫu số là khoảng cách từ vật đến TÂM Trái Đất ($r = R + h$), không được chia cho $h^2$. Khi lên cao, $g$ luôn giảm.",
                "Bẫy 2 (Dấu của Thế hấp dẫn và Thế năng hấp dẫn): Khi chọn mốc thế năng ở vô cực ($W_\\infty = 0$), do lực hấp dẫn là lực hút nên thế năng hấp dẫn $W = -\\frac{GMm}{r}$ và thế hấp dẫn $\\Phi = -\\frac{GM}{r}$ LUÔN MANG GIÁ TRỊ ÂM (càng xa Trái Đất thì $r$ tăng, giá trị đại số của thế năng tăng dần về $0$).",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_CD1_01",
                    "stem": "Một vệ tinh viễn thông có khối lượng $m = 2500\\text{ kg}$ được phóng lên quỹ đạo tròn quanh Trái Đất ở độ cao $h$ bằng bán kính Trái Đất ($h = R = 6400\\text{ km}$). Biết gia tốc rơi tự do tại mặt đất là $g_0 = 9,8\\text{ m/s}^2$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Cường độ trường hấp dẫn của Trái Đất tại vị trí quỹ đạo của vệ tinh là $4,9\\text{ m/s}^2$.",
                            "is_true": False,
                            "explanation": "Ta có $g = g_0\\left(\\frac{R}{R + h}\\right)^2$. Vì $h = R$ nên $R + h = 2R \\Rightarrow g = \\frac{g_0}{4} = \\frac{9,8}{4} = 2,45\\text{ m/s}^2$ (không phải chia đôi).",
                        },
                        {
                            "label": "b",
                            "text": "Lực hấp dẫn của Trái Đất tác dụng lên vệ tinh đóng vai trò là lực hướng tâm giữ vệ tinh chuyển động tròn đều trên quỹ đạo.",
                            "is_true": True,
                            "explanation": "Đúng theo bản chất chuyển động của vệ tinh nhân tạo quanh Trái Đất.",
                        },
                        {
                            "label": "c",
                            "text": "Khi vệ tinh chuyển từ quỹ đạo thấp lên quỹ đạo cao hơn, thế năng hấp dẫn của hệ vệ tinh - Trái Đất giảm đi.",
                            "is_true": False,
                            "explanation": "Thế năng hấp dẫn $W = -\\frac{GMm}{r} < 0$. Khi lên cao hơn ($r$ tăng), độ lớn $|W|$ giảm nhưng vì có dấu trừ nên giá trị đại số của $W$ TĂNG lên (tiến gần về $0$ hơn).",
                        },
                        {
                            "label": "d",
                            "text": "Tốc độ dài của vệ tinh trên quỹ đạo ở độ cao $h = R$ xấp xỉ bằng $5,6\\text{ km/s}$.",
                            "is_true": True,
                            "explanation": "Từ $F_{\\text{hd}} = F_{\\text{ht}} \\Rightarrow mg = m\\frac{v^2}{2R} \\Rightarrow v = \\sqrt{g\\cdot 2R} = \\sqrt{2,45 \\cdot 2 \\cdot 6400\\cdot 10^3} \\approx 5600\\text{ m/s} = 5,6\\text{ km/s}$.",
                        },
                    ],
                }
            ],
        },
        "Chuyên đề II - Truyền thông tin bằng sóng vô tuyến": {
            "trap_rules": [
                "Bẫy 1 (Độ suy giảm tín hiệu dB): Nếu công suất đầu ra $P_2$ nhỏ hơn đầu vào $P_1$ thì tỉ số tính theo dB là $L = 10\\lg\\left(\\frac{P_2}{P_1}\\right)$ mang dấu âm (thể hiện sự suy hao), còn độ suy giảm lấy độ lớn dương $\\Delta L = 10\\lg\\left(\\frac{P_1}{P_2}\\right)$. Cứ giảm $3\\text{ dB}$ nghĩa là công suất giảm đi một nửa; giảm $10\\text{ dB}$ là công suất giảm đi $10$ lần.",
                "Bẫy 2 (AM vs FM): Biến điệu AM có vùng phủ sóng rộng hơn FM (do dùng sóng trung và sóng ngắn phản xạ tốt trên tầng điện li), nhưng FM có chất lượng âm thanh tốt hơn và ít bị nhiễu hơn AM.",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_CD2_01",
                    "stem": "Một tín hiệu quang có công suất đầu vào $P_1 = 4\\text{ mW}$ được truyền đi trong một sợi cáp quang dài $L = 20\\text{ km}$. Biết hệ số suy giảm tín hiệu của cáp quang này là $\\alpha = 0,25\\text{ dB/km}$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Tín hiệu truyền trong cáp quang dưới dạng tín hiệu số (Digital) có khả năng chống nhiễu và khôi phục tín hiệu tốt hơn tín hiệu tương tự (Analog).",
                            "is_true": True,
                            "explanation": "Tín hiệu số chỉ gồm hai mức logic $0$ và $1$ nên ít bị biến dạng do nhiễu tích lũy trên đường truyền dài.",
                        },
                        {
                            "label": "b",
                            "text": "Tổng độ suy giảm công suất của tín hiệu sau khi đi hết $20\\text{ km}$ cáp quang là $5\\text{ dB}$.",
                            "is_true": True,
                            "explanation": "Độ suy hao tổng cộng: $\\Delta L = \\alpha \\cdot L = 0,25 \\cdot 20 = 5\\text{ dB}$.",
                        },
                        {
                            "label": "c",
                            "text": "Theo thang đo dBm (so với mức chuẩn $1\\text{ mW}$), công suất đầu vào của tín hiệu tương ứng với khoảng $4\\text{ dBm}$.",
                            "is_true": False,
                            "explanation": "Áp dụng công thức $P(\\text{dBm}) = 10\\lg\\left(\\frac{P_1}{1\\text{ mW}}\\right) = 10\\lg(4) \\approx 6,02\\text{ dBm}$ (không phải $4\\text{ dBm}$).",
                        },
                        {
                            "label": "d",
                            "text": "Công suất của tín hiệu ở đầu ra của sợi cáp quang sau $20\\text{ km}$ còn lại xấp xỉ $1,265\\text{ mW}$.",
                            "is_true": True,
                            "explanation": "Ta có $10\\lg\\left(\\frac{P_1}{P_2}\\right) = 5 \\Rightarrow \\lg\\left(\\frac{4}{P_2}\\right) = 0,5 \\Rightarrow P_2 = \\frac{4}{\\sqrt{10}} \\approx 1,265\\text{ mW}$.",
                        },
                    ],
                }
            ],
        },
        "Chuyên đề III - Mở đầu điện tử học": {
            "trap_rules": [
                "Bẫy 1 (Cầu phân áp dùng LDR/NTC): Trong mạch phân áp gồm điện trở cố định $R$ nối tiếp với cảm biến $R_s$ vào nguồn $\\mathcal{E}$, điện áp trên cảm biến là $U_s = \\mathcal{E}\\frac{R_s}{R + R_s}$. Khi trời tối (với LDR) hoặc khi trời lạnh (với NTC), điện trở $R_s$ TĂNG lên làm cho điện áp $U_s$ TĂNG lên.",
                "Bẫy 2 (Nguyên tắc so sánh của Op-Amp): Bộ khuếch đại thuật toán (Op-Amp) hoạt động như bộ so sánh điện áp: Nếu điện áp tại lối vào không đảo lớn hơn lối vào đảo ($V_+ > V_-$) thì lối ra bão hòa dương ($+V_{cc}$); ngược lại nếu $V_+ < V_-$ thì lối ra bão hòa âm ($-V_{cc}$ hoặc $0\\text{ V}$).",
            ],
            "true_false_questions": [
                {
                    "id": "VL11_CD3_01",
                    "stem": "Một học sinh thiết kế mạch tự động bật đèn đường khi trời tối sử dụng một quang điện trở (LDR), một điện trở cố định $R = 10\\text{ k}\\Omega$, nguồn một chiều $\\mathcal{E} = 9\\text{ V}$ và bộ khuếch đại thuật toán (Op-Amp). Cầu phân áp gồm $R$ mắc nối tiếp với LDR, điểm nối giữa $R$ và LDR được đưa vào lối vào không đảo ($V_+$) của Op-Amp, trong khi LDR được nối giữa $V_+$ và cực âm ($0\\text{ V}$) của nguồn. Lối vào đảo ($V_-$) được đặt ở điện áp chuẩn cố định $V_{\\text{ref}} = 6\\text{ V}$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Khi trời sáng mạnh, giá trị điện trở của quang điện trở (LDR) giảm xuống rất nhỏ so với khi trời tối.",
                            "is_true": True,
                            "explanation": "Theo tính chất quang dẫn, khi chiếu sáng mạnh, số hạt tải điện tăng vọt làm điện trở LDR giảm mạnh.",
                        },
                        {
                            "label": "b",
                            "text": "Khi trời càng tối, điện áp tại lối vào không đảo ($V_+$) của Op-Amp càng giảm.",
                            "is_true": False,
                            "explanation": "Vì LDR mắc giữa $V_+$ và $0\\text{ V}$ nên $V_+ = \\mathcal{E}\\frac{R_{\\text{LDR}}}{R + R_{\\text{LDR}}}$. Khi trời tối, $R_{\\text{LDR}}$ tăng lên nên điện áp $V_+$ TĂNG lên.",
                        },
                        {
                            "label": "c",
                            "text": "Đèn ở lối ra của Op-Amp sẽ tự động bật sáng (lối ra ở mức điện áp cao) khi điện trở của LDR vượt quá giá trị $20\\text{ k}\\Omega$.",
                            "is_true": True,
                            "explanation": "Để Op-Amp xuất mức cao bật đèn thì $V_+ > V_- = 6\\text{ V} \\Rightarrow \\frac{9 R_{\\text{LDR}}}{10 + R_{\\text{LDR}}} > 6 \\Rightarrow 3 R_{\\text{LDR}} > 60 \\Rightarrow R_{\\text{LDR}} > 20\\text{ k}\\Omega$.",
                        },
                        {
                            "label": "d",
                            "text": "Nếu muốn điều chỉnh để đèn bật sáng sớm hơn (khi trời mới chạng vạng tối, $R_{\\text{LDR}}$ chưa tăng cao), ta cần tăng giá trị điện áp chuẩn $V_{\\text{ref}}$ ở lối vào đảo ($V_-$).",
                            "is_true": False,
                            "explanation": "Khi trời mới chạng vạng tối, $R_{\\text{LDR}}$ còn nhỏ nên $V_+$ chưa cao. Để $V_+$ sớm vượt qua $V_{\\text{ref}}$ thì ta phải GIẢM điện áp chuẩn $V_{\\text{ref}}$ xuống thấp hơn $6\\text{ V}$.",
                        },
                    ],
                }
            ],
        },
    },
    "Toán 10": {
        "Chương I - Mệnh đề toán học, tập hợp": {
            "trap_rules": [
                "Bẫy 1 (Phủ định của lượng từ): Phủ định của '$\\forall x \\in X, P(x)$' là '$\\exists x \\in X, \\overline{P(x)}$' (và ngược lại). Phủ định của dấu '$>$' là '$\\le$' (chứ không phải '$<$').",
                "Bẫy 2 (Tập rỗng và Tập con): Tập rỗng $\\varnothing$ là tập con của mọi tập hợp ($\\varnothing \\subset A$), nhưng không viết $\\varnothing \\in A$. Tập hợp có $n$ phần tử thì có đúng $2^n$ tập hợp con.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C1_01",
                    "stem": "Cho hai tập hợp $A = \\{x \\in \\mathbb{R} \\mid -2 \\le x < 3\\}$ và $B = (1; 5]$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Tập hợp $A$ được viết dưới dạng nửa khoảng là $A = [-2; 3)$.",
                            "is_true": True,
                            "explanation": "Theo đúng quy ước kí hiệu nửa khoảng: ngoặc vuông tại $-2$ (lấy dấu bằng) và ngoặc tròn tại $3$.",
                        },
                        {
                            "label": "b",
                            "text": "Giao của hai tập hợp $A$ và $B$ là $A \\cap B = [1; 3]$.",
                            "is_true": False,
                            "explanation": "Bẫy đầu mút: Vì $1 \\notin B$ và $3 \\notin A$ nên phần chung của hai tập hợp phải là khoảng mở $A \\cap B = (1; 3)$.",
                        },
                        {
                            "label": "c",
                            "text": "Hiệu của tập hợp $A$ và $B$ là $A \\setminus B = [-2; 1]$.",
                            "is_true": True,
                            "explanation": "Vì phần tử $1 \\in A$ nhưng $1 \\notin B$, nên khi lấy $A$ bỏ đi các phần tử thuộc $B$, phần tử $1$ vẫn còn lại trong $A \\setminus B$, tức là $[-2; 1]$.",
                        },
                        {
                            "label": "d",
                            "text": "Có tất cả $4$ số nguyên thuộc tập hợp $A \\cup B$ nhưng không thuộc tập hợp $A \\cap B$.",
                            "is_true": False,
                            "explanation": "Ta có $A \\cup B = [-2; 5]$ và $A \\cap B = (1; 3)$. Tập $(A \\cup B) \\setminus (A \\cap B) = [-2; 1] \\cup [3; 5]$ chứa các số nguyên: $-2, -1, 0, 1, 3, 4, 5$ (gồm $7$ số nguyên, không phải $4$).",
                        },
                    ],
                }
            ],
        },
        "Chương II - Bất phương trình và hệ BPT bậc nhất hai ẩn": {
            "trap_rules": [
                "Bẫy 1 (Đường bờ thuộc hay không thuộc miền nghiệm): Nếu BPT có dấu '$\\le$' hoặc '$\\ge$' thì miền nghiệm KỂ CẢ đường bờ $ax + by = c$. Nếu BPT có dấu '$<$' hoặc '$>$' thì miền nghiệm KHÔNG KỂ đường bờ (vẽ nét đứt).",
                "Bẫy 2 (Bài toán tối ưu trên miền đa giác): Giá trị lớn nhất và nhỏ nhất của biểu thức bậc nhất $F(x; y) = ax + by$ trên miền đa giác lồi luôn đạt được tại một trong các ĐỈNH của đa giác đó.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C2_01",
                    "stem": "Cho bất phương trình bậc nhất hai ẩn $2x - y + 4 > 0$ $(1)$ trên mặt phẳng tọa độ $Oxy$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Cặp số $(0; 0)$ là một nghiệm của bất phương trình $(1)$.",
                            "is_true": True,
                            "explanation": "Thay $x = 0, y = 0$ vào $(1)$ ta được $2(0) - 0 + 4 = 4 > 0$ (luôn đúng).",
                        },
                        {
                            "label": "b",
                            "text": "Miền nghiệm của bất phương trình $(1)$ là nửa mặt phẳng chứa gốc tọa độ $O(0; 0)$ và bao gồm cả đường thẳng bờ $d: 2x - y + 4 = 0$.",
                            "is_true": False,
                            "explanation": "Bẫy dấu bất đẳng thức: Vì BPT $(1)$ có dấu '$>$' nghiêm ngặt nên miền nghiệm KHÔNG bao gồm đường thẳng bờ $d$.",
                        },
                        {
                            "label": "c",
                            "text": "Điểm $M(-2; 0)$ thuộc miền nghiệm của bất phương trình $(1)$.",
                            "is_true": False,
                            "explanation": "Thay tọa độ $M(-2; 0)$ vào vế trái: $2(-2) - 0 + 4 = 0$, không thỏa mãn điều kiện $> 0$ (điểm $M$ nằm trên đường bờ).",
                        },
                        {
                            "label": "d",
                            "text": "Với mọi giá trị thực của tham số $m$, điểm $P(m; 2m + 1)$ luôn thuộc miền nghiệm của bất phương trình $(1)$.",
                            "is_true": True,
                            "explanation": "Thay $x = m, y = 2m + 1$ vào vế trái của $(1)$: $2m - (2m + 1) + 4 = 3 > 0$ luôn đúng với mọi $m \\in \\mathbb{R}$.",
                        },
                    ],
                }
            ],
        },
        "Chương III - Hàm số và đồ thị": {
            "trap_rules": [
                "Bẫy 1 (Chiều biến thiên hàm bậc hai): Với $a > 0$, hàm số NGHỊCH BIẾN trên $(-\\infty; -\\frac{b}{2a})$ và ĐỒNG BIẾN trên $(-\\frac{b}{2a}; +\\infty)$. Với $a < 0$ thì ngược lại. Học sinh rất hay nhầm hoành độ đỉnh $-\\frac{b}{2a}$ với tung độ đỉnh $-\\frac{\\Delta}{4a}$ khi xét khoảng đơn điệu.",
                "Bẫy 2 (Điều kiện tam thức không âm/dương trên $\\mathbb{R}$): $ax^2 + bx + c \\ge 0, \\forall x \\in \\mathbb{R} \\Leftrightarrow a > 0$ và $\\Delta \\le 0$ (có dấu bằng ở $\\Delta$). Còn $ax^2 + bx + c > 0, \\forall x \\in \\mathbb{R} \\Leftrightarrow a > 0$ và $\\Delta < 0$.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C3_01",
                    "stem": "Cho hàm số bậc hai $y = f(x) = -x^2 + 4x - 3$ có đồ thị là parabol $(P)$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Đồ thị $(P)$ có tọa độ đỉnh là $I(2; 1)$ và trục đối xứng là đường thẳng $x = 2$.",
                            "is_true": True,
                            "explanation": "Hoành độ đỉnh $x_I = -\\frac{b}{2a} = -\\frac{4}{2(-1)} = 2$; tung độ đỉnh $y_I = -2^2 + 4(2) - 3 = 1$.",
                        },
                        {
                            "label": "b",
                            "text": "Hàm số đồng biến trên khoảng $(-\\infty; 1)$ và nghịch biến trên khoảng $(1; +\\infty)$.",
                            "is_true": False,
                            "explanation": "Bẫy nhầm tung độ đỉnh với hoành độ đỉnh: Vì $a = -1 < 0$ và $x_I = 2$ nên hàm số đồng biến trên $(-\\infty; 2)$ và nghịch biến trên $(2; +\\infty)$.",
                        },
                        {
                            "label": "c",
                            "text": "Tam thức bậc hai $f(x) = -x^2 + 4x - 3$ nhận giá trị dương khi và chỉ khi $x \\in (1; 3)$.",
                            "is_true": True,
                            "explanation": "Phương trình $-x^2 + 4x - 3 = 0$ có hai nghiệm $x = 1, x = 3$. Do $a = -1 < 0$, trong khoảng hai nghiệm $(1; 3)$ tam thức trái dấu với $a$ nên $f(x) > 0$.",
                        },
                        {
                            "label": "d",
                            "text": "Giá trị lớn nhất của hàm số $y = f(x)$ trên đoạn $[3; 5]$ bằng $1$.",
                            "is_true": False,
                            "explanation": "Đỉnh $x_I = 2 \\notin [3; 5]$. Trên đoạn $[3; 5]$, hàm số nghịch biến nên đạt giá trị lớn nhất tại $x = 3$ là $f(3) = 0$ (không phải $1$).",
                        },
                    ],
                }
            ],
        },
        "Chương IV - Hệ thức lượng trong tam giác, vectơ": {
            "trap_rules": [
                "Bẫy 1 (Dấu của $\\cos$ góc tù): Với góc tù ($90^\\circ < \\alpha < 180^\\circ$), $\\sin\\alpha > 0$ nhưng $\\cos\\alpha < 0, \\tan\\alpha < 0, \\cot\\alpha < 0$. Hai góc bù nhau thì $\\sin$ bằng nhau, còn $\\cos$ đối nhau.",
                "Bẫy 2 (Góc giữa hai vectơ trong tích vô hướng): Góc giữa hai vectơ $\\vec{AB}$ và $\\vec{BC}$ phải đưa về chung gốc (bằng $180^\\circ - \\widehat{B}$ trong tam giác $ABC$), KHÔNG PHẢI bằng góc $\\widehat{B}$.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C4_01",
                    "stem": "Cho tam giác $ABC$ đều có độ dài cạnh bằng $a$ và trọng tâm $G$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Độ dài của vectơ tổng $\\vec{AB} + \\vec{AC}$ bằng $a\\sqrt{3}$.",
                            "is_true": True,
                            "explanation": "Gọi $M$ là trung điểm $BC$, ta có $\\vec{AB} + \\vec{AC} = 2\\vec{AM}$. Do $AM = \\frac{a\\sqrt{3}}{2}$ nên $|\\vec{AB} + \\vec{AC}| = 2AM = a\\sqrt{3}$.",
                        },
                        {
                            "label": "b",
                            "text": "Góc giữa hai vectơ $\\vec{AB}$ và $\\vec{BC}$ bằng $60^\\circ$.",
                            "is_true": False,
                            "explanation": "Bẫy góc giữa hai vectơ không chung gốc: Dựng $\\vec{BD} = \\vec{AB}$, góc giữa $(\\vec{AB}, \\vec{BC})$ là góc $\\widehat{DBC} = 180^\\circ - 60^\\circ = 120^\\circ$.",
                        },
                        {
                            "label": "c",
                            "text": "Tích vô hướng $\\vec{AB}\\cdot\\vec{BC} = -\\frac{a^2}{2}$.",
                            "is_true": True,
                            "explanation": "Ta có $\\vec{AB}\\cdot\\vec{BC} = |\\vec{AB}|\\cdot|\\vec{BC}|\\cdot\\cos 120^\\circ = a \\cdot a \\cdot \\left(-\\frac{1}{2}\\right) = -\\frac{a^2}{2}$.",
                        },
                        {
                            "label": "d",
                            "text": "Bán kính đường tròn ngoại tiếp tam giác đều $ABC$ là $R = \\frac{a\\sqrt{3}}{3}$.",
                            "is_true": True,
                            "explanation": "Theo định lí sin: $2R = \\frac{a}{\\sin 60^\\circ} = \\frac{a}{\\frac{\\sqrt{3}}{2}} = \\frac{2a\\sqrt{3}}{3} \\Rightarrow R = \\frac{a\\sqrt{3}}{3}$.",
                        },
                    ],
                }
            ],
        },
        "Chương V - Đại số tổ hợp": {
            "trap_rules": [
                "Bẫy 1 (Chỉnh hợp vs Tổ hợp): Chọn $k$ phần tử từ $n$ phần tử mà CÓ phân biệt thứ tự (xếp vị trí, lập số tự nhiên, bầu Chủ tịch/Phó chủ tịch) thì dùng Chỉnh hợp $A_n^k$. Nếu KHÔNG phân biệt thứ tự (chọn 1 nhóm, lấy ngẫu nhiên cùng lúc $k$ quả cầu) thì dùng Tổ hợp $C_n^k$.",
                "Bẫy 2 (Chữ số đầu tiên khác 0): Khi lập số tự nhiên có nhiều chữ số từ tập chứa chữ số $0$, chữ số hàng cao nhất bắt buộc phải khác $0$.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C5_01",
                    "stem": "Một tổ học sinh có $6$ học sinh nam và $4$ học sinh nữ.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Số cách chọn ngẫu nhiên $1$ học sinh trong tổ đi trực nhật là $10$ cách.",
                            "is_true": True,
                            "explanation": "Áp dụng quy tắc cộng: $6 + 4 = 10$ cách.",
                        },
                        {
                            "label": "b",
                            "text": "Số cách chọn $3$ học sinh trong tổ để bầu vào $3$ chức vụ khác nhau: Tổ trưởng, Tổ phó và Thư kí là $C_{10}^3 = 120$ cách.",
                            "is_true": False,
                            "explanation": "Bẫy phân biệt thứ tự: Vì $3$ chức vụ khác nhau nên có thứ tự, phải dùng chỉnh hợp $A_{10}^3 = 720$ cách (không phải tổ hợp $C_{10}^3$).",
                        },
                        {
                            "label": "c",
                            "text": "Số cách chọn ra một nhóm gồm $3$ học sinh sao cho có cả nam và nữ là $96$ cách.",
                            "is_true": True,
                            "explanation": "Lấy tổng số cách chọn $3$ học sinh bất kì trừ đi trường hợp chỉ toàn nam hoặc chỉ toàn nữ: $C_{10}^3 - (C_6^3 + C_4^3) = 120 - (20 + 4) = 96$ cách.",
                        },
                        {
                            "label": "d",
                            "text": "Số cách xếp cả $10$ học sinh thành một hàng ngang sao cho $4$ học sinh nữ luôn đứng cạnh nhau là $17\\,280$ cách.",
                            "is_true": False,
                            "explanation": "Gom $4$ bạn nữ thành $1$ khối ($4!$ cách xếp trong khối). Khối này cùng $6$ bạn nam tạo thành $7$ phần tử ($7!$ cách xếp). Tổng cộng có $7! \\cdot 4! = 5040 \\cdot 24 = 120\\,960$ cách.",
                        },
                    ],
                }
            ],
        },
        "Chương VI - Thống kê và xác suất": {
            "trap_rules": [
                "Bẫy 1 (Phương sai vs Độ lệch chuẩn): Độ lệch chuẩn $s = \\sqrt{s^2}$ có CÙNG ĐƠN VỊ ĐO với dữ liệu gốc, còn phương sai $s^2$ có đơn vị là bình phương đơn vị gốc.",
                "Bẫy 2 (Tứ phân vị): Để tìm trung vị $Q_2$ và các tứ phân vị $Q_1, Q_3$, bắt buộc phải SẮP XẾP mẫu số liệu theo thứ tự không giảm trước khi chia đôi.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C6_01",
                    "stem": "Một hộp đựng $5$ viên bi màu đỏ và $4$ viên bi màu xanh có cùng kích thước và khối lượng. Lấy ngẫu nhiên đồng thời $3$ viên bi từ hộp.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Số phần tử của không gian mẫu là $n(\\Omega) = C_9^3 = 84$.",
                            "is_true": True,
                            "explanation": "Lấy đồng thời $3$ viên từ $9$ viên không phân biệt thứ tự nên $n(\\Omega) = C_9^3 = 84$.",
                        },
                        {
                            "label": "b",
                            "text": "Xác suất để lấy được cả $3$ viên bi đều màu đỏ là $\\frac{5}{42}$.",
                            "is_true": True,
                            "explanation": "Số cách lấy $3$ bi đỏ là $C_5^3 = 10$. Xác suất là $P = \\frac{10}{84} = \\frac{5}{42}$.",
                        },
                        {
                            "label": "c",
                            "text": "Xác suất để lấy được ít nhất $1$ viên bi màu đỏ là $\\frac{20}{21}$.",
                            "is_true": True,
                            "explanation": "Biến cố đối là cả $3$ viên đều màu xanh ($C_4^3 = 4$ cách). Do đó xác suất cần tìm là $P = 1 - \\frac{4}{84} = \\frac{80}{84} = \\frac{20}{21}$.",
                        },
                        {
                            "label": "d",
                            "text": "Xác suất để lấy được đúng $2$ viên bi màu đỏ và $1$ viên bi màu xanh là $\\frac{14}{84}$.",
                            "is_true": False,
                            "explanation": "Bẫy dùng nhầm quy tắc cộng thay vì quy tắc nhân: Số kết quả thuận lợi là $C_5^2 \\cdot C_4^1 = 10 \\cdot 4 = 40$ (chứ không phải $10 + 4 = 14$). Xác suất đúng là $\\frac{40}{84} = \\frac{10}{21}$.",
                        },
                    ],
                }
            ],
        },
        "Chương VII - Phương pháp tọa độ trong mặt phẳng": {
            "trap_rules": [
                "Bẫy 1 (Đổi vectơ chỉ phương sang vectơ pháp tuyến): Đường thẳng có VTCP $\\vec{u} = (u_1; u_2)$ thì có VTPT là $\\vec{n} = (-u_2; u_1)$ hoặc $(u_2; -u_1)$ (phải đảo vị trí VÀ đổi dấu 1 tọa độ).",
                "Bẫy 2 (Điều kiện phương trình đường tròn): Phương trình $x^2 + y^2 - 2ax - 2by + c = 0$ chỉ là phương trình đường tròn khi và chỉ khi $a^2 + b^2 - c > 0$ (bán kính $R = \\sqrt{a^2 + b^2 - c}$). Hệ số của $x^2$ và $y^2$ phải bằng nhau.",
            ],
            "true_false_questions": [
                {
                    "id": "T10_C7_01",
                    "stem": "Trong mặt phẳng tọa độ $Oxy$, cho điểm $I(2; -3)$ và đường thẳng $\\Delta: 3x - 4y + 7 = 0$.",
                    "statements": [
                        {
                            "label": "a",
                            "text": "Đường thẳng $\\Delta$ có một vectơ pháp tuyến là $\\vec{n} = (3; -4)$ và một vectơ chỉ phương là $\\vec{u} = (4; 3)$.",
                            "is_true": True,
                            "explanation": "Ta có $\\vec{n}\\cdot\\vec{u} = 3\\cdot 4 + (-4)\\cdot 3 = 0$, hoàn toàn chính xác.",
                        },
                        {
                            "label": "b",
                            "text": "Khoảng cách từ điểm $I(2; -3)$ đến đường thẳng $\\Delta$ bằng $1$.",
                            "is_true": False,
                            "explanation": "Áp dụng công thức: $d(I, \\Delta) = \\frac{|3(2) - 4(-3) + 7|}{\\sqrt{3^2 + (-4)^2}} = \\frac{|6 + 12 + 7|}{5} = \\frac{25}{5} = 5$ (không phải $1$).",
                        },
                        {
                            "label": "c",
                            "text": "Đường tròn $(C)$ tâm $I(2; -3)$ và tiếp xúc với đường thẳng $\\Delta$ có phương trình là $(x - 2)^2 + (y + 3)^2 = 25$.",
                            "is_true": True,
                            "explanation": "Vì đường tròn tiếp xúc với $\\Delta$ nên bán kính $R = d(I, \\Delta) = 5 \\Rightarrow R^2 = 25$. Phương trình là $(x - 2)^2 + (y + 3)^2 = 25$.",
                        },
                        {
                            "label": "d",
                            "text": "Đường thẳng $d$ đi qua điểm $I(2; -3)$ và vuông góc với $\\Delta$ có phương trình tổng quát là $3x - 4y - 18 = 0$.",
                            "is_true": False,
                            "explanation": "Bẫy song song vs vuông góc: Vì $d \\perp \\Delta$ nên $d$ nhận VTCP $\\vec{u} = (4; 3)$ của $\\Delta$ làm VTPT. Phương trình của $d$ phải là $4(x - 2) + 3(y + 3) = 0 \\Leftrightarrow 4x + 3y + 1 = 0$.",
                        },
                    ],
                }
            ],
        },
    },
}


# =========================
# KHO BÀI TẬP SƯU TẦM (16 NGUỒN CHỌN LỌC)
# =========================
DEFAULT_RESOURCES_BY_SUBJECT: Dict[str, List[Dict]] = {
    "Toán 10": [
        {
            "title": "Chương I. Mệnh đề. Tập hợp",
            "source": "Loigiaihay",
            "chapter": "Chương I - Mệnh đề toán học, tập hợp",
            "topic": "Mệnh đề, tập hợp",
            "type": "Lý thuyết + Bài tập",
            "url": "https://loigiaihay.com/chuong-i-menh-de-tap-hop-e1832.html",
            "note": "Tổng hợp lý thuyết và bài tập chương Mệnh đề tập hợp Toán 10.",
        },
        {
            "title": "Toán 10 Kết nối tri thức Chương 1: Mệnh đề và tập hợp",
            "source": "VietJack",
            "chapter": "Chương I - Mệnh đề toán học, tập hợp",
            "topic": "Mệnh đề, tập hợp",
            "type": "Lý thuyết + Giải bài tập",
            "url": "https://vietjack.com/toan-10-kn/chuong-1-menh-de-va-tap-hop.jsp",
            "note": "Hướng dẫn giải chi tiết SGK Toán 10 bộ Kết nối tri thức.",
        },
    ],
    "Vật lý 11": [
        {
            "title": "Bộ đề thi Giữa kì 1 Vật lí 11 Kết nối tri thức (Chuẩn cấu trúc mới)",
            "source": "VietJack",
            "chapter": "Chương I - Dao động",
            "topic": "Đề kiểm tra Giữa kì 1",
            "type": "Đề kiểm tra",
            "url": "https://vietjack.com/de-kiem-tra-lop-11/de-thi-vat-li-11-giua-ki-1-ket-noi-tri-thuc.jsp",
            "note": "Tuyển tập đề kiểm tra Giữa kì 1 có ma trận, câu hỏi Đúng/Sai và Trả lời ngắn.",
        },
        {
            "title": "Bộ đề thi Học kì 1 Vật lí 11 Kết nối tri thức có đáp án chi tiết",
            "source": "VietJack",
            "chapter": "Chương II - Sóng",
            "topic": "Đề kiểm tra Cuối kì 1 (Dao động & Sóng)",
            "type": "Đề kiểm tra",
            "url": "https://vietjack.com/de-kiem-tra-lop-11/de-thi-vat-li-11-hoc-ki-1-ket-noi-tri-thuc.jsp",
            "note": "Đề thi tổng hợp kiến thức Chương I và Chương II chuẩn định dạng thi THPT.",
        },
        {
            "title": "Bộ đề thi Giữa học kì 2 Vật lí 11 Kết nối tri thức",
            "source": "Loigiaihay",
            "chapter": "Chương III - Điện trường",
            "topic": "Đề kiểm tra Giữa kì 2",
            "type": "Đề kiểm tra",
            "url": "https://loigiaihay.com/de-thi-giua-hoc-ki-2-vat-li-11-ket-noi-tri-thuc-de-so-1-a155509.html",
            "note": "Đề kiểm tra chuyên sâu Chương Điện trường kèm lời giải chi tiết từng bước.",
        },
        {
            "title": "Đề thi Học kì 2 Vật lí 11 Kết nối tri thức (Có giải chi tiết)",
            "source": "Loigiaihay",
            "chapter": "Chương IV - Dòng điện, mạch điện",
            "topic": "Đề kiểm tra Cuối kì 2",
            "type": "Đề kiểm tra",
            "url": "https://loigiaihay.com/de-thi-hoc-ki-2-vat-li-11-ket-noi-tri-thuc-de-so-1-a161229.html",
            "note": "Đề kiểm tra cuối năm bao quát Điện trường, Tụ điện, Định luật Ohm và Công suất điện.",
        },
        {
            "title": "Ma trận và Bản đặc tả Đề kiểm tra Vật lí 11 theo CV 7991",
            "source": "Khác",
            "chapter": "Chương I - Dao động",
            "topic": "Ma trận đặc tả đề kiểm tra",
            "type": "Đề kiểm tra",
            "url": "https://hoatieu.vn/bo-de-thi-giua-hoc-ki-1-vat-li-11-ket-noi-tri-thuc-238912",
            "note": "Tài liệu chuẩn hóa tỉ lệ Nhận biết - Thông hiểu - Vận dụng cho đề kiểm tra.",
        },
        {
            "title": "Chuyên đề Dao động điều hòa, Con lắc lò xo & Con lắc đơn",
            "source": "VietJack",
            "chapter": "Chương I - Dao động",
            "topic": "Phân dạng bài tập Dao động",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vietjack.com/vat-ly-lop-11/dao-dong-cddt.jsp",
            "note": "Phân dạng chi tiết phương trình dao động, vòng tròn lượng giác và năng lượng.",
        },
        {
            "title": "Chuyên đề Dao động tắt dần, Cưỡng bức và Cộng hưởng",
            "source": "VietJack",
            "chapter": "Chương I - Dao động",
            "topic": "Bài 6. Dao động tắt dần. Dao động cưỡng bức. Cộng hưởng",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vietjack.com/vat-ly-lop-11/dao-dong-dieu-hoa-tat-dan-va-hien-tuong-cong-huong-cddt.jsp",
            "note": "Phương pháp giải bài toán độ giảm biên độ và năng lượng trong dao động tắt dần.",
        },
        {
            "title": "Hệ thống bài tập Sóng cơ, Giao thoa và Sóng dừng KNTT",
            "source": "VietJack",
            "chapter": "Chương II - Sóng",
            "topic": "Bài 12. Giao thoa sóng & Bài 13. Sóng dừng",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vietjack.com/vat-li-11-kn/chuong-2-song.jsp",
            "note": "Tổng hợp lý thuyết và lời giải chi tiết toàn bộ Chương II SGK Kết nối tri thức.",
        },
        {
            "title": "Ngân hàng trắc nghiệm Sóng điện từ và Giao thoa ánh sáng",
            "source": "Loigiaihay",
            "chapter": "Chương II - Sóng",
            "topic": "Bài 11. Sóng điện từ",
            "type": "Bài tập",
            "url": "https://loigiaihay.com/bai-tap-trac-nghiem-li-11-ket-noi-tri-thuc-c1680.html",
            "note": "Câu hỏi trắc nghiệm phân theo từng bài học của bộ sách Kết nối tri thức.",
        },
        {
            "title": "Chuyên đề Điện trường, Định luật Coulomb và Tụ điện",
            "source": "VietJack",
            "chapter": "Chương III - Điện trường",
            "topic": "Phân dạng bài tập Điện trường",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vietjack.com/vat-ly-lop-11/dien-truong-cddt.jsp",
            "note": "Phương pháp giải bài toán cân bằng điện tích, quỹ đạo parabol của electron và ghép tụ.",
        },
        {
            "title": "Trắc nghiệm & Đề ôn tập Chương 4: Dòng điện, mạch điện KNTT",
            "source": "VietJack",
            "chapter": "Chương IV - Dòng điện, mạch điện",
            "topic": "Định luật Ohm, Nguồn điện, Công suất điện",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vietjack.com/vat-li-11-kn/trac-nghiem-chuong-4-dong-dien-mach-dien.jsp",
            "note": "Tài liệu bổ sung toàn diện lý thuyết và bài tập cho Chương IV.",
        },
        {
            "title": "Tóm tắt toàn bộ Công thức Vật lí 11 Kết nối tri thức cả năm",
            "source": "VietJack",
            "chapter": "Chương IV - Dòng điện, mạch điện",
            "topic": "Sổ tay công thức Vật lí 11",
            "type": "Lý thuyết",
            "url": "https://vietjack.com/vat-li-11-kn/ly-thuyet-vat-li-lop-11.jsp",
            "note": "Hệ thống hóa toàn bộ định nghĩa và công thức trọng tâm 4 chương SGK.",
        },
        {
            "title": "Tài liệu Chuyên đề học tập Vật lí 11 Kết nối tri thức (Cả 3 chuyên đề)",
            "source": "Khác",
            "chapter": "Chuyên đề I - Trường hấp dẫn",
            "topic": "Trường hấp dẫn, Thế hấp dẫn & Vệ tinh",
            "type": "Lý thuyết + Bài tập",
            "url": "https://thi247.com/chuyen-de-hoc-tap-vat-li-11-ket-noi-tri-thuc-voi-cuoc-song/",
            "note": "Hướng dẫn giải chi tiết các câu hỏi hoạt động trong sách Chuyên đề học tập Vật lí 11.",
        },
        {
            "title": "Chuyên đề Truyền thông tin bằng sóng vô tuyến (AM/FM, ADC/DAC, dB)",
            "source": "Khác",
            "chapter": "Chuyên đề II - Truyền thông tin bằng sóng vô tuyến",
            "topic": "Biến điệu AM/FM và Suy giảm tín hiệu",
            "type": "Lý thuyết + Bài tập",
            "url": "https://vndoc.com/vat-ly-11-ket-noi-tri-thuc",
            "note": "Lý thuyết và bài tập tính băng thông kênh truyền và độ suy hao tín hiệu theo Decibel.",
        },
        {
            "title": "Chuyên đề Mở đầu điện tử học: Cảm biến, Op-Amp và Mạch tự động",
            "source": "Khác",
            "chapter": "Chuyên đề III - Mở đầu điện tử học",
            "topic": "Cảm biến LDR/NTC và Khuếch đại thuật toán",
            "type": "Lý thuyết + Bài tập",
            "url": "https://tailieugiaovien.edu.vn/lesson/chuyen-de-vat-li-11-ket-noi-tri-thuc-ca-nam/",
            "note": "Phân tích sơ đồ mạch tự động chiếu sáng, báo rò khí và đóng mở van nước hồng ngoại.",
        },
        {
            "title": "Học liệu tương tác và Bài luyện tập Vật lí 11 Kết nối tri thức",
            "source": "Khác",
            "chapter": "Chương I - Dao động",
            "topic": "Mô phỏng và Luyện tập tương tác",
            "type": "Lý thuyết + Bài tập",
            "url": "https://olm.vn/bg/vat-li-11-ket-noi-tri-thuc-voi-cuoc-song-17728",
            "note": "Hệ thống bài học tương tác trực tuyến bám sát 26 bài học SGK.",
        },
    ],
}


# =========================
# CÁC HÀM TIỆN ÍCH & GỌI GROQ AI CHUNG CHO 2 MÔN
# =========================
def safe_fetch_meta(url: str) -> Dict[str, str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else url
        desc_tag = soup.find("meta", attrs={"name": "description"})
        desc = desc_tag.get("content", "").strip() if desc_tag else ""
        return {"title": title, "description": desc}
    except Exception:
        return {"title": url, "description": ""}


def filter_resources(
    resources: List[Dict],
    chapter: Optional[str] = None,
    source: Optional[str] = None,
    keyword: Optional[str] = None,
) -> List[Dict]:
    out = []
    for r in resources:
        ok = True
        if chapter and chapter != "Tất cả" and r["chapter"] != chapter:
            ok = False
        if source and source != "Tất cả" and r["source"] != source:
            ok = False
        if keyword:
            haystack = " ".join(
                [r.get("title", ""), r.get("topic", ""), r.get("note", ""), r.get("chapter", "")]
            )
            if keyword.lower() not in haystack.lower():
                ok = False
        if ok:
            out.append(r)
    return out


def calculate_gdpt2018_tf_score(correct_count: int) -> float:
    """Tính điểm câu trắc nghiệm Đúng/Sai 4 ý theo quy chuẩn Bộ GD&ĐT (CV 7991)."""
    score_map = {0: 0.0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1.0}
    return score_map.get(correct_count, 0.0)


def build_system_prompt(subject: str, chapter: str, topic: str, curriculum: Dict) -> str:
    curriculum_text = "\n".join(
        [f"- {s}" for s in curriculum.get(chapter, {}).get("sections", [])]
    )
    cheat_text = "\n".join(
        [f"- {s}" for s in curriculum.get(chapter, {}).get("cheat_sheet", [])]
    )
    trap_list = (
        TRUE_FALSE_DATA_BY_SUBJECT.get(subject, {})
        .get(chapter, {})
        .get("trap_rules", [])
    )
    trap_text = (
        "\n".join([f"- {t}" for t in trap_list])
        if trap_list
        else "- Chú ý kiểm tra chặt chẽ điều kiện xác định, đơn vị đo và dấu của đại lượng."
    )

    if subject == "Toán 10":
        role_desc = (
            "Bạn là trợ lý học tập Toán 10 cho học sinh THPT Việt Nam theo chương trình "
            "Sách giáo khoa Kết nối tri thức với cuộc sống."
        )
    else:
        role_desc = (
            "Bạn là trợ lý ảo chuyên gia môn Vật lý 11 theo chương trình Sách giáo khoa "
            "Kết nối tri thức với cuộc sống."
        )

    return f"""
{role_desc}
Mục tiêu: giải thích ngắn gọn, chuẩn xác theo SGK, dễ hiểu, ưu tiên phương pháp giải tiêu chuẩn và rèn luyện tư duy biện luận câu hỏi Đúng/Sai theo cấu trúc thi mới (Công văn 7991 của Bộ GD&ĐT).

Quy tắc:
- Chỉ trả lời trong phạm vi chương trình {subject}.
- Tuân thủ chặt chẽ các định nghĩa, kí hiệu và công thức chuẩn của bộ sách Kết nối tri thức.
- Nếu câu hỏi của người dùng là dạng Trắc nghiệm Đúng/Sai (có các mệnh đề a, b, c, d), hãy phân tích từng mệnh đề theo cấu trúc: [Mệnh đề] -> [Kết luận: ĐÚNG hoặc SAI] -> [Giải thích chi tiết & Chỉ rõ bẫy tư duy (nếu có)].
- Với bài tập tự luận hoặc hiện tượng thực tế, trình bày theo format: Ý chính -> Các bước giải / Phân tích hiện tượng -> Kết luận.
- Với công thức Toán/Vật lý, luôn dùng LaTeX để hiển thị chuẩn: công thức trong dòng đặt giữa $...$, công thức riêng dòng đặt giữa $$...$$.
- Dùng đúng ký hiệu SI và ký hiệu toán học: $\\pi$, $\\omega$, $\\Delta$, $\\le$, $\\ge$, $\\sqrt{{}}$, $\\frac{{}}{{}}$; không viết mã LaTeX trần bên ngoài delimiters.

Môn học: {subject}
Chương đang chọn: {chapter}
Chủ đề đang chọn: {topic}

Các mục trọng tâm trong chương:
{curriculum_text}

Ghi nhớ công thức cốt lõi (Local RAG - Cheat Sheet):
{cheat_text}

Quy tắc nhận diện bẫy tư duy Đúng/Sai trọng tâm của chương (Local RAG - Conceptual Traps):
{trap_text}
""".strip()


def ai_answer_groq(
    question: str,
    subject: str,
    chapter: str,
    topic: str,
    curriculum: Dict,
    chat_history: List[Dict],
) -> str:
    api_key = get_secret_or_env("GROQ_API_KEY")
    if not api_key or Groq is None:
        return (
            "⚠️ Chưa tìm thấy `GROQ_API_KEY` trong file `.env` hoặc Streamlit Secrets.\n\n"
            "Hãy kiểm tra lại tệp `.env` ở thư mục gốc và dán mã khóa Groq của bạn vào đó "
            "(khóa bắt đầu bằng `gsk_`), sau đó khởi động lại ứng dụng."
        )

    try:
        client = Groq(api_key=api_key)

        messages = [
            {
                "role": "system",
                "content": build_system_prompt(subject, chapter, topic, curriculum),
            }
        ]

        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": question})

        # Hỗ trợ linh hoạt cả model có reasoning_effort (như gpt-oss-120b) và model thường (như llama-3.3-70b)
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.2,
                reasoning_effort="low",
                max_tokens=2048,
                messages=messages,
            )
        except TypeError:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.2,
                max_tokens=2048,
                messages=messages,
            )
        except Exception as inner_err:
            if "reasoning_effort" in str(inner_err).lower():
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    temperature=0.2,
                    max_tokens=2048,
                    messages=messages,
                )
            else:
                raise inner_err

        content = resp.choices[0].message.content
        if not content:
            return "Groq không trả về nội dung câu trả lời. Hãy thử lại với câu hỏi ngắn hơn."
        return content
    except Exception as e:
        return f"Lỗi khi gọi Groq API: {e}"


def render_resource_card(r: Dict):
    st.markdown(
        f"""
        <div style="
            padding: 14px 16px;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            margin-bottom: 12px;
            background: #ffffff;
        ">
            <div style="font-size: 18px; font-weight: 700; color: #1f2937;">{r['title']}</div>
            <div style="margin-top: 4px; color: #4b5563;">
                Nguồn: <b>{r['source']}</b> · Kiểu: {r['type']}
            </div>
            <div style="margin-top: 4px; color: #4b5563;">
                Chương: {r['chapter']}
            </div>
            <div style="margin-top: 4px; color: #6b7280;">
                {r.get('note', '')}
            </div>
            <div style="margin-top: 10px;">
                <a href="{r['url']}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: 600;">🔗 Mở link gốc</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# KHỞI TẠO SESSION STATE CHO 2 MÔN
# =========================
if "messages_by_subject" not in st.session_state:
    st.session_state.messages_by_subject = {
        "Toán 10": [
            {
                "role": "assistant",
                "content": (
                    "👋 Chào bạn, mình là trợ lý Toán 10. "
                    "Hãy chọn chương ở thanh bên trái và đặt câu hỏi hoặc bài tập Đúng/Sai, mình sẽ phân tích từng bước chuẩn SGK!"
                ),
            }
        ],
        "Vật lý 11": [
            {
                "role": "assistant",
                "content": (
                    "⚡ Chào bạn! Mình là Trợ lý ảo Vật lý 11 (Sử dụng Groq AI & Local RAG). "
                    "Mình hỗ trợ tra cứu công thức, giải thích hiện tượng thực tiễn và phân tích bẫy tư duy Đúng/Sai chuẩn SGK Kết nối tri thức!"
                ),
            }
        ],
    }

if "catalog_by_subject" not in st.session_state:
    st.session_state.catalog_by_subject = {
        "Toán 10": list(DEFAULT_RESOURCES_BY_SUBJECT["Toán 10"]),
        "Vật lý 11": list(DEFAULT_RESOURCES_BY_SUBJECT["Vật lý 11"]),
    }

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None


# =========================
# SIDEBAR ĐIỀU HƯỚNG & CHỌN MÔN
# =========================
subject_choice = st.sidebar.selectbox(
    "Chọn môn học",
    ["Toán 10", "Vật lý 11"],
    index=1,
)

subject_icon = "📘" if subject_choice == "Toán 10" else "⚡"
st.sidebar.title(f"{subject_icon} Trợ lý học tập {subject_choice}")

page = st.sidebar.radio(
    "Điều hướng",
    ["Trang chủ", "Trợ lý AI", "Kho kiến thức", "Bài tập sưu tầm", "Xuất dữ liệu"],
)

CURRICULUM = CURRICULUM_BY_SUBJECT[subject_choice]
CURRENT_CATALOG = st.session_state.catalog_by_subject[subject_choice]
CURRENT_MESSAGES = st.session_state.messages_by_subject[subject_choice]
CURRENT_TF_DATA = TRUE_FALSE_DATA_BY_SUBJECT.get(subject_choice, {})

st.sidebar.markdown("---")
chosen_chapter = st.sidebar.selectbox("Chọn chương", list(CURRICULUM.keys()))
chosen_topic = st.sidebar.text_input("Gợi ý chủ đề", value="")

if not chosen_topic:
    chosen_topic = CURRICULUM[chosen_chapter]["sections"][0]

st.sidebar.markdown("---")
st.sidebar.caption(f"🚀 Động cơ AI: Groq API ({MODEL_DISPLAY_NAME}) + Local RAG.")


# =========================
# 1. TRANG CHỦ
# =========================
if page == "Trang chủ":
    if subject_choice == "Toán 10":
        st.title("📘 Trợ lý học tập Toán 10")
        st.write(
            "Ứng dụng hỗ trợ học sinh ôn tập lý thuyết, rèn luyện tư duy biện luận câu hỏi Đúng/Sai, "
            "giải bài tập từng bước và quản lý kho học liệu tham khảo."
        )
    else:
        st.title("⚡ Trợ lý ảo Tra cứu & Luyện tư duy Đúng/Sai Vật lý 11")
        st.write(
            "Hệ thống thông minh tích hợp **Local RAG** bám sát bộ sách *Kết nối tri thức với cuộc sống*, "
            "giúp giải đáp hiện tượng thực tế, tra cứu công thức và phát hiện bẫy logic trong định dạng đề thi Đúng/Sai mới."
        )

    total_tf_questions = sum(
        len(ch_data.get("true_false_questions", []))
        for ch_data in CURRENT_TF_DATA.values()
    )
    total_trap_rules = sum(
        len(ch_data.get("trap_rules", []))
        for ch_data in CURRENT_TF_DATA.values()
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Số chương / chuyên đề", len(CURRICULUM))
    with col2:
        st.metric("Quy tắc chống bẫy Đúng/Sai", f"{total_trap_rules} quy tắc")
    with col3:
        st.metric("Bộ câu hỏi Đúng/Sai mẫu", f"{total_tf_questions} câu ({total_tf_questions * 4} ý)")
    with col4:
        st.metric("Nguồn học liệu uy tín", len(CURRENT_CATALOG))

    st.markdown("### 📚 Cấu trúc nội dung môn học & Hệ thống Local RAG")
    for chapter, info in CURRICULUM.items():
        with st.expander(chapter, expanded=False):
            st.write(info["summary"])
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**📌 Các bài học chính:**")
                for s in info["sections"]:
                    st.write(f"- {s}")
            with c_right:
                traps = CURRENT_TF_DATA.get(chapter, {}).get("trap_rules", [])
                st.markdown(f"**🛡️ Quy tắc chống bẫy Đúng/Sai ({len(traps)} bẫy trọng tâm):**")
                for t in traps:
                    st.markdown(f"- {render_math_text(t)}")

# =========================
# 2. TRỢ LÝ AI (TÍCH HỢP CHỨC NĂNG 1: LOCAL RAG TRAP RULES & QUICK BUTTONS)
# =========================
elif page == "Trợ lý AI":
    if subject_choice == "Toán 10":
        st.title("📘 Trợ lý AI giải thích & Biện luận Toán 10")
        st.caption(
            "Chọn chương, chủ đề và đặt câu hỏi (hoặc dán câu trắc nghiệm Đúng/Sai), AI sẽ phân tích từng mệnh đề theo chuẩn SGK."
        )
        input_placeholder = "Nhập câu hỏi hoặc câu trắc nghiệm Đúng/Sai Toán 10..."
    else:
        st.title("⚡ Trợ lý AI giải đáp & Phân tích bẫy Đúng/Sai Vật lý 11")
        st.caption(
            "Hỏi đáp lí thuyết, hiện tượng thực tiễn và vạch trần bẫy tư duy trong câu hỏi Đúng/Sai bám sát bộ sách Kết nối tri thức."
        )
        input_placeholder = "Nhập câu hỏi, hiện tượng hoặc đề bài Đúng/Sai Vật lý 11..."

    col_top1, col_top2 = st.columns([4, 1])
    with col_top1:
        topic_select = st.selectbox(
            "Mảng kiến thức trọng tâm",
            CURRICULUM[chosen_chapter]["sections"],
            index=0,
        )
    with col_top2:
        st.write("")
        st.write("")
        if st.button("🗑️ Xóa lịch sử"):
            st.session_state.messages_by_subject[subject_choice] = [
                {
                    "role": "assistant",
                    "content": f"Đã làm mới đoạn chat cho môn {subject_choice}. Bạn cần phân tích câu hỏi hay bài tập nào tiếp theo?",
                }
            ]
            st.rerun()

    with st.expander("🛡️ Xem nhanh gói Tri thức & Quy tắc chống bẫy đang nạp cho AI ở chương này", expanded=False):
        st.markdown("**1. Công thức cốt lõi (Cheat Sheet):**")
        for cs in CURRICULUM[chosen_chapter].get("cheat_sheet", []):
            st.markdown(f"- {render_math_text(cs)}")
        st.markdown("**2. Quy tắc nhận diện Bẫy tư duy Đúng/Sai (Conceptual Traps):**")
        for tr in CURRENT_TF_DATA.get(chosen_chapter, {}).get("trap_rules", []):
            st.markdown(f"- {render_math_text(tr)}")

    st.markdown("### 📎 Nhập bằng ảnh hoặc giọng nói")
    attachment_col1, attachment_col2 = st.columns(2)
    with attachment_col1:
        uploaded_image = st.file_uploader(
            "Tải ảnh đề bài/công thức",
            type=["png", "jpg", "jpeg", "webp"],
            help="Ảnh sẽ được OCR tiếng Việt và đưa vào câu hỏi.",
        )
    with attachment_col2:
        audio_input = st.audio_input(
            "Ghi âm câu hỏi",
            help="Dừng ghi âm để chuyển lời nói thành văn bản bằng Groq Whisper.",
        )

    pending_attachment_question = ""
    current_image_hash = None
    current_audio_hash = None
    if uploaded_image:
        image_bytes = uploaded_image.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()
        current_image_hash = image_hash
        if st.session_state.get("last_image_hash") != image_hash:
            try:
                extracted_text = extract_text_from_image(uploaded_image)
                st.session_state.last_image_hash = image_hash
                st.session_state.last_image_text = extracted_text
            except (OSError, RuntimeError) as error:
                st.error(f"Không thể đọc ảnh: {error}")
                st.session_state.last_image_hash = image_hash
                st.session_state.last_image_text = ""

        extracted_text = st.session_state.get("last_image_text", "")
        st.image(uploaded_image, caption="Ảnh đã nhận", use_container_width=True)
        if extracted_text and st.session_state.get("processed_image_hash") != image_hash:
            with st.expander("Văn bản trích xuất từ ảnh", expanded=True):
                safe_render_markdown(extracted_text)
            pending_attachment_question = (
                "Hãy phân tích ảnh/đề bài dưới đây, giải thích và đưa ra kết quả phù hợp. "
                f"Nội dung OCR từ ảnh:\n{extracted_text}"
            )
        elif not extracted_text:
            st.warning("Không nhận diện được chữ trong ảnh. Hãy thử ảnh rõ hơn.")

    if audio_input:
        audio_bytes = audio_input.getvalue()
        audio_hash = hashlib.sha256(audio_bytes).hexdigest()
        current_audio_hash = audio_hash
        if st.session_state.get("last_audio_hash") != audio_hash:
            try:
                with st.spinner("Đang chuyển lời nói thành văn bản..."):
                    transcript = transcribe_audio(audio_input)
                st.session_state.last_audio_hash = audio_hash
                st.session_state.last_audio_text = transcript
            except Exception as error:
                st.error(f"Không thể chuyển âm thanh thành văn bản: {error}")
                st.session_state.last_audio_hash = audio_hash
                st.session_state.last_audio_text = ""

        transcript = st.session_state.get("last_audio_text", "")
        if transcript and st.session_state.get("processed_audio_hash") != audio_hash:
            st.info(f"🎙️ Đã nhận dạng: {transcript}")
            pending_attachment_question = (
                f"{pending_attachment_question}\n\n"
                f"Câu hỏi bằng giọng nói:\n{transcript}"
            ).strip()

    for msg in CURRENT_MESSAGES:
        with st.chat_message(msg["role"]):
            safe_render_markdown(msg["content"])

    typed_question = st.chat_input(input_placeholder)

    # Kiểm tra nếu có câu hỏi được kích hoạt từ nút bấm nhanh (Quick Prompt)
    queued_q = st.session_state.queued_prompt
    if queued_q:
        st.session_state.queued_prompt = None

    user_question = (
        f"{typed_question}\n\n{pending_attachment_question}".strip()
        if typed_question and pending_attachment_question
        else typed_question or pending_attachment_question or queued_q
    )

    if user_question:
        if current_image_hash:
            st.session_state.processed_image_hash = current_image_hash
        if current_audio_hash:
            st.session_state.processed_audio_hash = current_audio_hash
        CURRENT_MESSAGES.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            safe_render_markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("AI đang đối chiếu Local RAG, kiểm tra bẫy tư duy và phân tích..."):
                answer = ai_answer_groq(
                    user_question,
                    subject_choice,
                    chosen_chapter,
                    topic_select,
                    CURRICULUM,
                    CURRENT_MESSAGES[:-1],
                )
            safe_render_markdown(answer)

        CURRENT_MESSAGES.append({"role": "assistant", "content": answer})

    st.markdown("---")
    st.markdown("### 💡 Câu hỏi mẫu & Thử nghiệm nhanh (Bấm để gửi ngay cho AI)")
    sample_qs = CURRICULUM[chosen_chapter].get("sample_questions", [])
    tf_qs = CURRENT_TF_DATA.get(chosen_chapter, {}).get("true_false_questions", [])

    btn_cols = st.columns(3)
    for idx, sq in enumerate(sample_qs[:2]):
        with btn_cols[idx]:
            if st.button(f"📌 Câu hỏi mẫu {idx + 1}: {sq[:55]}...", key=f"sq_{idx}", use_container_width=True):
                st.session_state.queued_prompt = sq
                st.rerun()

    if tf_qs:
        first_tf = tf_qs[0]
        tf_prompt_lines = [
            f"Hãy giải chi tiết và chỉ rõ bẫy tư duy trong câu trắc nghiệm Đúng/Sai sau:\nĐề bài: {first_tf['stem']}"
        ]
        for st_item in first_tf["statements"]:
            tf_prompt_lines.append(f"{st_item['label']}) {st_item['text']}")
        full_tf_prompt = "\n".join(tf_prompt_lines)
        with btn_cols[2]:
            if st.button(
                "🎯 Thử AI giải câu Đúng/Sai mẫu của chương",
                key="sq_tf_demo",
                use_container_width=True,
            ):
                st.session_state.queued_prompt = full_tf_prompt
                st.rerun()

# =========================
# 3. KHO KIẾN THỨC (TÍCH HỢP CHỨC NĂNG 2: CẨM NANG BẪY & PHÒNG LUYỆN ĐÚNG/SAI TƯƠNG TÁC)
# =========================
elif page == "Kho kiến thức":
    st.title(f"📖 Kho kiến thức & Luyện bẫy Đúng/Sai {subject_choice}")
    info = CURRICULUM[chosen_chapter]
    chapter_tf_data = CURRENT_TF_DATA.get(chosen_chapter, {})

    st.subheader(chosen_chapter)
    st.write(info["summary"])

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("### 📌 Các nội dung chính")
        for s in info["sections"]:
            st.write(f"- {s}")

        st.markdown("### 🔑 Từ khóa tra cứu")
        st.write(", ".join([f"`{kw}`" for kw in info.get("keywords", [])]))

    with c2:
        st.markdown("### ⚡ Ghi nhớ nhanh & Công thức (Local RAG)")
        for s in info["cheat_sheet"]:
            st.markdown(f"- {render_math_text(s)}")

    st.markdown("---")
    st.markdown("### 🛡️ Cẩm nang nhận diện Bẫy tư duy trong câu hỏi Đúng/Sai")
    st.caption(
        "Tổng hợp các điểm mù lý thuyết, điều kiện biên và bẫy dấu đại số học sinh thường mất điểm nhất trong cấu trúc đề thi mới."
    )
    trap_rules = chapter_tf_data.get("trap_rules", [])
    if trap_rules:
        for trap in trap_rules:
            st.warning(render_math_text(trap))
    else:
        st.info("Chưa có dữ liệu bẫy tư duy cho chương này.")

    st.markdown("---")
    st.markdown("### 🎯 Phòng luyện & Chấm điểm Trắc nghiệm Đúng/Sai (Chuẩn Công văn 7991)")
    st.caption(
        "Quy tắc tính điểm chuẩn của Bộ GD&ĐT cho mỗi câu hỏi 4 mệnh đề: "
        "Đúng **1 ý** được **0,1 điểm** · Đúng **2 ý** được **0,25 điểm** · "
        "Đúng **3 ý** được **0,5 điểm** · Đúng **cả 4 ý** được **1,0 điểm**."
    )

    tf_questions = chapter_tf_data.get("true_false_questions", [])
    if not tf_questions:
        st.info("Chưa có câu hỏi Đúng/Sai mẫu cho chương này.")
    else:
        for q_idx, q in enumerate(tf_questions, start=1):
            qid = q["id"]
            with st.expander(f"📝 Câu {q_idx} (Mã: {qid}) — Nhấn để làm bài và kiểm tra đáp án", expanded=(q_idx == 1)):
                st.markdown(f"**Đề bài:** {render_math_text(q['stem'])}")
                st.markdown("**Hãy chọn Đúng hoặc Sai cho từng mệnh đề dưới đây:**")

                user_choices = {}
                for stmt in q["statements"]:
                    lbl = stmt["label"]
                    col_stmt, col_choice = st.columns([3.6, 1])
                    with col_stmt:
                        st.markdown(f"**{lbl})** {render_math_text(stmt['text'])}")
                    with col_choice:
                        user_choices[lbl] = st.radio(
                            f"Chọn đáp án ý {lbl}",
                            options=["Đúng", "Sai"],
                            horizontal=True,
                            key=f"radio_{qid}_{lbl}",
                            label_visibility="collapsed",
                        )

                act_col1, act_col2 = st.columns([1, 1])
                with act_col1:
                    check_clicked = st.button(
                        f"✅ Chấm điểm & Xem giải thích bẫy (Câu {q_idx})",
                        key=f"btn_check_{qid}",
                        use_container_width=True,
                    )
                with act_col2:
                    send_ai_clicked = st.button(
                        f"🤖 Đưa câu {q_idx} sang Trợ lý AI để hỏi sâu hơn",
                        key=f"btn_ai_{qid}",
                        use_container_width=True,
                    )

                if send_ai_clicked:
                    lines = [
                        f"Hãy phân tích chuyên sâu từng mệnh đề a, b, c, d và mở rộng thêm 1 mệnh đề tương tự cho câu hỏi Đúng/Sai sau:\nĐề bài: {q['stem']}"
                    ]
                    for stmt in q["statements"]:
                        lines.append(f"{stmt['label']}) {stmt['text']}")
                    st.session_state.queued_prompt = "\n".join(lines)
                    st.info("Đã nạp câu hỏi! Hãy bấm sang mục **'Trợ lý AI'** ở thanh bên trái để xem AI phân tích.")

                if check_clicked:
                    correct_count = 0
                    st.markdown("#### 📊 Kết quả & Phân tích bẫy chi tiết:")
                    for stmt in q["statements"]:
                        lbl = stmt["label"]
                        expected_bool = stmt["is_true"]
                        expected_str = "Đúng" if expected_bool else "Sai"
                        chosen_str = user_choices[lbl]
                        is_correct = chosen_str == expected_str
                        if is_correct:
                            correct_count += 1
                            st.success(
                                f"**Ý {lbl}) Chính xác!** (Đáp án chuẩn: **{expected_str}**)\n\n"
                                f"💡 *Giải thích:* {render_math_text(stmt['explanation'])}"
                            )
                        else:
                            st.error(
                                f"**Ý {lbl}) Chưa đúng!** Bạn chọn **{chosen_str}**, nhưng đáp án chuẩn là **{expected_str}**.\n\n"
                                f"⚠️ *Phân tích bẫy:* {render_math_text(stmt['explanation'])}"
                            )

                    earned_score = calculate_gdpt2018_tf_score(correct_count)
                    st.info(
                        f"🏆 **Tổng kết Câu {q_idx}:** Bạn trả lời đúng **{correct_count}/4** mệnh đề "
                        f"$\\rightarrow$ Điểm quy đổi theo thang Bộ GD&ĐT: **{earned_score:.2f} / 1,00 điểm**."
                    )

# =========================
# 4. BÀI TẬP SƯU TẦM
# =========================
elif page == "Bài tập sưu tầm":
    st.title(f"📂 Bài tập {subject_choice} sưu tầm từ nguồn uy tín")
    st.caption("Quản lý danh mục liên kết học liệu tham khảo an toàn bản quyền.")

    top1, top2, top3 = st.columns([1, 1, 1])
    with top1:
        source_filter = st.selectbox("Nguồn", ["Tất cả", "VietJack", "Loigiaihay", "Khác"])
    with top2:
        chapter_filter = st.selectbox("Chương", ["Tất cả"] + list(CURRICULUM.keys()))
    with top3:
        keyword = st.text_input("Tìm kiếm từ khóa")

    filtered = filter_resources(
        CURRENT_CATALOG,
        chapter=chapter_filter,
        source=source_filter,
        keyword=keyword,
    )

    st.markdown(f"**Kết quả tìm thấy:** {len(filtered)} mục")
    for r in filtered:
        render_resource_card(r)

    st.markdown("---")
    st.subheader(f"➕ Thêm liên kết tài liệu {subject_choice} mới")

    with st.form("add_resource_form", clear_on_submit=True):
        colA, colB = st.columns([1.2, 1])
        with colA:
            url = st.text_input("Đường dẫn URL (Link gốc)")
            title_input = st.text_input("Tiêu đề tài liệu (để trống sẽ tự quét)")
            topic_input = st.text_input("Chủ đề con mô tả")
        with colB:
            source_input = st.selectbox("Nguồn", ["VietJack", "Loigiaihay", "Khác"])
            chapter_input = st.selectbox("Thuộc chương", list(CURRICULUM.keys()))
            type_input = st.selectbox(
                "Loại tài liệu",
                ["Lý thuyết", "Bài tập", "Lý thuyết + Bài tập", "Đề kiểm tra"],
            )
            auto_meta = st.checkbox("Tự động lấy tiêu đề từ link", value=True)

        submit = st.form_submit_button("Lưu tài liệu")
        if submit:
            if not url.strip():
                st.error("Vui lòng nhập đường dẫn URL hợp lệ.")
            else:
                final_title = title_input.strip()
                final_note = ""
                if auto_meta and not final_title:
                    meta = safe_fetch_meta(url.strip())
                    final_title = meta["title"]
                    final_note = meta["description"]
                if not final_title:
                    final_title = "Tài liệu tham khảo mới"

                new_item = {
                    "title": final_title,
                    "source": source_input,
                    "chapter": chapter_input,
                    "topic": topic_input.strip() or CURRICULUM[chapter_input]["sections"][0],
                    "type": type_input,
                    "url": url.strip(),
                    "note": final_note,
                }
                CURRENT_CATALOG.insert(0, new_item)
                st.success(f"Đã lưu thành công vào kho {subject_choice}!")
                st.rerun()

# =========================
# 5. XUẤT DỮ LIỆU
# =========================
elif page == "Xuất dữ liệu":
    st.title(f"📤 Xuất dữ liệu học liệu {subject_choice}")
    export_json = json.dumps(CURRENT_CATALOG, ensure_ascii=False, indent=2)
    file_slug = "toan10" if subject_choice == "Toán 10" else "vatly11"

    st.download_button(
        label=f"📥 Tải xuống tệp JSON ({subject_choice})",
        data=export_json,
        file_name=f"{file_slug}_resources.json",
        mime="application/json",
    )

    st.markdown("### 📋 Dữ liệu cấu trúc hiện tại")
    st.code(export_json, language="json")