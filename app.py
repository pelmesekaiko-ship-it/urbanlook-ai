import json
import time
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

st.set_page_config(
    page_title="UrbanLook AI — Благоустройство по фото",
    page_icon="🏙️",
    layout="wide",
)

TEXT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]

DEFAULT_CATALOG = [
    {"code": "SUR-01", "name": "Тротуарная плитка", "unit": "м²", "price_kzt": 8500, "desc": "Мощение пешеходных дорожек и площадок"},
    {"code": "SUR-02", "name": "Резиновое покрытие", "unit": "м²", "price_kzt": 11000, "desc": "Безопасное покрытие для детских и спортзон"},
    {"code": "MAF-01", "name": "Парковая скамья", "unit": "шт", "price_kzt": 85000, "desc": "Скамья для зоны отдыха"},
    {"code": "MAF-02", "name": "Уличная урна", "unit": "шт", "price_kzt": 32000, "desc": "Урна вдоль дорожек и зон отдыха"},
    {"code": "MAF-03", "name": "Уличный фонарь LED", "unit": "шт", "price_kzt": 145000, "desc": "Освещение проходов и двора"},
    {"code": "MAF-04", "name": "Детский игровой комплекс", "unit": "шт", "price_kzt": 1250000, "desc": "Игровой элемент для детей"},
    {"code": "PLT-02", "name": "Кустарники (спирея/кизильник)", "unit": "шт", "price_kzt": 4500, "desc": "Морозостойкое озеленение и живая изгородь для РК"},
]


def load_maf_catalog() -> list[dict]:
    catalog_path = Path(__file__).resolve().parent / "maf_catalog_kz.json"
    if catalog_path.exists():
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return data
            if isinstance(data, dict):
                for key in ("items", "elements", "catalog", "maf"):
                    if isinstance(data.get(key), list) and data[key]:
                        return data[key]
        except Exception:
            pass
    return DEFAULT_CATALOG


def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
        if "GOOGLE_API_KEY" in st.secrets and st.secrets["GOOGLE_API_KEY"]:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def get_client() -> genai.Client:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("Не найден API-ключ GEMINI_API_KEY в Secrets приложения.")
    return genai.Client(api_key=api_key)


def build_system_prompt() -> str:
    return (
        "Ты — ведущий архитектор-урбанист и специалист по благоустройству территорий в Казахстане. "
        "Твоя задача — провести глубокий, подробный и профессиональный анализ фотографии двора, улицы или общественного "
        "пространства и предложить реалистичную концепцию благоустройства.\n"
        "Правила работы:\n"
        "1. Подробно опиши всё, что видишь на фото: тип застройки, состояние покрытия/грунта, мусор, лужи, стихийную парковку, существующие деревья, освещение и транзиты.\n"
        "2. Учитывай выбранный тип объекта, климатическую зону Казахстана, уровень бюджета и пожелания пользователя.\n"
        "3. Используй только переданный список элементов из базы знаний МАФ, покрытий и озеленения.\n"
        "4. Рядом с кодами МАФ кратко поясняй понятными словами, что это за элемент.\n"
        "5. Пиши развёрнуто, аргументированно и структурно на русском языке."
    )


def build_user_prompt(
    object_type: str,
    climate_zone: str,
    budget_level: str,
    wishes: str,
    catalog: list[dict],
) -> str:
    catalog_str = json.dumps(catalog, ensure_ascii=False, indent=2)
    wishes_clean = wishes.strip() or "Сделать аккуратное и безопасное благоустройство с сохранением геометрии зданий."
    return (
        f"Параметры объекта:\n"
        f"- Тип объекта: {object_type}\n"
        f"- Климатическая зона / регион: {climate_zone}\n"
        f"- Уровень бюджета: {budget_level}\n"
        f"- Пожелания пользователя: {wishes_clean}\n\n"
        f"База знаний МАФ, покрытий и растений (в тенге):\n{catalog_str}\n\n"
        "Сформируй развёрнутый и подробный ответ ровно по 4 разделам:\n\n"
        "### 1. АУДИТ ТЕКУЩЕГО СОСТОЯНИЯ\n"
        "Подробно разбери 4–5 конкретных проблем участка по фото (покрытие и водоотвод, санитарное состояние, хаотичная парковка, дефицит освещения и зон отдыха, состояние озеленения). По каждому пункту напиши 2–3 предложения.\n\n"
        "### 2. КОНЦЕПЦИЯ БЛАГОУСТРОЙСТВА И ЗОНИРОВАНИЕ\n"
        "Подробно опиши планировочные решения: разделение пешеходных и транспортных потоков, организацию рельефа и водоотвода, тихую зону отдыха, детскую/спортивную зону и подбор морозостойких растений под климат выбранного региона РК.\n\n"
        "### 3. РЕКОМЕНДУЕМЫЙ ПЕРЕЧЕНЬ ЭЛЕМЕНТОВ И СМЕТА\n"
        "Сделай Markdown-таблицу с колонками: Элемент и код МАФ | Пояснение | Кол-во | Цена за ед. (тг) | Сумма (тг). После таблицы обязательно выведи строку с **ИТОГОВОЙ ОРИЕНТИРОВОЧНОЙ СУММОЙ** в тенге.\n\n"
        "### 4. ПРОМПТ ДЛЯ ВИЗУАЛИЗАЦИИ «ПОСЛЕ»\n"
        "Напиши детальный промпт на английском языке в кавычках с сохранением исходной геометрии зданий и окружения с фото."
    )


def run_text_analysis(
    image: Image.Image,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str]:
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.45,
        max_output_tokens=4096,
    )
    last_err: Exception | None = None

    for model_name in TEXT_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[image, user_prompt],
                    config=config,
                )
                text_out = getattr(resp, "text", None)
                if text_out and text_out.strip():
                    return text_out.strip(), model_name
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("503", "429", "unavailable", "resource_exhausted", "overloaded")) and attempt < 1:
                    time.sleep(1.5)
                    continue
                break

    raise RuntimeError(f"Ошибка при обращении к моделям Gemini: {last_err}")


with st.sidebar:
    st.header("Настройки ИИ")
    if get_api_key():
        st.success("API-ключ подключён")
    else:
        st.error("API-ключ не найден в Secrets")

    st.text_input("Основная модель", value=TEXT_MODELS[0], disabled=True)

st.title("UrbanLook AI — Концепция благоустройства по фото")
st.caption("МАФ — малые архитектурные формы (скамьи, урны, фонари, детские комплексы, покрытия и озеленение).")

catalog = load_maf_catalog()

col_left, col_right = st.columns([1, 1])

with col_left:
    uploaded_file = st.file_uploader("Загрузите фото двора или улицы", type=["jpg", "jpeg", "png", "webp"])
    object_type = st.selectbox(
        "Тип объекта",
        ["Двор многоэтажного дома", "Пешеходная улица / бульвар", "Сквер / общественное пространство"],
    )
    climate_zone = st.selectbox(
        "Климатическая зона / регион",
        [
            "Алматы и юг РК (мягкая зима, жаркое лето)",
            "Астана и север/центр РК (холодная зима, ветра)",
            "Запад и восток РК",
        ],
    )
    budget_level = st.selectbox(
        "Уровень бюджета",
        ["Эконом (базовое обновление)", "Стандарт (оптимальный баланс)", "Комфорт (расширенное благоустройство)"],
    )
    wishes = st.text_area(
        "Пожелания к проекту",
        value="Убери грязь и лужи, сделай аккуратные дорожки, освещение, скамейки, озеленение и нормальную зону для отдыха и машин, сохранив дома на фото.",
        height=100,
    )
    run_btn = st.button("Проанализировать фото и создать концепцию", type="primary", use_container_width=True)

with col_right:
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert("RGB")
        st.image(input_image, caption="Исходное фото объекта («До»)", use_container_width=True)
    else:
        input_image = None
        st.info("Загрузите фото двора или улицы слева, чтобы начать анализ.")

if run_btn:
    if input_image is None:
        st.warning("Сначала загрузите фотографию двора или улицы.")
    else:
        sys_prompt = build_system_prompt()
        usr_prompt = build_user_prompt(object_type, climate_zone, budget_level, wishes, catalog)

        try:
            with st.spinner("Анализируем фото и формируем концепцию..."):
                result_text, used_model = run_text_analysis(input_image, sys_prompt, usr_prompt)

            st.session_state["urbanlook_text_result"] = {
                "result_text": result_text,
                "used_model": used_model,
            }
        except Exception as err:
            st.error(f"Произошла ошибка: {err}")

res = st.session_state.get("urbanlook_text_result")
if isinstance(res, dict) and "result_text" in res and input_image is not None:
    st.divider()
    st.caption(f"Модель: `{res['used_model']}`")
    st.markdown(res["result_text"])

    st.download_button(
        label="Скачать концепцию (.txt)",
        data=res["result_text"] + "\n",
        file_name="urbanlook_concept.txt",
        mime="text/plain",
        type="primary",
    )
