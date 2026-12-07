import json
import re
import time
from io import BytesIO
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

# Только 2 версии Gemini в селекторе + запасные имена при сбоях/перегрузке
MODEL_OPTIONS: dict[str, list[str]] = {
    "gemini-2.5-flash": ["gemini-2.5-flash", "gemini-2.0-flash"],
    "gemini-2.5-pro": ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash"],
}

IMAGE_MODELS = [
    "imagen-3.0-generate-002",
    "gemini-2.5-flash-image",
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
    catalog_path = Path(__file__).parent / "maf_catalog_kz.json"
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


def get_client() -> genai.Client:
    api_key = (
        st.secrets.get("GEMINI_API_KEY")
        or st.secrets.get("GOOGLE_API_KEY")
        or ""
    )
    if not api_key:
        raise RuntimeError("Не найден API-ключ GEMINI_API_KEY в Secrets приложения.")
    return genai.Client(api_key=api_key)


def build_system_prompt() -> str:
    return (
        "Ты — опытный архитектор-урбанист и специалист по благоустройству территорий в Казахстане. "
        "Твоя задача — проанализировать фотографию текущего состояния двора, улицы или общественного "
        "пространства и предложить реалистичную концепцию благоустройства.\n"
        "Правила работы:\n"
        "1. Опирайся на видимые детали фотографии (покрытие, озеленение, парковку, освещение, проходы, соседние здания).\n"
        "2. Учитывай выбранный тип объекта, климатическую зону Казахстана, уровень бюджета и пожелания пользователя.\n"
        "3. Используй только переданный список элементов из базы знаний МАФ, покрытий и озеленения.\n"
        "4. Рядом с кодами МАФ кратко поясняй понятными словами, что это за элемент (например: скамьи, урны, фонари, детские комплексы).\n"
        "5. Пиши чётко, структурированно и по делу на русском языке."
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
        "Сформируй ответ ровно по 4 разделам:\n"
        "1. АУДИТ ТЕКУЩЕГО СОСТОЯНИЯ\n"
        "2. КОНЦЕПЦИЯ БЛАГОУСТРОЙСТВА И ЗОНИРОВАНИЕ\n"
        "3. РЕКОМЕНДУЕМЫЙ ПЕРЕЧЕНЬ ЭЛЕМЕНТОВ И СМЕТА (в тенге, с таблицей и ориентировочной общей суммой)\n"
        "4. ПРОМПТ ДЛЯ ВИЗУАЛИЗАЦИИ «ПОСЛЕ» (детальный промпт на английском языке в кавычках с сохранением исходной геометрии зданий и окружения с фото)"
    )


def run_text_analysis(
    selected_option: str,
    image: Image.Image,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str]:
    client = get_client()
    candidates = MODEL_OPTIONS.get(selected_option, ["gemini-2.5-flash", "gemini-2.0-flash"])
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.4,
    )
    last_err: Exception | None = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[image, user_prompt],
                    config=config,
                )
                if resp.text and resp.text.strip():
                    return resp.text.strip(), model_name
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("503", "429", "unavailable", "resource_exhausted", "overloaded")) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break

    raise RuntimeError(f"Ошибка при обращении к Gemini ({selected_option}): {last_err}")


def extract_after_prompt(analysis_text: str, fallback_context: str) -> str:
    match = re.search(r"4\.\s*ПРОМПТ[\s\S]*?[\"“](.+?)[\"”]", analysis_text, re.IGNORECASE)
    if match and match.group(1).strip():
        return match.group(1).strip()

    match_block = re.search(r"4\.\s*ПРОМПТ[\s\S]*?\n([\s\S]+)", analysis_text, re.IGNORECASE)
    if match_block:
        cleaned = match_block.group(1).strip().strip('"“”')
        if len(cleaned) > 25:
            return cleaned[:1200]

    return (
        f"Photorealistic architectural visualization of a renovated courtyard in Kazakhstan "
        f"({fallback_context}). Clean paving paths, neat green shrubs and trees, benches, "
        f"trash bins, LED lighting, keeping the existing buildings and geometry from the original photo."
    )


def generate_after_image(prompt_en: str) -> Image.Image | None:
    client = get_client()
    for img_model in IMAGE_MODELS:
        try:
            if "imagen" in img_model:
                result = client.models.generate_images(
                    model=img_model,
                    prompt=prompt_en,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        output_mime_type="image/jpeg",
                        aspect_ratio="16:9",
                    ),
                )
                if result.generated_images:
                    img_bytes = result.generated_images[0].image.image_bytes
                    return Image.open(BytesIO(img_bytes))
            else:
                resp = client.models.generate_content(
                    model=img_model,
                    contents=prompt_en,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                for part in resp.candidates[0].content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        return Image.open(BytesIO(part.inline_data.data))
        except Exception:
            continue
    return None


# Боковая панель: 2 версии Gemini
with st.sidebar:
    st.header("Настройки ИИ")
    try:
        _ = get_client()
        st.success("API-ключ подключён")
    except Exception as err:
        st.error(str(err))

    selected_model = st.selectbox(
        "Модель Gemini",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )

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
        context_str = f"{object_type}, {climate_zone}, {budget_level}"

        try:
            with st.spinner("Анализируем фото и формируем концепцию..."):
                result_text, used_model = run_text_analysis(
                    selected_model, input_image, sys_prompt, usr_prompt
                )

            st.divider()
            st.caption(f"Выбрано: `{selected_model}` • Использовано: `{used_model}`")
            st.markdown(result_text)

            after_prompt = extract_after_prompt(result_text, context_str)

            st.subheader("Визуализация: До / После")
            with st.spinner("Генерируем изображение «После»..."):
                after_img = generate_after_image(after_prompt)

            c1, c2 = st.columns(2)
            with c1:
                st.image(input_image, caption="До благоустройства", use_container_width=True)
            with c2:
                if after_img is not None:
                    st.image(after_img, caption="После благоустройства (концепция ИИ)", use_container_width=True)
                else:
                    st.info("Прямая генерация картинки сейчас недоступна по квоте API — используйте готовый промпт ниже:")
                    st.code(after_prompt, language="text")

            st.download_button(
                label="Скачать концепцию (.txt)",
                data=f"{result_text}\n\n---\nPrompt для генерации 'После':\n{after_prompt}\n",
                file_name="urbanlook_concept.txt",
                mime="text/plain",
                type="primary",
            )
        except Exception as err:
            st.error(f"Произошла ошибка: {err}")
