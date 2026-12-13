import json
import re
import time
import urllib.parse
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

TEXT_MODEL = "gemini-3.5-flash-lite"

IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image-preview",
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
    image: Image.Image,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str]:
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.4,
    )
    last_err: Exception | None = None

    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=TEXT_MODEL,
                contents=[image, user_prompt],
                config=config,
            )
            text_out = getattr(resp, "text", None)
            if text_out and text_out.strip():
                return text_out.strip(), TEXT_MODEL
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(k in msg for k in ("503", "429", "unavailable", "resource_exhausted", "overloaded")) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            break

    raise RuntimeError(f"Ошибка при обращении к {TEXT_MODEL}: {last_err}")


def extract_after_prompt(analysis_text: str, fallback_context: str) -> str:
    match = re.search(r"4\.\s*ПРОМПТ[\s\S]*?[\"“](.+?)[\"”]", analysis_text, re.IGNORECASE)
    if match and match.group(1).strip():
        return match.group(1).strip()

    match_block = re.search(r"4\.\s*ПРОМПТ[\s\S]*?\n([\s\S]+)", analysis_text, re.IGNORECASE)
    if match_block:
        cleaned = match_block.group(1).strip().strip('"“”')
        if len(cleaned) > 25:
            return cleaned[:900]

    return (
        f"Photorealistic architectural visualization of a renovated courtyard in Kazakhstan "
        f"({fallback_context}). Clean paving paths, neat green shrubs and trees, benches, "
        f"trash bins, LED lighting, keeping the existing buildings and geometry from the original photo."
    )


def try_gemini_image(original_image: Image.Image, prompt_en: str) -> tuple[bytes | None, str]:
    client = get_client()
    edit_instruction = (
        f"Edit this courtyard/street photo to show the renovated result ('After'). "
        f"Keep the main building geometry and layout where possible, and apply this concept: {prompt_en}"
    )
    errors = []

    # 1. Пробуем редактирование фото через Gemini Image
    for img_model in IMAGE_MODELS:
        try:
            resp = client.models.generate_content(
                model=img_model,
                contents=[original_image, edit_instruction],
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                ),
            )
            candidates = getattr(resp, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        return inline.data, f"Gemini ({img_model})"
        except Exception as e:
            errors.append(f"{img_model}: {str(e)[:120]}")

    # 2. Пробуем Imagen 3 (генерация по тексту через Google API)
    try:
        res_im = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=prompt_en[:800],
            config=types.GenerateImagesConfig(
                number_of_images=1,
                output_mime_type="image/jpeg",
            ),
        )
        if res_im.generated_images:
            return res_im.generated_images[0].image.image_bytes, "Google Imagen 3"
    except Exception as e:
        errors.append(f"imagen-3: {str(e)[:120]}")

    return None, " | ".join(errors)


def build_browser_image_url(prompt_en: str) -> str:
    clean_prompt = re.sub(r"[^a-zA-Z0-9,\.\-\s]", "", prompt_en)[:350]
    encoded = urllib.parse.quote(clean_prompt)
    return f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=640&nologo=true&model=flux"


with st.sidebar:
    st.header("Настройки ИИ")
    if get_api_key():
        st.success("API-ключ подключён")
    else:
        st.error("API-ключ не найден в Secrets")

    st.text_input("Модель Gemini", value=TEXT_MODEL, disabled=True)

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
                result_text, used_model = run_text_analysis(input_image, sys_prompt, usr_prompt)

            after_prompt = extract_after_prompt(result_text, context_str)

            with st.spinner("Генерируем визуальный эскиз «После»..."):
                after_img_bytes, img_info = try_gemini_image(input_image, after_prompt)

            st.session_state["urbanlook_result"] = {
                "result_text": result_text,
                "used_model": used_model,
                "after_prompt": after_prompt,
                "after_img_bytes": after_img_bytes,
                "img_info": img_info,
                "browser_url": build_browser_image_url(after_prompt),
            }
        except Exception as err:
            st.error(f"Произошла ошибка: {err}")

if "urbanlook_result" in st.session_state and input_image is not None:
    res = st.session_state["urbanlook_result"]

    st.divider()
    st.caption(f"Анализ: `{res['used_model']}`")
    st.markdown(res["result_text"])

    st.subheader("Визуализация: До / После")
    c1, c2 = st.columns(2)
    with c1:
        st.image(input_image, caption="До благоустройства", use_container_width=True)
    with c2:
        if res["after_img_bytes"] is not None:
            st.image(res["after_img_bytes"], caption=f"После благоустройства ({res['img_info']})", use_container_width=True)
            st.download_button(
                label="Скачать картинку «После» (.png)",
                data=res["after_img_bytes"],
                file_name="urbanlook_after.png",
                mime="image/png",
            )
        else:
            # Браузер сам загружает картинку напрямую по URL (минуя блокировки сервера Streamlit)
            st.image(res["browser_url"], caption="После благоустройства (концепт-эскиз ИИ)", use_container_width=True)
            st.markdown(f"[Открыть эскиз в полном размере в новой вкладке]({res['browser_url']})")
            with st.expander("Почему не сработала генерация через ключ Google (техническая деталь)"):
                st.code(res["img_info"])

    st.download_button(
        label="Скачать концепцию (.txt)",
        data=f"{res['result_text']}\n\n---\nPrompt для генерации 'После':\n{res['after_prompt']}\n",
        file_name="urbanlook_concept.txt",
        mime="text/plain",
        type="primary",
    )
