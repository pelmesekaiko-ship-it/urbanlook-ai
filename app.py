import json
import os
from pathlib import Path
from google import genai
from google.genai import types
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="UrbanLook AI",
    page_icon="🏙️",
    layout="wide",
)

CATALOG_PATH = Path(__file__).parent / "maf_catalog_kz.json"
FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]


@st.cache_data
def load_catalog() -> dict:
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


SYSTEM_PROMPT = """Ты — опытный архитектор-урбанист и специалист по благоустройству территорий в Казахстане.
Твоя задача — проанализировать фотографию текущего состояния двора, улицы или общественного пространства и предложить реалистичную концепцию благоустройства.

Правила работы:
1. Опирайся на видимые детали фотографии (покрытие, озеленение, парковку, освещение, проходы, соседние здания).
2. Учитывай выбранный тип объекта, климатическую зону Казахстана, уровень бюджета и пожелания пользователя.
3. Используй только переданный список элементов из базы знаний МАФ, покрытий и озеленения.
4. Пиши чётко, структурированно и по делу на русском языке."""


def build_user_prompt(
    object_type: str,
    climate_zone: str,
    budget_level: str,
    user_wishes: str,
    catalog: dict,
) -> str:
    wishes_clean = (
        user_wishes.strip()
        if user_wishes.strip()
        else "Улучшить комфорт, озеленение и безопасность"
    )
    catalog_text = json.dumps(catalog, ensure_ascii=False, indent=2)
    return f"""Проанализируй загруженное фото объекта благоустройства.

Параметры проекта:
- Тип объекта: {object_type}
- Климатическая зона / регион: {climate_zone}
- Уровень бюджета: {budget_level}
- Пожелания пользователя: {wishes_clean}

База знаний (МАФ, покрытия, растения с ориентировочными ценами в тенге):
{catalog_text}

Сформируй ответ строго по следующим разделам:
1. АУДИТ ТЕКУЩЕГО СОСТОЯНИЯ (3–4 конкретные проблемы на фото: покрытие, озеленение, освещение, парковка, безопасность/доступность).
2. КОНЦЕПЦИЯ БЛАГОУСТРОЙСТВА И ЗОНИРОВАНИЕ (как изменить пространство, какие зоны выделить, как учесть климат и бюджет).
3. РЕКОМЕНДУЕМЫЙ ПЕРЕЧЕНЬ ЭЛЕМЕНТОВ И ОРИЕНТИРОВОЧНАЯ СМЕТА (выбери 5–7 подходящих позиций из базы знаний, укажи количество, цену за единицу и примерную сумму в тенге, а также итоговую сумму).
4. ПРОМПТ ДЛЯ ВИЗУАЛИЗАЦИИ «ПОСЛЕ» (описание обновлённого пространства на английском языке с сохранением геометрии зданий и дорог с исходного фото)."""


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    return os.environ.get("GEMINI_API_KEY")


@st.cache_data(ttl=600, show_spinner=False)
def get_available_models(api_key: str) -> list[str]:
    if not api_key:
        return FALLBACK_MODELS

    found: list[str] = []
    try:
        client = genai.Client(api_key=api_key)
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short_name = name.removeprefix("models/")
            if not short_name.startswith("gemini"):
                continue
            if any(bad in short_name for bad in ("embedding", "imagen", "veo", "aqa")):
                continue
            supported = getattr(m, "supported_actions", None) or getattr(
                m, "supported_generation_methods", None
            )
            if supported and "generateContent" not in supported:
                continue
            if short_name not in found:
                found.append(short_name)
    except Exception:
        return FALLBACK_MODELS

    if not found:
        return FALLBACK_MODELS

    # Ставим 3.8-flash и flash-модели выше, если они есть в списке
    prioritized = [m for m in found if "3.8" in m or "flash" in m]
    others = [m for m in found if m not in prioritized]
    return prioritized + others


def generate_across_models(
    client: genai.Client,
    model_options: list[str],
    selected_model: str,
    image: Image.Image,
    prompt_text: str,
):
    ordered_models = [selected_model] + [
        m for m in model_options if m != selected_model
    ]
    last_error = None

    for model_id in ordered_models:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=[image, prompt_text],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.4,
                ),
            )
            text = getattr(resp, "text", None)
            if text:
                return text, model_id
            last_error = RuntimeError("Модель вернула пустой ответ.")
        except Exception as err:
            last_error = err
            err_msg = str(err)
            # Если модель не найдена (404) или сервер перегружен (503/429) — пробуем следующую из списка
            if any(
                code in err_msg
                for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
            ):
                continue
            raise

    raise last_error if last_error else RuntimeError("Не удалось получить ответ от Gemini.")


def main():
    st.title("🏙️ UrbanLook AI")
    st.caption(
        "Генератор концепций благоустройства дворов и улиц по фото — "
        "аудит проблемных зон, зонирование и подбор МАФ под климат и бюджет"
    )

    api_key = get_api_key()
    with st.sidebar:
        st.header("Настройки ИИ")
        if not api_key:
            manual_key = st.text_input(
                "Введите Gemini API Key",
                type="password",
                help="Ключ можно получить в Google AI Studio",
            )
            if manual_key:
                api_key = manual_key.strip()
        else:
            st.success("API-ключ подключён")

        model_options = get_available_models(api_key or "")
        model_name = st.selectbox(
            "Модель Gemini",
            model_options,
            index=0,
        )

    catalog = load_catalog()

    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        st.subheader("1. Исходные данные")
        uploaded_file = st.file_uploader(
            "Загрузите фото двора или улицы",
            type=["jpg", "jpeg", "png", "webp"],
        )

        object_type = st.selectbox(
            "Тип объекта",
            [
                "Двор многоэтажного дома",
                "Пешеходная улица / бульвар",
                "Сквер / зона отдыха",
                "Придомовая территория / ОСИ",
            ],
        )

        climate_zone = st.selectbox(
            "Климатическая зона / регион",
            [
                "Алматы и юг РК (мягкая зима, жаркое лето)",
                "Астана и север РК (морозная зима, сильный ветер)",
                "Запад / центр РК (засушливый климат)",
            ],
        )

        budget_level = st.selectbox(
            "Уровень бюджета",
            [
                "Эконом (базовое обновление)",
                "Стандарт (оптимальный баланс)",
                "Комфорт (расширенное благоустройство)",
            ],
        )

        user_wishes = st.text_area(
            "Пожелания к проекту",
            placeholder="Например: добавить детскую площадку, теневую зону со скамейками, освещение и разделить парковку",
            height=90,
        )

        run_btn = st.button(
            "Проанализировать фото и создать концепцию",
            type="primary",
            use_container_width=True,
        )

    with col_right:
        st.subheader("2. Фото и концепция благоустройства")
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(
                image,
                caption="Исходное фото объекта («До»)",
                use_container_width=True,
            )
        else:
            image = None
            st.info(
                "Загрузите фотографию двора или улицы слева, чтобы начать работу."
            )

        if run_btn:
            if not api_key:
                st.error(
                    "Укажите GEMINI_API_KEY в боковой панели или в настройках окружения."
                )
                return
            if image is None:
                st.warning("Сначала загрузите фотографию объекта.")
                return

            with st.spinner("ИИ анализирует фото и формирует концепцию..."):
                try:
                    client = genai.Client(api_key=api_key)
                    prompt_text = build_user_prompt(
                        object_type=object_type,
                        climate_zone=climate_zone,
                        budget_level=budget_level,
                        user_wishes=user_wishes,
                        catalog=catalog,
                    )
                    result_text, used_model = generate_across_models(
                        client=client,
                        model_options=model_options,
                        selected_model=model_name,
                        image=image,
                        prompt_text=prompt_text,
                    )
                    st.caption(f"Сформировано моделью: `{used_model}`")
                    st.markdown("### Результат анализа и концепция")
                    st.markdown(result_text)

                    st.download_button(
                        label="Скачать концепцию (.txt)",
                        data=result_text,
                        file_name="urbanlook_concept.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Ошибка при обращении к ИИ: {e}")


if __name__ == "__main__":
    main()
