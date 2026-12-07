IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image",
    "gemini-nano-banana-2.1",
]


def run_text_analysis(
    selected_option: str,
    image: Image.Image,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str, str | None]:
    """Возвращает (текст_ответа, реально_использованная_модель, причина_переключения_если_было)."""
    client = get_client()
    candidates = MODEL_OPTIONS.get(
        selected_option,
        ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    )
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.4,
    )
    last_err: Exception | None = None
    fallback_reason: str | None = None

    for idx, model_name in enumerate(candidates):
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[image, user_prompt],
                    config=config,
                )
                if resp.text and resp.text.strip():
                    if idx > 0 and last_err is not None:
                        fallback_reason = str(last_err)[:180]
                    return resp.text.strip(), model_name, fallback_reason
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("503", "429", "unavailable", "resource_exhausted", "overloaded")) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break

    raise RuntimeError(f"Ошибка при обращении к Gemini ({selected_option}): {last_err}")


def generate_after_image(original_image: Image.Image, prompt_en: str) -> tuple[Image.Image | None, str | None]:
    """
    Генерирует фото 'После' на основе исходного фото и промпта.
    Возвращает (картинка_или_None, текст_ошибки_если_не_удалось).
    """
    client = get_client()
    edit_instruction = (
        f"Edit this courtyard/street photo to show the renovated result ('After'). "
        f"Keep the main building geometry and layout where possible, and apply this concept: {prompt_en}"
    )
    last_error: str | None = None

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
                        return Image.open(BytesIO(inline.data)), None
            last_error = f"{img_model}: модель не вернула блок изображения"
        except Exception as e:
            last_error = f"{img_model}: {str(e)[:200]}"
            continue

    return None, last_error
