import json
from pathlib import Path

from alfred.screen import capture_screen_image, cleanup_screenshot
from alfred.tooling import Tool, ToolContext, ToolResult
from alfred.vision import cleanup_camera_shot


class ImageTool(Tool):
    name = "image"

    def matches(self, context: ToolContext, text: str) -> bool:
        return context.routed_tool_name == self.name

    def handle(self, context: ToolContext, text: str) -> ToolResult:
        if context.routed_intent == "image_edit":
            return self._edit_existing_image(context, text)
        language = context.detect_language(text)
        if context.generate_image is None:
            return ToolResult(
                handled=True,
                reply_text=(
                    "Генерация изображений сейчас недоступна."
                    if language == "ru"
                    else "Image generation is unavailable right now."
                ),
            )

        prompt = self._prepare_prompt(context, text)
        print(f"[IMAGE] Optimized prompt: {prompt}")

        try:
            image_payload = context.generate_image(prompt)
        except Exception as e:
            print(f"[IMAGE] Generation failed: {e}")
            error_message = str(e).strip()
            reply_text = (
                error_message
                or (
                    "Не удалось сгенерировать изображение. Проверь настройки модели и устройства."
                    if language == "ru"
                    else "Image generation failed. Check the model and device settings."
                )
            )
            return ToolResult(handled=True, reply_text=reply_text)

        return ToolResult(
            handled=True,
            reply_text="Изображение готово." if language == "ru" else "Image generated.",
            image_payload=image_payload,
        )

    def _edit_existing_image(self, context: ToolContext, text: str) -> ToolResult:
        russian = context.detect_language(text) == "ru"
        if context.edit_image is None:
            return ToolResult(handled=True, reply_text=(
                "Редактирование изображений сейчас недоступно." if russian
                else "Image editing is unavailable right now."
            ))

        try:
            request = self._prepare_edit_request(context, text)
        except Exception as exc:
            print(f"[IMAGE] Could not prepare edit request: {exc}")
            return ToolResult(handled=True, reply_text=(
                "Уточни, какое изображение изменить и что должно получиться." if russian
                else "Please specify which image to edit and the desired result."
            ))

        prompt = str(request.get("prompt", "")).strip()
        source_kind = request.get("source_kind")
        if not prompt:
            return ToolResult(handled=True, reply_text=(
                "Каким должно стать изображение?" if russian
                else "What should the edited image look like?"
            ))

        camera_shot = None
        if source_kind == "screen":
            source_path = capture_screen_image()
            if not source_path:
                return ToolResult(handled=True, reply_text=(
                    "Не удалось выбрать изображение на экране. Попробуй снова или укажи путь к файлу."
                    if russian else "I could not capture the screen selection. Try again or provide an image path."
                ))
        elif source_kind == "camera":
            camera_shot = context.capture_camera_image() if context.capture_camera_image else None
            if camera_shot is None:
                return ToolResult(handled=True, reply_text=(
                    "Не удалось получить кадр с камеры. Проверь подключение камеры и попробуй снова."
                    if russian else "I could not capture a camera frame. Check the camera and try again."
                ))
            source_path = camera_shot.path
        elif source_kind == "file":
            source_path = str(request.get("source_path", "")).strip().strip('"')
            if not source_path or not Path(source_path).is_file():
                return ToolResult(handled=True, reply_text=(
                    "Не нашёл исходное изображение. Укажи полный путь к файлу."
                    if russian else "I could not find the source image. Please provide its full path."
                ))
        else:
            return ToolResult(handled=True, reply_text=(
                "Какое изображение изменить? Укажи путь к файлу, попроси выбрать область экрана или снять кадр с камеры."
                if russian else "Which image should I edit? Provide its path, select a screen area, or use the camera."
            ))

        try:
            payload = context.edit_image(prompt, source_path)
        except Exception as exc:
            print(f"[IMAGE] Image-to-image failed: {exc}")
            return ToolResult(handled=True, reply_text=(
                f"Не удалось изменить изображение: {exc}" if russian
                else f"Could not edit the image: {exc}"
            ))
        finally:
            if source_kind == "screen":
                cleanup_screenshot(source_path)
            elif camera_shot is not None:
                cleanup_camera_shot(camera_shot)
        return ToolResult(
            handled=True,
            reply_text="Изображение изменено." if russian else "Image edited.",
            image_payload=payload,
        )

    def _prepare_edit_request(self, context: ToolContext, text: str) -> dict:
        subject = {"recent_conversation": context.recent_history[-6:], "current_request": text}
        camera_choice = context.decider.choose(
            subject,
            "Is the user asking Alfred to use a newly captured camera frame as the source for visual image editing? Distinguish changing an image from merely describing what the camera sees.",
            {
                "camera": "Capture a fresh camera image and visually transform it according to the user's request.",
                "not_camera": "The requested image source is not a fresh camera frame.",
            },
        )
        if camera_choice == "camera":
            source_kind = "camera"
        else:
            screen_choice = context.decider.choose(
                subject,
                "Is the user asking Alfred to use an image that is visible on the computer screen as the source for the visual edit? If so, choose screen even if capture has not happened yet.",
                {
                    "screen": "The user wants to edit visual content currently visible on the screen, captured by selecting a screen region now.",
                    "not_screen": "The user does not refer to visual content on the screen as the edit source.",
                },
            )
            if screen_choice == "screen":
                source_kind = "screen"
            else:
                source_kind = context.decider.choose(
                    subject,
                    "Has the user supplied an exact local file path for the image to edit, including in a reply to a prior clarification?",
                    {
                        "file": "The conversation provides an exact local file path identifying the source image.",
                        "missing": "The conversation contains no exact local source image path.",
                    },
                )
        if source_kind == "missing":
            return {"source_kind": "missing", "source_path": "", "prompt": text}
        chat = context.ollama_structured_chat or context.ollama_chat
        response = chat([
            {
                "role": "system",
                "content": (
                    "Prepare an image-to-image request. Return only a JSON object with "
                    "source_path and prompt. "
                    "If the conversation gives an exact local image path, extract it. "
                    "Copy that path exactly, without translating or correcting it. "
                    "Otherwise use an empty source_path. "
                    "Prompt should describe the desired visual result, preserving aspects the user did not ask to change. "
                    "Do not invent details about the unseen source image."
                ),
            },
            {"role": "user", "content": json.dumps({
                "recent_conversation": context.recent_history[-6:],
                "current_request": text,
            }, ensure_ascii=False)},
        ])
        result = json.loads(response["message"]["content"])
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        result["source_kind"] = source_kind
        return result

    def _prepare_prompt(self, context: ToolContext, text: str) -> str:
        response = context.ollama_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You optimize image-generation prompts for a modern text-to-image diffusion model. "
                        "Rewrite the user's request into one concise but high-quality visual prompt. "
                        "Preserve the user's intent while improving clarity, composition, subject definition, "
                        "background coherence, lighting, materials or clothing when relevant, camera framing, "
                        "and overall visual quality. "
                        "Default to one clear main subject, clean composition, coherent scene, and high detail. "
                        "Do not add unsafe content, do not add extra subjects unless clearly implied, and do not use negative prompts. "
                        "Return only the final visual prompt."
                    ),
                },
                {"role": "user", "content": text},
            ]
        )
        return context.normalize_memory_text(response["message"]["content"])
