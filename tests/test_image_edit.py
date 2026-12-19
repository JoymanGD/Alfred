import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from alfred.router import analyze_request
from alfred.services import ModelServices
from alfred.tooling import ToolRegistry
from alfred.tools.image import ImageTool
from alfred.vision import CameraShot


class ChoiceDecider:
    def choose(self, subject, question, criteria, **kwargs):
        assert "image_edit" in criteria
        return "image_edit"


class SequenceDecider:
    def __init__(self, *answers):
        self.answers = iter(answers)

    def choose(self, subject, question, criteria, **kwargs):
        answer = next(self.answers)
        assert answer in criteria
        return answer


class SourceDecider:
    def __init__(self, source):
        self.source = source

    def choose(self, subject, question, criteria, **kwargs):
        if "not_camera" in criteria:
            return "camera" if self.source == "camera" else "not_camera"
        if "not_screen" in criteria:
            return "screen" if self.source == "screen" else "not_screen"
        assert self.source in criteria
        return self.source


class ImageEditTests(unittest.TestCase):
    def test_decider_routes_edit_to_image_tool(self):
        request = "Make the existing picture look like a watercolor painting."
        context = SimpleNamespace(decider=ChoiceDecider(), recent_history=[])
        decision = analyze_request(context, request, ToolRegistry(ImageTool()))
        self.assertEqual((decision.intent, decision.tool_name), ("image_edit", "image"))

    def test_camera_transformation_is_not_only_a_visual_question(self):
        request = "Take a camera photo and turn it into a comic."
        context = SimpleNamespace(decider=SequenceDecider("vision", "transform"), recent_history=[])
        decision = analyze_request(context, request, ToolRegistry(ImageTool()))
        self.assertEqual((decision.intent, decision.tool_name), ("image_edit", "image"))

    def test_edit_uses_original_file_and_returns_image_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            Image.new("RGB", (64, 48), "blue").save(source)
            edited = io.BytesIO(b"image data")
            calls = []
            request = "Make this picture warmer."
            context = SimpleNamespace(
                routed_intent="image_edit", detect_language=lambda text: "en",
                decider=SourceDecider("file"),
                recent_history=[],
                ollama_structured_chat=lambda messages: {
                    "message": {"content": json.dumps({
                        "source_kind": "file", "source_path": str(source),
                        "prompt": "A warmer version of the original picture",
                    })}
                },
                edit_image=lambda prompt, path: calls.append((prompt, path)) or edited,
            )
            result = ImageTool().handle(context, request)
            self.assertEqual(calls, [("A warmer version of the original picture", str(source))])
            self.assertIs(result.image_payload, edited)
            self.assertTrue(source.exists())

    def test_missing_source_requests_clarification(self):
        context = SimpleNamespace(
            routed_intent="image_edit", detect_language=lambda text: "en",
            decider=SourceDecider("missing"),
            recent_history=[],
            ollama_structured_chat=lambda messages: {
                "message": {"content": json.dumps({
                    "source_kind": "missing", "source_path": "", "prompt": "Make it warmer",
                })}
            },
            edit_image=lambda prompt, path: self.fail("Editing requires a source image"),
        )
        result = ImageTool().handle(context, "Make it warmer")
        self.assertIn("Which image", result.reply_text)
        self.assertIsNone(result.image_payload)

    def test_screen_selection_is_cleaned_up_after_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            selected = Path(directory) / "selection.png"
            Image.new("RGB", (64, 48), "blue").save(selected)
            context = SimpleNamespace(
                routed_intent="image_edit", detect_language=lambda text: "en",
                decider=SourceDecider("screen"),
                recent_history=[],
                ollama_structured_chat=lambda messages: {
                    "message": {"content": json.dumps({
                        "source_kind": "screen", "source_path": "", "prompt": "A watercolor version",
                    })}
                },
                edit_image=lambda prompt, path: io.BytesIO(b"edited"),
            )
            with patch("alfred.tools.image.capture_screen_image", return_value=str(selected)):
                result = ImageTool().handle(context, "Restyle the selected screen area")
            self.assertIsNotNone(result.image_payload)
            self.assertFalse(selected.exists())

    def test_camera_frame_is_used_and_cleaned_up_after_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = Path(directory) / "camera.jpg"
            Image.new("RGB", (64, 48), "blue").save(frame)
            context = SimpleNamespace(
                routed_intent="image_edit", detect_language=lambda text: "en",
                decider=SourceDecider("camera"), recent_history=[],
                ollama_structured_chat=lambda messages: {
                    "message": {"content": json.dumps({
                        "source_path": "", "prompt": "A watercolor version of the captured frame",
                    })}
                },
                capture_camera_image=lambda: CameraShot(str(frame), 0),
                edit_image=lambda prompt, path: io.BytesIO(b"edited"),
            )
            result = ImageTool().handle(context, "Restyle the camera image")
            self.assertIsNotNone(result.image_payload)
            self.assertFalse(frame.exists())

    def test_service_runs_img2img_without_modifying_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            Image.new("RGB", (128, 96), "blue").save(source)
            seen = []

            def fake_pipe(prompt, **kwargs):
                seen.append((prompt, kwargs))
                return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, "red")])

            service = ModelServices(SimpleNamespace(
                image_width=128, image_height=128, image_steps=8, image_guidance_scale=0.0,
            ))
            with patch.object(service, "get_image_edit_pipe", return_value=fake_pipe):
                payload = service.edit_image_payload("Make it red", str(source))
            self.assertEqual(seen[0][0], "Make it red")
            self.assertEqual(seen[0][1]["strength"], 0.6)
            self.assertEqual(Image.open(payload).getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(Image.open(source).getpixel((0, 0)), (0, 0, 255))

    def test_edit_pipeline_reuses_loaded_image_model(self):
        service = ModelServices(SimpleNamespace())
        base_pipeline = object()
        edit_pipeline = object()
        with patch.object(service, "warmup_image_pipe", return_value=base_pipeline), \
             patch("diffusers.ZImageImg2ImgPipeline.from_pipe", return_value=edit_pipeline) as factory:
            self.assertIs(service.get_image_edit_pipe(), edit_pipeline)
            self.assertIs(service.get_image_edit_pipe(), edit_pipeline)
        factory.assert_called_once_with(base_pipeline)


if __name__ == "__main__":
    unittest.main()
