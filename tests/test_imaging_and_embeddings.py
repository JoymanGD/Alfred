import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from alfred.embeddings import OllamaEmbedder, VectorIndex
from alfred.imaging import FluxKleinBackend, ImageService, create_image_service, fit_size


class Backend:
    def __init__(self, name, error=None):
        self.name, self.error, self.required_mb, self.unloaded = name, error, 5000, 0

    def generate(self, prompt):
        if self.error:
            raise RuntimeError(self.error)
        return Image.new("RGB", (16, 16), "red")

    def edit(self, prompt, source_paths):
        return self.generate(prompt)

    def unload(self):
        self.unloaded += 1


class Resources:
    def __init__(self):
        self.jobs = []

    @contextmanager
    def exclusive(self, job, required_mb):
        self.jobs.append((job, required_mb))
        yield


class ImageServiceTests(unittest.TestCase):
    def test_failed_model_is_unloaded_and_the_next_one_is_used(self):
        broken, working, resources = Backend("flux", "out of memory"), Backend("zimage"), Resources()
        payload = ImageService([broken, working], resources, idle_unload_seconds=0).generate("a fox")
        self.assertEqual(Image.open(payload).size, (16, 16))
        self.assertEqual(payload.name, "generated.png")
        self.assertEqual(broken.unloaded, 1)
        self.assertEqual([job for job, _ in resources.jobs],
                         ["image generation with flux", "image generation with zimage"])

    def test_error_is_reported_when_every_model_fails(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            ImageService([Backend("flux", "out of memory")], idle_unload_seconds=0).generate("a fox")

    def test_edited_image_keeps_its_own_name(self):
        payload = ImageService([Backend("flux")], idle_unload_seconds=0).edit("warmer", "source.png")
        self.assertEqual(payload.name, "edited.png")

    def test_backend_choice(self):
        config = SimpleNamespace(
            image_backend="auto", flux_model_id="m", flux_width=1024, flux_height=1024, flux_steps=4,
            flux_guidance_scale=1.0, flux_offload="model", flux_required_mb=10500, image_idle_unload_seconds=0)
        self.assertEqual([item.name for item in create_image_service(config, None).backends], ["flux2-klein", "z-image"])
        config.image_backend = "zimage"
        self.assertEqual([item.name for item in create_image_service(config, None).backends], ["z-image"])
        config.image_backend = "dalle"
        with self.assertRaisesRegex(ValueError, "ALFRED_IMAGE_BACKEND"):
            create_image_service(config, None)


class FluxTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def pipe(**kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]))])

        self.backend = FluxKleinBackend("m", width=1024, height=1024)
        self.backend._pipe = pipe

    def test_text_to_image_uses_the_distilled_settings(self):
        self.backend.generate("a fox")
        self.assertEqual((self.calls[0]["num_inference_steps"], self.calls[0]["guidance_scale"]), (4, 1.0))
        self.assertNotIn("image", self.calls[0])

    def test_edit_accepts_several_references_and_keeps_the_proportions(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, size in enumerate(((1600, 900), (300, 300))):
                paths.append(str(Path(directory) / f"{index}.png"))
                Image.new("RGB", size, "blue").save(paths[-1])
            self.backend.edit("combine them", paths)
        call = self.calls[0]
        self.assertEqual(len(call["image"]), 2)
        self.assertEqual((call["width"], call["height"]), (1024, 576))

    def test_sizes_fit_the_model(self):
        self.assertEqual(fit_size((4000, 3000), (1024, 1024)), (1024, 768))
        self.assertEqual(fit_size((10, 10), (1024, 1024)), (64, 64))


class FakeOllama:
    def __init__(self):
        self.inputs = []

    def embed(self, model, input):
        self.inputs.append((model, list(input)))
        return {"embeddings": [[text.count("tea") + 0.1, text.count("car") + 0.1] for text in input]}


class EmbeddingTests(unittest.TestCase):
    def test_only_the_query_gets_an_instruction(self):
        client = FakeOllama()
        embedder = OllamaEmbedder(client=client)
        embedder.embed_documents(["tea"])
        vector = embedder.embed_query("tea")
        self.assertEqual(client.inputs[0][1], ["tea"])
        self.assertRegex(client.inputs[1][1][0], r"^Instruct: .+\nQuery:tea$")
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1, places=5)

    def test_index_is_rebuilt_for_another_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path, client = Path(directory) / "index.json", FakeOllama()
            index = VectorIndex(path, OllamaEmbedder("old-model", client=client))
            index.add(["green tea", "red car", "green tea"])
            self.assertEqual(len(index), 2)
            self.assertEqual(index.search("a car", 1)[0][0], "red car")

            client.inputs.clear()
            self.assertEqual(len(VectorIndex(path, OllamaEmbedder("old-model", client=client))), 2)
            self.assertEqual(client.inputs, [])
            VectorIndex(path, OllamaEmbedder("new-model", client=client))
            self.assertEqual(client.inputs, [("new-model", ["green tea", "red car"])])
            self.assertIn("new-model", json.loads(path.read_text(encoding="utf-8"))["fingerprint"])


if __name__ == "__main__":
    unittest.main()
