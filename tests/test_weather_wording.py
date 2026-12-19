import json
import unittest
from types import SimpleNamespace

from alfred.tools.web import WebTool, describe_weather


class WeatherWordingTests(unittest.TestCase):
    def test_russian_forecast_has_no_english_words_or_iso_dates(self):
        noon = {"weatherCode": "248", "weatherDesc": [{"value": "Fog"}], "humidity": "99", "windspeedKmph": "9"}
        day = {"date": "2026-12-20", "maxtempC": "3", "mintempC": "-2", "avgtempC": "1", "hourly": [noon]}
        context = SimpleNamespace(fetch_url=lambda url: json.dumps({"weather": [day, day, day]}))
        report = WebTool(None)._get_weather_report(context, "Таллин", "ru", 1)
        self.assertIn("Таллин, завтра: туман, температура от минус 2 до 3", report)
        self.assertNotIn("2026", report)
        self.assertNotIn("Fog", report)

    def test_unknown_code_keeps_the_original_description(self):
        entry = {"weatherCode": "999", "weatherDesc": [{"value": "Sandstorm "}]}
        self.assertEqual(describe_weather(entry, "ru"), "Sandstorm")
        self.assertEqual(describe_weather({**entry, "weatherCode": "113"}, "en"), "Sandstorm")


if __name__ == "__main__":
    unittest.main()
