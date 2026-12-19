"""Decide whether microphone speech should become an Alfred request."""

import re
import unicodedata
from difflib import SequenceMatcher

from alfred.action_catalog import category_criteria


def _resembles_recent_reply(speech: str, reply: str) -> bool:
    """Match microphone playback to spoken text without classifying user intent."""
    def words(value: str) -> list[str]:
        return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())

    candidate = words(speech)
    reference = words(reply)
    if len(candidate) < 2 or not reference:
        return False
    phrase = " ".join(candidate)
    width = min(len(candidate), len(reference))
    return any(
        SequenceMatcher(None, phrase, " ".join(reference[start:start + width])).ratio() >= 0.88
        for start in range(max(1, len(reference) - width + 1))
    )


class VoiceAddressGate:
    def __init__(self, decider, conversation_memory, capability_provider=category_criteria):
        self.decider = decider
        self.conversation_memory = conversation_memory
        self.capability_provider = capability_provider

    def accepts(self, text: str, *, followup_active: bool, during_tts: bool, recent_tts: bool = False) -> bool:
        history = [
            {"role": entry.get("role", ""), "content": entry.get("content", "")[:240]}
            for entry in (
                self.conversation_memory.recent_history(8)
                if followup_active or during_tts or recent_tts else []
            )
        ]
        recent_reply = next(
            (entry["content"] for entry in reversed(history) if entry["role"] == "assistant"),
            "",
        )
        try:
            if (during_tts or recent_tts) and recent_reply:
                echo = self.decider.choose(
                    {"recognized_speech": text, "recent_assistant_reply": recent_reply},
                    "Does the recognized speech repeat the assistant's audible reply? "
                    "An independent human response during playback is new speech.",
                    {
                        "echo": "The speech repeats or closely paraphrases part of the recent assistant reply.",
                        "new_speech": "The speech is distinct from the recent assistant reply.",
                    },
                )
                if echo == "echo" and _resembles_recent_reply(text, recent_reply):
                    print(f"[VOICE] Assistant audio echo ignored: {text}")
                    return False

            context = {
                "assistant_name": "Alfred",
                "recognized_speech": text,
                "recent_conversation": history,
                "continuation_window_active": followup_active,
                "speech_started_during_assistant_audio": during_tts,
                "speech_started_just_after_assistant_audio": recent_tts,
            }
            source = self.decider.choose(
                context,
                "Identify the intended addressee or source of this speech before considering "
                "what Alfred is able to do. A command or question alone does not prove it is "
                "for Alfred. Another named addressee takes precedence. A spoken plan or "
                "narration is not a request. Use supplied recent conversation as context.",
                {
                    "other_person": "Speech directed to another person, including a named human addressee.",
                    "self_talk": "Speaker expresses a thought or plan aloud without asking for a response.",
                    "media": "Narration, commentary or instruction to an external audience, not a live request.",
                    "unclear": "The intended addressee is not evident from the speech alone.",
                    "assistant": "The speaker expects Alfred to reply or act.",
                },
            )
            if source in {"other_person", "media"}:
                print(f"[VOICE] Decider source={source}; speech ignored: {text}")
                return False

            if history and recent_reply:
                answer_to_question = self.decider.choose(
                    {
                        "assistant_last_message": recent_reply,
                        "recognized_speech": text,
                    },
                    "Is recognized_speech a plausible direct answer or clarification "
                    "to the information requested in assistant_last_message? Judge "
                    "semantic relationship even if ASR misspelled words. A new unrelated "
                    "command or random word is not an answer.",
                    {
                        "answer": "The speech supplies information the assistant just requested or clarifies it.",
                        "unrelated": "The speech does not supply the requested information.",
                    },
                )
                if answer_to_question == "answer":
                    print(f"[VOICE] Answer to Alfred's question accepted: {text}")
                    return True

            if source == "self_talk":
                print(f"[VOICE] Decider source={source}; speech ignored: {text}")
                return False

            completeness = self.decider.choose(
                {"utterance": text},
                "Does this speech form a complete conversational turn on its own, "
                "without assuming any previous conversation?",
                {
                    "complete": "A listener can understand a communicative intent from this utterance alone.",
                    "fragment": "The utterance needs conversational context to have a clear meaning.",
                },
            )
            if completeness == "fragment":
                if not history:
                    print(f"[VOICE] Incomplete speech ignored: {text}")
                    return False
                contextual = self.decider.choose(
                    {"utterance": text, "recent_conversation": history[-2:]},
                    "Can this utterance be understood as a response or follow-up to the "
                    "preceding exchange? Interpret short questions as referring to the "
                    "last answer when that resolves them.",
                    {
                        "related": "The preceding exchange supplies the subject or referent needed to interpret this utterance.",
                        "unrelated": "The preceding exchange does not resolve the meaning of this utterance.",
                    },
                )
                if contextual == "unrelated":
                    print(f"[VOICE] Unrelated speech fragment ignored: {text}")
                    return False

            response_kind = self.decider.choose(
                context,
                "What kind of response would satisfy this speech? Judge the intended "
                "outcome, not the topic of the words.",
                {
                    "dialogue": "A spoken response, explanation, advice, or conversational continuation satisfies the speaker.",
                    "operation": "The speaker expects something outside the conversation to change now.",
                },
            )
            if response_kind == "operation":
                availability = self.decider.choose(
                    {
                        **context,
                        "available_capabilities": self.capability_provider(),
                        "unavailable_interfaces": "No body, robot, smart-home device, or external actuator.",
                    },
                    "Can Alfred accomplish the requested operation through his actual "
                    "available computer capabilities? Do not assume an unlisted connection or device.",
                    {
                        "available": "An installed computer capability or connected tool can perform the requested change.",
                        "unavailable": "The requested change requires an unavailable capability or integration.",
                    },
                )
                if availability == "available":
                    interface = self.decider.choose(
                        {
                            "utterance": text,
                            "connected_interfaces": "Computer software, browser, files, media and operating system; no robot or smart-home connection.",
                        },
                        "What interface must execute the requested action? Judge by the "
                        "required effect, not by individual words.",
                        {
                            "computer": "The action is performed through available computer software or its attached controls.",
                            "external": "The action requires a person, robot, smart-home device or another unconnected physical actuator.",
                        },
                    )
                    if interface == "external":
                        availability = "unavailable"
                if availability == "unavailable":
                    direct_address = self.decider.choose(
                        {"utterance": text, "assistant_name": "Alfred"},
                        "Is Alfred explicitly addressed by name in this utterance? "
                        "Determine only whether the name is spoken, not whether the request is possible.",
                        {
                            "named": "The speaker directly names Alfred as the addressee.",
                            "not_named": "Alfred is not directly named as the addressee.",
                        },
                    )
                    if direct_address != "named":
                        print(f"[VOICE] Unaddressed unavailable operation ignored: {text}")
                        return False
        except Exception as exc:
            print(f"[VOICE] Addressing decision failed; speech ignored: {exc}")
            return False

        print(f"[VOICE] Decider addressing=assistant for: {text}")
        return True
