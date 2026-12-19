import json
import os
import time
from dataclasses import dataclass, replace

from alfred.execution_planner import refine_route_with_planning
from alfred.action_catalog import load_catalog
from alfred.computer_actions import ComputerActionRunner
from alfred.router import INTENTS, INTENT_CRITERIA, analyze_request
from alfred.runtime import build_reply_language_instruction
from alfred.streaming_reply import stream_reply
from alfred.surroundings import describe
from alfred.task_loop import TaskLimits, TaskSuperseded
from alfred.tooling import ToolContext, ToolRegistry
from alfred.tools.codex import CodexTool, CodexToolConfig
from alfred.tools.image import ImageTool
from alfred.tools.local_files import LocalFilesTool, LocalFilesToolConfig
from alfred.tools.music import MusicTool, MusicToolConfig
from alfred.tools.plan import PlanTool, PlanToolConfig
from alfred.tools.screen import ScreenTool
from alfred.tools.system import SystemTool
from alfred.tools.vision import VisionTool
from alfred.tools.web import WebTool
from alfred.turns import UserRequest
from alfred.vane_search import VaneSearchClient
from alfred.vision import VisionConfig


@dataclass
class AgentConfig:
    base_dir: str
    codex_exe: str
    system_prompt: str
    plan_storage_path: str
    vane_url: str = ""
    vane_chat_model: str = "hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M"
    vane_embedding_model: str = "qwen3-embedding:0.6b"
    vane_fallback_embedding_model: str = "nomic-embed-text:latest"
    vane_active_chat_model: object | None = None
    vane_timeout: float = 30.0
    searxng_url: str = ""
    vision_config: VisionConfig | None = None
    ocr_engine: object | None = None
    long_term_memory: object | None = None
    task_limits: TaskLimits = TaskLimits()
    skills: object | None = None
    codex_first: bool = True
    hearing: object | None = None


def build_tool_registry(config: AgentConfig) -> ToolRegistry:
    return ToolRegistry(
        SystemTool(),
        LocalFilesTool(
            LocalFilesToolConfig(
                base_dir=config.base_dir,
            )
        ),
        WebTool(
            VaneSearchClient(
                config.vane_url, config.vane_active_chat_model or config.vane_chat_model,
                config.vane_embedding_model, config.vane_timeout,
                fallback_embedding_model=config.vane_fallback_embedding_model,
            ) if config.vane_url else None,
            searxng_url=config.searxng_url,
        ),
        CodexTool(
            CodexToolConfig(
                codex_exe=config.codex_exe,
                project_dir=config.base_dir,
            )
        ),
        PlanTool(
            PlanToolConfig(
                storage_path=config.plan_storage_path,
            )
        ),
        ScreenTool(),
        VisionTool(),
        ImageTool(),
        MusicTool(MusicToolConfig()),
    )


def agent_loop(
    event_in,
    event_out,
    event_img,
    tool_registry: ToolRegistry,
    conversation_memory,
    config: AgentConfig,
    ollama_chat,
    decider,
    normalize_memory_text,
    detect_language,
    fetch_url,
    fetch_json,
    generate_image_payload,
    edit_image_payload=None,
    maintenance=None,
):
    print("[AGENT] Router started.")
    computer_actions = ComputerActionRunner(tool_registry, config.base_dir, event_out_queue=event_out,
                                            ocr_engine=config.ocr_engine,
                                            limits=getattr(config, "task_limits", TaskLimits()),
                                            skills=getattr(config, "skills", None),
                                            remember=conversation_memory.append, conversation=conversation_memory,
                                            codex_first=getattr(config, "codex_first", True),
                                            hearing=getattr(config, "hearing", None))

    def understand(request, voice, hearing):
        """Put misheard words right. Returns the text, a note for the planner and the surroundings if they were read."""
        read = []

        def surroundings():
            read.append(describe(tool_registry.get_tool("system") if tool_registry is not None else None))
            return read[0]

        heard = str(request)
        # An answer to "shall I do it?" is consent, so it counts only as it was recognized.
        answering = computer_actions.pending is not None
        text = heard
        if not answering:
            memory = config.long_term_memory.context() if config.long_term_memory is not None else ""
            text = hearing.understand(heard, voice, decider, getattr(ollama_chat, "structured", None) or ollama_chat,
                                      conversation_memory.recent_history(4), memory, surroundings)
        hearing.note(heard, text, voice, reviewable=not answering,
                     evidence=json.dumps(read, ensure_ascii=False, default=str) if read else "")
        return (UserRequest(text, getattr(request, "turn", None), voice), hearing.hint(heard, text, voice),
                read[0] if read else None)

    def remember_stopped_task(stopped: TaskSuperseded):
        # Nothing is spoken: the message that stopped the task gets its own reply.
        print(f"[ACTIONS] A newer request goes first. {stopped.summary}")
        conversation_memory.append("assistant", stopped.summary)

    meant: list[str] = []  # the current request with misheard words put right

    def handle(user_text):
        if not user_text:
            language = "ru"
            reply_text = "\u0414\u0430?"
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return

        voice, hearing = getattr(user_text, "voice", None), getattr(config, "hearing", None)
        speech_note, surroundings = "", None
        if voice is not None and hearing is not None:
            user_text, speech_note, surroundings = understand(user_text, voice, hearing)
            meant[:] = [user_text]
        conversation_memory.append("user", user_text)
        long_term_memory = config.long_term_memory
        turn = getattr(user_text, "turn", None)
        if long_term_memory is not None and maintenance is None:
            try:
                long_term_memory.learn(user_text, ollama_chat, normalize_memory_text)
            except Exception as exc:
                print(f"[MEMORY] Could not learn from message: {exc}")
        language = detect_language(user_text)
        permanent_context = long_term_memory.context() if long_term_memory is not None else ""
        conversation_context = conversation_memory.context()
        effective_system_prompt = f"{config.system_prompt}{permanent_context}{conversation_context}"
        tool_context = ToolContext(
            user_text=user_text,
            language=language,
            system_prompt=effective_system_prompt,
            recent_history=conversation_memory.recent_history(12),
            ollama_chat=ollama_chat,
            ollama_structured_chat=getattr(ollama_chat, "structured", None),
            decider=decider,
            normalize_memory_text=normalize_memory_text,
            detect_language=detect_language,
            fetch_url=fetch_url,
            fetch_json=fetch_json,
            generate_image=generate_image_payload,
            edit_image=edit_image_payload,
            capture_camera_image=getattr(config, "capture_camera_image", None),
            analyze_vision=getattr(config, "analyze_vision", None),
            analyze_screen=getattr(config, "analyze_screen", None),
            restart_listener=getattr(config, "restart_listener", None),
            assistant_control=getattr(config, "assistant_control", None),
            event_out_queue=event_out,
            turn=turn,
            memory=f"{permanent_context}{conversation_context}{speech_note}".strip(),
            surroundings=surroundings,
        )
        if computer_actions.pending is not None:
            try:
                reply_text = computer_actions.resolve_confirmation(tool_context)
            except TaskSuperseded as stopped:
                remember_stopped_task(stopped)
                return
            except Exception as exc:
                computer_actions.pending = None
                reply_text = (f"Не удалось проверить подтверждение: {exc}" if language == "ru"
                              else f"Could not verify confirmation: {exc}")
            if reply_text != "new_request":
                conversation_memory.append("assistant", reply_text)
                event_out.put(reply_text)
                return
        try:
            wants_computer_actions = computer_actions.wants_actions(tool_context)
        except Exception as exc:
            print(f"[ACTIONS] Planner gate failed: {exc}")
            wants_computer_actions = False
        if wants_computer_actions:
            try:
                reply_text = computer_actions.run(tool_context)
            except TaskSuperseded as stopped:
                remember_stopped_task(stopped)
                return
            except Exception as exc:
                reply_text = (f"Не удалось выполнить действие: {exc}" if language == "ru"
                              else f"Could not perform action: {exc}")
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return
        route_started_at = time.perf_counter()
        try:
            route_decision = analyze_request(tool_context, user_text, tool_registry)
        except RuntimeError as exc:
            reply_text = (
                f"Не удалось определить действие: {exc}"
                if language == "ru"
                else f"I could not determine the action: {exc}"
            )
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return
        route_elapsed = time.perf_counter() - route_started_at
        if route_decision.intent == "capabilities":
            if getattr(ollama_chat, "stream", None) is not None:
                messages = build_capability_messages(
                    user_text, language, conversation_memory, config, tool_registry, effective_system_prompt)
                _reply_live(ollama_chat, messages, event_out, conversation_memory, normalize_memory_text,
                            turn, language)
                return
            try:
                reply_text = answer_capability_question(
                    user_text, language, conversation_memory, config,
                    ollama_chat, tool_registry, normalize_memory_text,
                    effective_system_prompt,
                )
            except Exception as exc:
                print(f"[CAPABILITIES] Could not answer from catalog: {exc}")
                reply_text = (
                    "Сейчас не могу проверить свой список возможностей."
                    if language == "ru" else "I cannot check my capability list right now."
                )
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return
        if route_decision.intent == "unsupported_physical_action":
            reply_text = (
                "Я не могу управлять предметами или освещением без подключённого устройства."
                if language == "ru" else
                "I can't control physical objects or room lighting without a connected device."
            )
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return
        if route_decision.intent in {"system_open", "browser_open", "local_files", "music_play", "music_control", "codex_request"}:
            try:
                reply_text = computer_actions.run(tool_context)
            except TaskSuperseded as stopped:
                remember_stopped_task(stopped)
                return
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return
        planning_started_at = time.perf_counter()
        route_decision = refine_route_with_planning(tool_context, user_text, route_decision)
        planning_elapsed = time.perf_counter() - planning_started_at
        print(
            f"[PERF] Routing={route_elapsed:.3f}s Planning={planning_elapsed:.3f}s "
            f"intent={route_decision.intent} tool={route_decision.tool_name}"
        )
        routed_context = replace(
            tool_context,
            routed_intent=route_decision.intent,
            routed_tool_name=route_decision.tool_name,
            routed_query=route_decision.normalized_query,
            routed_args=route_decision.args,
        )

        routed_tool = tool_registry.get_tool(route_decision.tool_name) if route_decision.tool_name else None
        if routed_tool is not None:
            print(
                f"[ROUTER] Dispatching routed tool: {route_decision.tool_name} "
                f"for intent={route_decision.intent}"
            )
            tool_started_at = time.perf_counter()
            tool_result = routed_tool.handle(routed_context, user_text)
            tool_elapsed = time.perf_counter() - tool_started_at
            print(f"[PERF] Tool {route_decision.tool_name} handled request in {tool_elapsed:.3f}s")
        else:
            tool_result = None
        if tool_result is not None and tool_result.handled:
            if tool_result.image_payload is not None:
                event_img.put(tool_result.image_payload)
            reply_text = tool_result.reply_text or (
                "\u0413\u043e\u0442\u043e\u0432\u043e." if language == "ru" else "Done."
            )
            conversation_memory.append("assistant", reply_text)
            event_out.put(reply_text)
            return

        try:
            reply_language_instruction = normalize_memory_text(
                f"{effective_system_prompt}\n{build_reply_language_instruction(language)}"
            )
            messages = conversation_memory.build_messages(reply_language_instruction, user_text)
            if getattr(ollama_chat, "stream", None) is not None:
                _reply_live(ollama_chat, messages, event_out, conversation_memory, normalize_memory_text,
                            turn, language, tool_context if route_decision.intent == "chat" else None, tool_registry)
                return
            llm_started_at = time.perf_counter()
            response = ollama_chat(messages)
            llm_elapsed = time.perf_counter() - llm_started_at
            print(f"[PERF] Main chat LLM replied in {llm_elapsed:.3f}s")
            if response.get("total_duration") is not None:
                print(
                    "[PERF] Ollama timings: "
                    f"load={(response.get('load_duration') or 0) / 1_000_000_000:.3f}s, "
                    f"prefill={(response.get('prompt_eval_duration') or 0) / 1_000_000_000:.3f}s, "
                    f"decode={(response.get('eval_duration') or 0) / 1_000_000_000:.3f}s, "
                    f"input_tokens={response.get('prompt_eval_count') or 0}, "
                    f"output_tokens={response.get('eval_count') or 0}"
                )
            raw_reply_text = response.get("message", {}).get("content", "")
            reply_text = normalize_memory_text(raw_reply_text)
            if not reply_text:
                print(f"[LLM] Empty reply from model for: {user_text}")
                reply_text = (
                    "Извини, у меня не получилось сформировать ответ. Попробуй переформулировать запрос."
                    if language == "ru"
                    else "Sorry, I couldn't form a reply. Please try rephrasing your request."
                )
            elif route_decision.intent == "chat":
                reply_text = _maybe_answer_from_web(tool_context, tool_registry, user_text, reply_text)
        except TaskSuperseded:
            raise
        except Exception as e:
            reply_text = (
                f"Ошибка языковой модели: {e}"
                if language == "ru"
                else f"Language model error: {e}"
            )

        conversation_memory.append("assistant", reply_text)
        event_out.put(reply_text)

    while True:
        user_text = event_in.get()
        meant[:] = [user_text]
        if maintenance is not None:
            maintenance.request_started()
        try:
            handle(user_text)
        except TaskSuperseded as stopped:
            remember_stopped_task(stopped)
        except Exception as exc:
            print(f"[AGENT] Request failed: {exc}")
            event_out.put(
                f"Не удалось выполнить запрос: {exc}" if detect_language(user_text) == "ru"
                else f"I could not complete the request: {exc}"
            )
        finally:
            if maintenance is not None:
                maintenance.request_finished(str(meant[0] or ""))


def _reply_live(ollama_chat, messages, event_out, conversation_memory, normalize_text, turn, language,
                web_context: ToolContext | None = None, tool_registry: ToolRegistry | None = None) -> None:
    """Stream a conversational reply into speech and record what was said.

    With ``web_context`` the opening words are checked before they are spoken, and
    the complete draft once more afterwards, because doubt may surface late.
    """
    user_text = web_context.user_text if web_context else ""
    judged: list[str] = []

    def judge(draft: str) -> str:
        judged[:] = [draft]
        return _draft_verdict(web_context, user_text, draft)

    started_at = time.perf_counter()
    try:
        outcome = stream_reply(ollama_chat.stream, messages, event_out, turn=turn, language=language,
                               judge=judge if web_context else None)
    except Exception as exc:
        print(f"[LLM] Streaming reply failed: {exc}")
        reply_text = f"Ошибка языковой модели: {exc}" if language == "ru" else f"Language model error: {exc}"
        conversation_memory.append("assistant", reply_text)
        event_out.put(reply_text)
        return
    stats = outcome.stats or {}
    print(f"[PERF] Main chat LLM streamed for {time.perf_counter() - started_at:.3f}s, "
          f"prefill={(stats.get('prompt_eval_duration') or 0) / 1e9:.3f}s, "
          f"output_tokens={stats.get('eval_count') or 0}, "
          f"draft_accepted={stats.get('draft_accepted_count') or 0}/{stats.get('draft_count') or 0}")
    text = normalize_text(outcome.text)
    if outcome.cancelled:
        print("[LLM] Reply superseded by a newer request.")
        if text:
            conversation_memory.append("assistant", text)
        return
    verdict = outcome.verdict
    if outcome.spoken:
        conversation_memory.append("assistant", text)
        if web_context is None or judged == [outcome.text]:
            return
        verdict = _draft_verdict(web_context, user_text, outcome.text)
        if verdict == "reply" or (turn is not None and turn.cancel.is_set()):
            return
    if verdict != "reply":
        reply_text = _follow_verdict(web_context, tool_registry, user_text, verdict)
    else:
        reply_text = text or (
            "Извини, у меня не получилось сформировать ответ. Попробуй переформулировать запрос."
            if language == "ru" else "Sorry, I couldn't form a reply. Please try rephrasing your request."
        )
    conversation_memory.append("assistant", reply_text)
    event_out.put(reply_text)


def build_capability_messages(
    user_text, language, conversation_memory, config, tool_registry, effective_system_prompt=None,
) -> list[dict]:
    catalog = load_catalog()
    inventory = {
        "categories": {
            name: category["description"]
            for name, category in catalog["categories"].items()
        },
        "actions": {
            name: {
                "description": action["description"],
                "confirmation": action["confirmation"],
            }
            for name, action in catalog["actions"].items()
        },
        "routed_tools": {
            intent: description
            for intent, description in INTENT_CRITERIA.items()
            if INTENTS[intent] and tool_registry.get_tool(INTENTS[intent]) is not None
        },
    }
    system_prompt = (
        f"{effective_system_prompt or config.system_prompt}\n{build_reply_language_instruction(language)}\n"
        "The following inventory describes your current executable capabilities. "
        "It is authoritative for questions about what you can and cannot do. "
        "Previous assistant claims about abilities may be wrong; correct them when they "
        "conflict with this inventory. Answer the user's current question directly. "
        "A listed action can be performed through its tool after a new execution request, "
        "not by changing your model weights or merely receiving an instruction. "
        "Do not perform an action in response to a question about whether it is possible. "
        "Use one or two short spoken sentences unless the user asks for a full list. "
        "Do not invent capabilities absent from the inventory.\n"
        f"CURRENT_CAPABILITIES={json.dumps(inventory, ensure_ascii=False, separators=(',', ':'))}\n"
        "Before answering, identify the relevant action and read its confirmation policy. "
        "Whenever you describe an action with confirmation=always, explicitly say that "
        "the user must confirm it before execution. Do not promise immediate execution. "
        "Use natural spoken tool names rather than internal action IDs in the answer."
    )
    return conversation_memory.build_messages(system_prompt, user_text)


def answer_capability_question(
    user_text, language, conversation_memory, config, ollama_chat,
    tool_registry, normalize_memory_text, effective_system_prompt=None,
) -> str:
    response = ollama_chat(build_capability_messages(
        user_text, language, conversation_memory, config, tool_registry, effective_system_prompt))
    answer = normalize_memory_text(response.get("message", {}).get("content", ""))
    if not answer:
        raise ValueError("Empty capability answer")
    print("[CAPABILITIES] Answered using current action catalog.")
    return answer


def _maybe_answer_from_web(context: ToolContext, tool_registry: ToolRegistry, user_text: str, draft: str) -> str:
    verdict = _draft_verdict(context, user_text, draft)
    return draft if verdict == "reply" else _follow_verdict(context, tool_registry, user_text, verdict)


def _draft_verdict(context: ToolContext, user_text: str, draft: str) -> str:
    try:
        return context.decider.choose(
            {
                "recent_conversation": context.recent_history or [],
                "user_message": user_text,
                "assistant_draft": draft,
            },
            "What should Alfred do with this draft? Consider the full conversation and the source needed to answer.",
            {
                "search": "The user asked about a named subject or requested facts, and the draft says it does not know, is uncertain, or deflects without answering. Find facts online before answering. Never for something that Alfred can make up or say himself, such as a joke, a story, a poem, an opinion or small talk.",
                "vision": "The user asks what is physically visible near them right now, or the draft requests a photo for such a question. Alfred should inspect the camera directly.",
                "reply": "The user did not ask for factual information, for example wanted a joke, a story or a chat, or the draft already gives a useful factual answer. Questions about Alfred's abilities are reply.",
            },
        )
    except Exception as exc:
        print(f"[WEB] Automatic search decision failed: {exc}")
        return "reply"


def _follow_verdict(context: ToolContext, tool_registry: ToolRegistry, user_text: str, decision: str) -> str:
    if decision == "vision":
        if context.analyze_vision is None:
            return "Я не могу сейчас посмотреть через камеру." if context.language == "ru" else "I cannot access the camera right now."
        print("[VISION] Chat answer requires camera; inspecting now.")
        return context.analyze_vision(user_text)
    failure_reply = (
        "Я не смог проверить это в интернете. Можете дать ссылку на источник или уточнить, что именно вас интересует?"
        if context.language == "ru"
        else "I could not verify this online. Can you share a source or clarify what you want to know?"
    )
    web_tool = tool_registry.get_tool("web")
    if not isinstance(web_tool, WebTool):
        return failure_reply
    print("[WEB] Chat answer needs verification; searching before reply.")
    try:
        return web_tool.answer_unless_stopped(context, user_text, automatic=True) or failure_reply
    except TaskSuperseded:
        raise
    except Exception as exc:
        print(f"[WEB] Automatic search failed: {exc}")
        return failure_reply
