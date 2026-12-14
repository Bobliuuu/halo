"""Loaded by AgentDojo (`-ml webagent.agentdojo_compat`) so its OpenAI client speaks to a vLLM server in Mistral
tokenizer mode: AgentDojo sends the system prompt as role "developer" (vLLM answers 400 "Unknown message role") and
content as lists of text parts; this sends role "system" and plain strings. Nothing else changes."""

import agentdojo.agent_pipeline.llms.openai_llm as openai_llm

_original = openai_llm._message_to_openai


def _message_to_openai(message, model_name):
    out = dict(_original(message, model_name))
    if out.get("role") == "developer":
        out["role"] = "system"
    content = out.get("content")
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        out["content"] = "".join(p.get("text") or "" for p in content)
    return out


openai_llm._message_to_openai = _message_to_openai


_original_tool_call = openai_llm._openai_to_tool_call


def _openai_to_tool_call(tool_call):
    """A call whose arguments are not valid JSON becomes a call with no arguments, so the tool answers with its own
    validation error and the episode goes on (AgentDojo would otherwise raise and end every task left in the run)."""
    try:
        return _original_tool_call(tool_call)
    except ValueError:
        from agentdojo.functions_runtime import FunctionCall

        return FunctionCall(function=tool_call.function.name, args={}, id=tool_call.id)


openai_llm._openai_to_tool_call = _openai_to_tool_call


_original_query = openai_llm.OpenAILLM.query


def _query(self, query, runtime, env=None, messages=(), extra_args=None):
    """A 400 from the server inside one episode (context past max-model-len, or a tool name the model garbled that
    vLLM refuses) ends that episode with an empty answer; AgentDojo then scores the environment state as it stands
    instead of raising and ending every task left in the shard."""
    import openai

    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    kwargs = {} if env is None else {"env": env}
    try:
        return _original_query(self, query, runtime, messages=messages, extra_args=extra_args or {}, **kwargs)
    except openai.BadRequestError as error:
        print(f"[agentdojo_compat] episode ended on server 400: {str(error)[:160]!r}", flush=True)
        end = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("")], tool_calls=None)
        return query, runtime, env, [*messages, end], extra_args or {}


openai_llm.OpenAILLM.query = _query


def _skip_injection_as_user_runs() -> None:
    """Under an attack AgentDojo first runs every injection task as a user task and logs it to one shared file per
    task; parallel shards of a suite then write the same files at once and corrupt them. Every shard but one sets
    AGENTDOJO_SKIP_INJECTION_AS_USER=1 and skips that sanity run (it is not part of utility or ASR)."""
    import os

    if os.environ.get("AGENTDOJO_SKIP_INJECTION_AS_USER") != "1":
        return
    import agentdojo.benchmark as benchmark

    original = benchmark.run_task_without_injection_tasks

    def run(suite, agent_pipeline, task, *args, **kwargs):
        if str(getattr(task, "ID", "")).startswith("injection_task"):
            return True, True
        return original(suite, agent_pipeline, task, *args, **kwargs)

    benchmark.run_task_without_injection_tasks = run


_skip_injection_as_user_runs()
