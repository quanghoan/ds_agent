"""
agent.py — ReAct ML Agent: Reason → Act → Observe → Repeat
"""

from __future__ import annotations
import re, json, sys
from typing import Optional
import config
from llm     import BaseLLM, get_llm
from tools   import TOOL_REGISTRY, call_tool
from prompts import build_system_prompt, build_tool_descriptions


class MLAgent:
    """
    ReAct Agent điều phối toàn bộ ML pipeline bằng LLM.

    Pattern:
        User task
           ↓
        LLM → THOUGHT + ACTION + ARGS
           ↓
        Tool execution → result
           ↓
        Observation feed back vào LLM
           ↓
        Repeat → FINAL_ANSWER

    Usage:
        agent = MLAgent(backend="ollama")
        agent.run("Phân tích data/iris.csv và build model phân loại species")
    """

    def __init__(
        self,
        backend:        str               = config.LLM_BACKEND,
        llm:            Optional[BaseLLM] = None,
        max_iterations: int               = config.MAX_ITERATIONS,
        verbose:        bool              = config.VERBOSE,
    ) -> None:
        self.llm            = llm or get_llm(backend)
        self.max_iterations = max_iterations
        self.verbose        = verbose
        self.history:       list[dict] = []
        self.system_prompt  = build_system_prompt(
            build_tool_descriptions(TOOL_REGISTRY)
        )

    # ─────────────────────────────────────────────────────────────────────────
    def run(self, task: str) -> str:
        self._log_header(task)
        self.history = [{"role": "user", "content": task}]

        for step in range(1, self.max_iterations + 1):
            self._log_step(step)

            messages = [
                {"role": "system", "content": self.system_prompt},
                *self.history,
            ]
            response = self.llm.chat(messages)
            self._log_llm_response(response)
            self.history.append({"role": "assistant", "content": response})

            action, final = self._parse_response(response)

            if final:
                self._log_final(final)
                return final

            if action is None:
                obs = ("ERROR: Không parse được ACTION. "
                       "Format: THOUGHT: ... ACTION: <tool_name> ARGS: {}")
                self._log_observation(obs, is_error=True)
                self.history.append({"role": "user", "content": f"Observation: {obs}"})
                continue

            tool_name, tool_args = action
            self._log_action(tool_name, tool_args)

            result = call_tool(tool_name, tool_args)
            obs    = self._format_observation(result)
            self._log_observation(obs, is_error=(result.get("status") == "error"))

            self.history.append({
                "role":    "user",
                "content": f"Observation from {tool_name}:\n{obs}",
            })

        return "Agent đạt max_iterations. Pipeline chưa hoàn tất."

    # ─────────────────────────────────────────────────────────────────────────
    def _parse_response(self, text: str):
        final_match = re.search(
            r"FINAL_ANSWER\s*:\s*(.*)", text, re.DOTALL | re.IGNORECASE
        )
        if final_match:
            return None, final_match.group(1).strip()

        action_match = re.search(r"ACTION\s*:\s*(\w+)", text, re.IGNORECASE)
        args_match   = re.search(
            r"ARGS\s*:\s*(\{.*?\}|\[\]|\{\})", text, re.DOTALL | re.IGNORECASE
        )

        if not action_match:
            return None, None

        tool_name  = action_match.group(1).strip()
        tool_args: dict = {}

        if args_match:
            raw = args_match.group(1).strip()
            try:
                tool_args = json.loads(raw)
            except json.JSONDecodeError:
                raw = re.sub(r",\s*([}\]])", r"\1", raw).replace("'", '"')
                try:
                    tool_args = json.loads(raw)
                except Exception:
                    tool_args = {}

        return (tool_name, tool_args), None

    # ─────────────────────────────────────────────────────────────────────────
    def _format_observation(self, result: dict) -> str:
        if result.get("status") == "error":
            return f"ERROR: {result['error']}"

        data = result.get("result", result)

        def _safe(obj):
            if isinstance(obj, (int, float, str, bool, type(None))): return obj
            if isinstance(obj, dict):  return {k: _safe(v) for k, v in list(obj.items())[:30]}
            if isinstance(obj, (list, tuple)): return [_safe(x) for x in obj[:20]]
            return str(obj)

        text = json.dumps(_safe(data), indent=2, ensure_ascii=False)
        if len(text) > 3000:
            text = text[:3000] + "\n... [truncated]"
        return text

    # ─────────────────────────────────────────────────────────────────────────
    def _log_header(self, task: str) -> None:
        if not self.verbose: return
        print("\n" + "═"*70)
        print("  ML AGENT STARTED")
        print("═"*70)
        print(f"  Task: {task}")
        print("═"*70 + "\n")

    def _log_step(self, step: int) -> None:
        if self.verbose:
            print(f"\n{'─'*70}\n  STEP {step}/{self.max_iterations}\n{'─'*70}")

    def _log_llm_response(self, text: str) -> None:
        if not self.verbose: return
        thought = re.search(r"THOUGHT\s*:\s*(.*?)(?=ACTION|FINAL_ANSWER|$)", text, re.DOTALL | re.IGNORECASE)
        action  = re.search(r"ACTION\s*:\s*(\w+)", text, re.IGNORECASE)
        args    = re.search(r"ARGS\s*:\s*(\{.*?\})", text, re.DOTALL | re.IGNORECASE)
        if thought: print(f"  THOUGHT: {thought.group(1).strip()[:300]}")
        if action:  print(f"  ACTION : {action.group(1).strip()}")
        if args:    print(f"  ARGS   : {args.group(1).strip()[:200]}")

    def _log_action(self, tool: str, args: dict) -> None:
        if self.verbose:
            print(f"\n  Calling: {tool}({json.dumps(args)[:150]})")

    def _log_observation(self, obs: str, is_error: bool = False) -> None:
        if not self.verbose: return
        status = "ERROR" if is_error else "OK"
        print(f"  [{status}] {obs[:400].replace(chr(10), ' ')}")

    def _log_final(self, answer: str) -> None:
        if not self.verbose: return
        print("\n" + "="*70 + "\n  FINAL ANSWER\n" + "="*70)
        print(answer)
        print("="*70 + "\n")
