# -*- coding: utf-8 -*-
"""
OpenAILLM: Together Chat wrapper for agent LLM calls.
- Maps each agent to a specific Together model
- ask_json() / answer() return {"answer": "<short answer>"}
- Provides async wrappers: ask_json_async / answer_async / answer_batch_async
"""

import os
import re
import json
import asyncio
from typing import Dict, Any, Iterable, List
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

class OpenAILLM:
    """
    Together Chat wrapper
    """

    BACKBONE_MODEL_MAP: Dict[str, str] = {
        "BACKBONE::mixtral_8x7b":     "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "BACKBONE::llama3_8b_lite":   "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
        "BACKBONE::qwen2p5_7b_turbo": "Qwen/Qwen2.5-7B-Instruct-Turbo",
        "BACKBONE::gpt_oss_20b":      "openai/gpt-oss-20b",
    }

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        temperature: float = 0.9,
        max_tokens: int = 128,
        log_dir: str = "llm_logs",
        stream: bool = False,
        max_workers: int = 8,
    ):
        self.default_model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stream = bool(stream)

        try:
            from together import Together
            api_key = os.environ.get("TOGETHER_API_KEY")
            self._client = Together(api_key=api_key) if api_key else None
        except Exception:
            self._client = None

        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir

        self.agent_cfg: Dict[str, Dict[str, str]] = {}
        self.agent_models: Dict[str, str] = {}

        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))

    # ---------- utils ----------
    def available(self) -> bool:
        return self._client is not None

    def set_agents(self, agents_cfg: Dict[str, Dict[str, str]]):
        self.agent_cfg = agents_cfg or {}
        self.agent_models.clear()
        for aid, cfg in self.agent_cfg.items():
            explicit_model = str(cfg.get("model", "")).strip()
            if explicit_model:
                self.agent_models[aid] = explicit_model
                continue
            bb = str(cfg.get("backbone_id", "")).strip()
            if bb and bb in self.BACKBONE_MODEL_MAP:
                self.agent_models[aid] = self.BACKBONE_MODEL_MAP[bb]
            else:
                self.agent_models[aid] = self.default_model

    @staticmethod
    def _canon_text(s: str) -> str:
        s = str(s or "").strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def _log(self, payload: Dict[str, Any]):
        path = os.path.join(self.log_dir, "together_request_logs.jsonl")
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _json_schema_plain() -> Dict[str, Any]:
        return {
            "name": "AnswerSchema",
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"}
                },
                "required": ["answer"]
            }
        }

    @staticmethod
    def _limit_words(s: str, max_words: int) -> str:
        toks = s.split()
        if max_words > 0 and len(toks) > max_words:
            toks = toks[:max_words]
        return " ".join(toks)

    @staticmethod
    def _unwrap_answer_text(txt: str) -> str:
        s = (txt or "").strip()
        if not s:
            return s
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            frag = m.group(0)
            try:
                obj = json.loads(frag)
                if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                    return obj["answer"].strip()
            except Exception:
                pass
        try:
            maybe = json.loads(s)
            if isinstance(maybe, dict) and isinstance(maybe.get("answer"), str):
                return maybe["answer"].strip()
        except Exception:
            pass
        return s

    def _force_plain_json(self, data: Dict[str, Any], max_answer_words: int) -> Dict[str, Any]:
        """
        Force output into {"answer": "<short answer with <=N words>"}
        """
        if isinstance(data, dict) and isinstance(data.get("answer", None), str):
            ans = data.get("answer", "")
        else:
            ans = self._canon_text(json.dumps(data, ensure_ascii=False))

        ans = self._canon_text(ans)
        ans = ans.strip().strip('"').strip("'").strip()
        ans = self._limit_words(ans, max_answer_words)
        if not ans:
            ans = "No answer"
        return {"answer": ans, "_raw_answer": data.get("answer", "") if isinstance(data, dict) else ""}


    def ask_json(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model_lc = (model or "").lower()
        is_oss = ("gpt-oss" in model_lc) or ("oss" in model_lc and "openai/" in model_lc)
        if is_oss:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=self.temperature,
                max_tokens=3000,
                top_p=1.0,
                stream=False,
            )
            raw_txt = (resp.choices[0].message.content or "").strip()
            unwrapped = self._unwrap_answer_text(raw_txt)
            out = {"answer": unwrapped}
            self._log({"phase": "raw_no_rf", "model": model, "raw": raw_txt, "unwrapped": unwrapped})
            return out

        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=self.temperature,
                max_tokens=3000,
                top_p=1.0,
                stream=False,
                response_format={"type": "json_schema", "json_schema": self._json_schema_plain()},
            )
            txt = (resp.choices[0].message.content or "").strip()
            data = json.loads(txt) if txt else {}
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "json_schema", "model": model, "raw": txt, "out": out})
            return out
        except Exception as e1:
            self._log({"phase": "json_schema", "model": model, "error": str(e1)})

        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
                response_format={"type": "json_object"},
            )
            txt = (resp.choices[0].message.content or "").strip()
            data = json.loads(txt) if txt else {}
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "json_object", "model": model, "raw": txt, "out": out})
            return out
        except Exception as e2:
            self._log({"phase": "json_object", "model": model, "error": str(e2)})

        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Output ONLY one JSON object with key 'answer'."},
                    {"role": "user",   "content": user},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1.0,
                stream=False,
            )
            txt = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            data = json.loads(m.group(0)) if m else {"answer": txt}
            out = self._force_plain_json(data, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "raw": txt, "out": out})
            return out
        except Exception as e3:
            out = self._force_plain_json({"answer": ""}, max_answer_words)
            self._log({"phase": "regex_fallback", "model": model, "error": str(e3), "out": out})
            return out

    def _is_blank_or_unknown(self, s) -> bool:
        """
        Check if answer is blank or a placeholder.
        """
        if s is None:
            return True
        if not isinstance(s, str):
            s = str(s)
        t = s.strip().strip('"').strip("'")
        if not t:
            return True
        bad = {"no answer", "none", "null", "n/a", "unknown"}
        return t.lower() in bad

    def answer(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str,
        relation_block: str,
        max_answer_words: int = 12,
        include_graph_info: bool = False,
    ) -> str:
        """
        Return plain-text short answer for comparison with gold.
        Retries up to max_attempts if answer is blank or a placeholder (No answer/None/N/A/unknown).
        """
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)

        system_prompt = (
            "You are a QA agent."
            f"Your role is: {agent_role}."
            f"Your way of thinking and acting is as follows: {agent_prompt}."
            " Given a question and context, output ONLY one JSON object:\n"
            '{"answer": "<short factual answer>"}\n'
            "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
            "- NEVER explain. NEVER return empty. No sentences or verbs."
            f"- Keep the answer ≤ {max_answer_words} words.\n"
            "Here are the rules you must **STRICTLY** follow:"
            "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
            "2. If the question is yes/no, respond strictly with yes or no only."
            "3. For year ranges, never use hyphens; instead, use “from XXXX to YYYY” or “XXXX until YYYY”."
            "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
            "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
            "6. You must output an answer no less than one word, never return empty. That means you can't output empty spaces or punctuation only."
        )

        graph_section = ""
        if include_graph_info and (entity_block or relation_block):
            graph_section = (
                f"ENTITIES:\n{entity_block}\n\n"
                f"RELATIONS:\n{relation_block}\n\n"
            )

        user_prompt = (
            "Please act as Role A and answer the question based on the context."
            f"CONTEXT:\n{context}\n\n"
            f"{graph_section}"
            f"QUESTION:\n{question}\n\n"
            "Return ONLY one JSON object with the key 'answer'."
            "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
            "If you want to output an answer with no semantics, that's not allowed. Try your best to give a meaningful answer."
        )

        max_attempts = 1
        last_raw = ""
        last_out: Dict[str, Any] = {}

        for attempt in range(1, max_attempts + 1):
            data = self.ask_json(model, system_prompt, user_prompt, max_answer_words=max_answer_words)
            last_out = data if isinstance(data, dict) else {}
            ans = self._canon_text(last_out.get("answer", "")) if isinstance(last_out, dict) else ""
            last_raw = last_out.get("_raw_answer", "") if isinstance(last_out, dict) else ""

            if not self._is_blank_or_unknown(ans):
                self._log({
                    "phase": "final_answer",
                    "model": model,
                    "agent_id": agent_id,
                    "attempt": attempt,
                    "answer": ans,
                    "raw_answer": last_raw
                })
                return ans

            self._log({
                "phase": "retry_answer_blank_or_unknown",
                "model": model,
                "agent_id": agent_id,
                "attempt": attempt,
                "reason": "blank_or_unknown",
                "got": (ans or "").strip()
            })

        fallback = "No answer"
        # print(f"[Warn] Agent {agent_id} all {max_attempts} attempts got blank/unknown answer, use fallback '{fallback}'")
        self._log({
            "phase": "final_answer_fallback",
            "model": model,
            "agent_id": agent_id,
            "attempt": max_attempts,
            "answer": fallback,
            "raw_answer": last_raw
        })
        return fallback

    async def ask_json_async(self, model: str, system: str, user: str, max_answer_words: int = 20) -> Dict[str, Any]:
        """
        Run synchronous ask_json in thread pool for async interface.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.ask_json(model, system, user, max_answer_words)
        )

    async def answer_async(
        self,
        agent_id: str,
        agent_role: str,
        agent_prompt: str,
        question: str,
        context: str,
        entity_block: str,
        relation_block: str,
        max_answer_words: int = 12,
        include_graph_info: bool = False,
    ) -> str:
        if not self.available():
            raise RuntimeError("Together client not available (no key or import failure).")

        model = self.agent_models.get(agent_id, self.default_model)

        system_prompt = (
            "You are a QA agent."
            f"Your role is: {agent_role}."
            f"Your way of thinking and acting is as follows: {agent_prompt}."
            " Given a question and context, output ONLY one JSON object:\n"
            '{"answer": "<short factual answer>"}\n'
            "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
            "- NEVER explain. NEVER return empty. No sentences or verbs."
            f"- Keep the answer ≤ {max_answer_words} words.\n"
            "Here are the rules you must **STRICTLY** follow:"
            "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
            "2. If the question is yes/no, respond strictly with yes or no only."
            "3. For year ranges, never use hyphens; instead, use “from XXXX to YYYY” or “XXXX until YYYY”."
            "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
            "5. One way or another, you must return your best guess, and the final answer must be one JSON object {\"answer\": \"<short factual answer>\"}."
            "6. You MUST NOT output any of: unknown, N/A, none, null, or placeholders. If uncertain, choose the single best-supported entity from the context."
        )

        graph_section = ""
        if include_graph_info and (entity_block or relation_block):
            graph_section = (
                f"ENTITIES:\n{entity_block}\n\n"
                f"RELATIONS:\n{relation_block}\n\n"
            )

        user_prompt = (
            "Please act as Role A and answer the question based on the context."
            f"CONTEXT:\n{context}\n\n"
            f"{graph_section}"
            f"QUESTION:\n{question}\n\n"
            "Return ONLY one JSON object with the key 'answer'."
            "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
            "Do NOT output unknown/N/A/none/null or any placeholder; if uncertain, pick the best-supported entity from the context."
        )

        max_attempts = 1
        last_raw = ""
        last_out: Dict[str, Any] = {}

        for attempt in range(1, max_attempts + 1):
            data = await self.ask_json_async(model, system_prompt, user_prompt, max_answer_words=max_answer_words)
            last_out = data if isinstance(data, dict) else {}
            ans = self._canon_text(last_out.get("answer", "")) if isinstance(last_out, dict) else ""
            last_raw = last_out.get("_raw_answer", "") if isinstance(last_out, dict) else ""

            if not self._is_blank_or_unknown(ans):
                self._log({
                    "phase": "final_answer_async",
                    "model": model,
                    "agent_id": agent_id,
                    "attempt": attempt,
                    "answer": ans,
                    "raw_answer": last_raw
                })
                return ans

            self._log({
                "phase": "retry_answer_blank_or_unknown_async",
                "model": model,
                "agent_id": agent_id,
                "attempt": attempt,
                "reason": "blank_or_unknown",
                "got": (ans or "").strip()
            })

        fallback = "No answer"
        # print(f"[Warn] Agent {agent_id} all {max_attempts} attempts got blank/unknown answer, use fallback '{fallback}'")
        self._log({
            "phase": "final_answer_fallback_async",
            "model": model,
            "agent_id": agent_id,
            "attempt": max_attempts,
            "answer": fallback,
            "raw_answer": last_raw
        })
        return fallback

    async def answer_batch_async(self, jobs: Iterable[Dict[str, Any]], concurrency: int = 8) -> List[str]:
        """
        Run multiple answer_async calls concurrently.
        jobs: iterable of dicts, each containing answer_async kwargs:
            {
              "agent_id": ..., "agent_role": ..., "agent_prompt": ...,
              "question": ..., "context": ..., "entity_block": "", "relation_block": "",
              "max_answer_words": 12
            }
        concurrency: max concurrent requests
        """
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        async def _one(job: Dict[str, Any]) -> str:
            async with sem:
                try:
                    return await self.answer_async(**job)
                except Exception as e:
                    print(f"[LLM] answer_async failed for {job.get('agent_id','?')}: {e}")
                    return "No answer"

        tasks = [asyncio.create_task(_one(j)) for j in jobs]
        return await asyncio.gather(*tasks, return_exceptions=False)
