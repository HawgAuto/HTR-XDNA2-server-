#!/usr/bin/env python3
"""
Unit tests for model-agnostic ChatProtocol & StreamingResponseParser
covering Spark-X2.6 (synthetic HF dir), plus LFM3, LFM3-Omni, d1-Omni,
Inkling-2-Mini, and Qwen4 (when installed locally).

CPU-only — never touches NPU or GPU.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chat_protocol import (  # noqa: E402
    ChatProtocol,
    StreamingResponseParser,
    build_chat_prompt,
    parse_tool_call_xml,
)


SPARK_X26_TEMPLATE = r'''{%- set enable_thinking = enable_thinking | default(true) %}
{%- set reasoning_instructions = '' %}
{%- if enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('high') %}
    {%- if resolved_reasoning_effort not in ('high', 'low') %}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}
    {%- endif %}
    {%- set reasoning_instructions = '\nNow the system is invoked with `thinking_effort=' ~ resolved_reasoning_effort ~ '`.' %}
{%- endif %}
{{- '<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.' + reasoning_instructions }}
{%- if tools %}
    {{- '\n\n<tools>' }}
    {%- for tool in tools %}
        {{- '\n' + (tool.function | tojson(separators=(',', ':'))) }}
    {%- endfor %}
    {{- '\n</tools>' }}
{%- endif %}
{{- '<｜end▁of▁sentence｜>' }}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<｜start▁of▁sentence｜><|User|>' + message.content + '<｜end▁of▁sentence｜>' }}
    {%- elif message.role == "assistant" %}
        {{- '<｜start▁of▁sentence｜><|Bot|></think>' + (message.content or '') + '<｜end▁of▁sentence｜>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<｜start▁of▁sentence｜><|Bot|>' }}
    {%- if enable_thinking %}
        {{- '<think>' }}
    {%- else %}
        {{- '</think>' }}
    {%- endif %}
{%- endif %}'''


def _make_dummy_tokenizer(vocab_tokens: list[str]) -> Tokenizer:
    vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
    vocab.setdefault("[UNK]", len(vocab))
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return tok


def _dummy_embed(ids: list[int]) -> np.ndarray:
    return np.zeros((len(ids), 16), dtype=np.float32)


class TestChatProtocolSynthetic(unittest.TestCase):
    def test_spark_x26_protocol_and_thinking_switch(self):
        vocab = [
            "<｜start▁of▁sentence｜>",  # 0 (BOS)
            "<｜end▁of▁sentence｜>",    # 1 (EOS)
            "<pad>",                    # 2 (PAD)
            "<|System|>",
            "<|User|>",
            "<|Bot|>",
            "<think>",
            "</think>",
            "hello",
            "world",
        ]
        tok = _make_dummy_tokenizer(vocab)
        with tempfile.TemporaryDirectory() as td:
            tok.save(os.path.join(td, "tokenizer.json"))
            with open(os.path.join(td, "chat_template.jinja"), "w", encoding="utf-8") as f:
                f.write(SPARK_X26_TEMPLATE)
            with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2}, f)
            with open(os.path.join(td, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "bos_token": "<｜start▁of▁sentence｜>",
                    "eos_token": "<｜end▁of▁sentence｜>",
                    "pad_token": "<pad>",
                }, f)

            proto = ChatProtocol.from_model_dir(td)
            self.assertEqual(proto.template_source, "chat_template.jinja")
            self.assertEqual(proto.bos_id, 0)
            self.assertEqual(proto.eos_id, 1)
            self.assertEqual(proto.pad_id, 2)
            self.assertEqual(proto.stop_ids, {1})
            self.assertEqual(proto.stop_ids_for_mode("text"), {1})
            self.assertNotIn(124895, proto.stop_ids)
            self.assertNotIn(124900, proto.stop_ids)

            tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    },
                },
            }]
            msgs = [{"role": "user", "content": "hello"}]

            # Default: thinking enabled, effort=high
            prep_def = build_chat_prompt(msgs, tok, _dummy_embed, tools=tools, protocol=proto)
            self.assertTrue(prep_def.started_in_thinking)
            self.assertIn("thinking_effort=high", prep_def.prompt_text)
            self.assertTrue(prep_def.prompt_text.endswith("<|Bot|><think>"))
            self.assertIn('"name":"get_weather"', prep_def.prompt_text)

            # Low effort
            prep_low = build_chat_prompt(
                msgs, tok, _dummy_embed, enable_thinking=True, reasoning_effort="low", protocol=proto
            )
            self.assertTrue(prep_low.started_in_thinking)
            self.assertIn("thinking_effort=low", prep_low.prompt_text)

            # Thinking disabled
            prep_off = build_chat_prompt(msgs, tok, _dummy_embed, enable_thinking=False, protocol=proto)
            self.assertFalse(prep_off.started_in_thinking)
            self.assertTrue(prep_off.prompt_text.endswith("<|Bot|></think>"))
            self.assertNotIn("thinking_effort=", prep_off.prompt_text)

    def test_tokenizer_config_inline_template(self):
        vocab = ["<bos>", "<eos>", "<|eot_id|>", "hi"]
        tok = _make_dummy_tokenizer(vocab)
        with tempfile.TemporaryDirectory() as td:
            tok.save(os.path.join(td, "tokenizer.json"))
            with open(os.path.join(td, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "bos_token": {"content": "<bos>"},
                    "eos_token": {"content": "<eos>"},
                    "chat_template": "{{ bos_token }}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}{{ eos_token }}",
                }, f)
            proto = ChatProtocol.from_model_dir(td)
            self.assertEqual(proto.template_source, "tokenizer_config.json")
            self.assertEqual(proto.bos_id, 0)
            self.assertEqual(proto.stop_ids, {1, 2})
            prep = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, protocol=proto)
            self.assertEqual(prep.prompt_text, "<bos>user:hi<eos>")
            self.assertFalse(prep.started_in_thinking)

    def test_tool_call_parsers_and_streaming(self):
        schemas = {"get_weather": {"city": {"type": "string"}, "days": {"type": "integer"}}}

        # 1. LFM3 / Qwen XML format
        tc_xml = parse_tool_call_xml(
            "<function=get_weather><parameter=city>Austin</parameter><parameter=days>3</parameter></function>",
            schemas,
        )
        self.assertIsNotNone(tc_xml)
        self.assertEqual(tc_xml["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc_xml["function"]["arguments"]), {"city": "Austin", "days": 3})

        # 2. Spark-X2.6 / GLM arg_key/arg_value format
        tc_spark = parse_tool_call_xml(
            "get_weather<arg_key>city</arg_key><arg_value>Austin</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>",
            schemas,
        )
        self.assertIsNotNone(tc_spark)
        self.assertEqual(tc_spark["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc_spark["function"]["arguments"]), {"city": "Austin", "days": 3})

        # 3. Zero-arg Spark/GLM format
        tc_zero = parse_tool_call_xml("get_current_time", schemas)
        self.assertIsNotNone(tc_zero)
        self.assertEqual(tc_zero["function"]["name"], "get_current_time")
        self.assertEqual(json.loads(tc_zero["function"]["arguments"]), {})

        # 4. JSON format
        tc_json = parse_tool_call_xml('{"name": "get_weather", "arguments": {"city": "Austin", "days": 2}}', schemas)
        self.assertIsNotNone(tc_json)
        self.assertEqual(json.loads(tc_json["function"]["arguments"]), {"city": "Austin", "days": 2})

        # 5. 1-character streaming across <think>, Spark <tool_call>, and special stop tokens
        stream = (
            "Checking weather...</think>\n"
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Austin</arg_value>"
            "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
            "<｜end▁of▁sentence｜>"
        )
        parser = StreamingResponseParser(started_in_thinking=True, tool_schemas=schemas)
        for ch in stream:
            parser.feed(ch)
        parser.finish()
        self.assertEqual(parser.full_reasoning, "Checking weather...")
        self.assertEqual(parser.full_content, "")
        self.assertEqual(len(parser.all_tool_calls), 1)
        self.assertEqual(parser.all_tool_calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(parser.all_tool_calls[0]["function"]["arguments"]),
            {"city": "Austin", "days": 3},
        )


class TestChatProtocolInstalledCheckpoints(unittest.TestCase):
    """Validates ChatProtocol against real local model directories when present."""

    def _model_dir(self, name: str) -> str | None:
        for base in ("/path/to/xdna-engine/models", "/path/to/models", os.path.join(_REPO_ROOT, "models")):
            cand = os.path.join(base, name)
            if os.path.isfile(os.path.join(cand, "tokenizer.json")):
                return cand
        return None

    def test_lfm3_1_7b(self):
        d = self._model_dir("LFM3-1.7B")
        if not d:
            self.skipTest("LFM3-1.7B not installed")
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        proto = ChatProtocol.from_model_dir(d, tokenizer=tok)
        self.assertEqual(proto.template_source, "chat_template.jinja")
        self.assertEqual(proto.bos_id, 124894)
        self.assertIn(124900, proto.stop_ids)
        self.assertIn(124895, proto.stop_ids)
        prep_on = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, enable_thinking=True, protocol=proto)
        prep_off = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, enable_thinking=False, protocol=proto)
        self.assertTrue(prep_on.started_in_thinking)
        self.assertFalse(prep_off.started_in_thinking)

    def test_lfm3_omni_2b(self):
        d = self._model_dir("LFM3-Omni-2B")
        if not d:
            self.skipTest("LFM3-Omni-2B not installed")
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        proto = ChatProtocol.from_model_dir(d, tokenizer=tok)
        self.assertEqual(proto.template_source, "builtin_lfm3_fallback")
        self.assertEqual(proto.bos_id, 124894)
        self.assertIn(125014, proto.stop_ids_for_mode("text"))
        self.assertNotIn(125014, proto.stop_ids_for_mode("interleaved"))
        self.assertEqual(set(proto.omni_placeholder_ids), {125029, 125030, 125031, 125032})
        self.assertIn(125015, proto.suppress_ids_for_mode("text", is_omni=True))
        prep = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, is_omni_model=True, protocol=proto)
        self.assertFalse(prep.started_in_thinking)

    def test_inkling2_mini(self):
        d = self._model_dir("Inkling-2-Mini-HTR-SO4")
        if not d:
            self.skipTest("Inkling-2-Mini-HTR-SO4 not installed")
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        proto = ChatProtocol.from_model_dir(d, tokenizer=tok)
        self.assertEqual(proto.template_source, "chat_template.jinja")
        self.assertIsNone(proto.bos_id)
        self.assertIn(200006, proto.stop_ids)
        prep = build_chat_prompt(
            [{"role": "user", "content": "hi"}], tok, _dummy_embed, reasoning_effort=0.5, protocol=proto
        )
        self.assertTrue(len(prep.token_ids) > 0)

    def test_qwen4(self):
        d = self._model_dir("Qwen4-35B-A3B-HTR-SO4")
        if not d:
            self.skipTest("Qwen4-35B-A3B-HTR-SO4 not installed")
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        proto = ChatProtocol.from_model_dir(d, tokenizer=tok)
        self.assertEqual(proto.template_source, "chat_template.jinja")
        self.assertIsNone(proto.bos_id)  # bos_token is None in tokenizer_config.json
        self.assertIn(248046, proto.stop_ids)
        self.assertIn(248044, proto.stop_ids)
        prep_on = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, enable_thinking=True, protocol=proto)
        prep_off = build_chat_prompt([{"role": "user", "content": "hi"}], tok, _dummy_embed, enable_thinking=False, protocol=proto)
        self.assertTrue(prep_on.started_in_thinking)
        self.assertFalse(prep_off.started_in_thinking)


if __name__ == "__main__":
    unittest.main(verbosity=2)
