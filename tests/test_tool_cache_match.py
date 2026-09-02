"""Correctness gate for engine-cache tool injection.

Flow:
  1. Send each prompt to the server (no cache) — baseline. Capture tool results.
  2. POST captured tool results to /v1/cache-tool-output.
  3. Send the same prompts again — engine cache should hit and inject.

A prompt PASSES phase 3 when both hold:
  - injected:  the answer came back in one call, with no client-side tool
               round-trip (rounds == 0). This is what injection buys us.
  - grounded:  the answer reflects the cached tool output — the cached
               temperature and/or condition appear in the text.

Exact string equality against the baseline is NOT the criterion. The model is
not bitwise reproducible, and "rollback" and "append" injection deliberately
leave different KV state, so identical wording is not expected. Exact matches
are still counted and reported, but only as an observation.

Usage:
  python tests/test_tool_cache_match.py \
      --api-base-url http://0.0.0.0:8000/v1 \
      --model openai/gpt-oss-20b
"""
import argparse
import asyncio
import json
import re
import sys
import importlib
from pathlib import Path

import requests
from openai import AsyncOpenAI

# Import shared tools module, avoiding collision with tests/tools/.
# Use this repo's copy so the gate does not depend on the older ../spec-vllm tree.
_TOOLS_PATH = (Path(__file__).resolve().parent.parent
               / "spec-tools/experiments/shared/tools.py")
_spec = importlib.util.spec_from_file_location("shared_tools", _TOOLS_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
get_weather_tools = _mod.get_weather_tools
get_weather_tool_prompts = _mod.get_weather_tool_prompts


def parse_tool_output(text):
    """Pull (temp, condition) out of "It's 92 degrees Fahrenheit and sunny in X."."""
    temp = re.search(r"It's\s+(\d+)\s+degrees", text or "")
    cond = re.search(r"\band\s+(sunny|cloudy|rainy|windy)\b", text or "")
    return (temp.group(1) if temp else None,
            cond.group(1) if cond else None)


def check_grounded(output, temp, condition):
    """Does the answer reflect the cached tool output?

    The model may reformat ("92 °F") or convert units, so the temperature and
    the condition are checked independently and either one counts.
    """
    text = (output or "").lower()
    saw_temp = bool(temp) and re.search(rf"\b{re.escape(temp)}\b", text) is not None
    saw_cond = bool(condition) and condition in text
    return saw_temp, saw_cond


async def run_prompt(client, model, prompt, tool_defs, tools):
    """Send prompt, handle tool call loop. Return (output, tool_results)."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant that may decide to call tools."},
        {"role": "user", "content": prompt},
    ]

    response = await client.chat.completions.create(
        model=model, messages=messages, tools=tool_defs,
        tool_choice="auto", max_completion_tokens=1024, temperature=0,
    )

    tool_results = []  # (name, params, result_str)
    round_trip = 0

    while (response.choices[0].finish_reason == "tool_calls"
           and response.choices[0].message.content is None):
        tc = response.choices[0].message.tool_calls[0]
        tool_name = tc.function.name
        tool_impl = next((t for t in tools if t.name == tool_name), None)
        if not tool_impl:
            break
        tool_args = json.loads(tc.function.arguments)
        round_trip += 1
        result_str = tool_impl.call(**tool_args)
        tool_results.append({"name": tool_name, "params": tool_args, "output": result_str})
        print(f"      [round-trip {round_trip}] tool={tool_name} args={tool_args}")

        response = await client.chat.completions.create(
            model=model,
            messages=[
                *messages,
                {"role": "assistant", "tool_calls": response.choices[0].message.tool_calls},
                {"role": "tool", "content": result_str, "tool_call_id": tc.id, "name": tool_name},
            ],
            tools=tool_defs, tool_choice="auto",
            max_completion_tokens=1024, temperature=0,
        )

    output = response.choices[0].message.content
    finish_reason = response.choices[0].finish_reason
    has_tool_calls = bool(response.choices[0].message.tool_calls)
    return output, tool_results, finish_reason, has_tool_calls


async def main(args):
    client = AsyncOpenAI(api_key="dummy", base_url=args.api_base_url)
    tools = get_weather_tools()
    tool_defs = [t.get_tool_definition("llama-3.1") for t in tools]
    prompts = get_weather_tool_prompts()
    if args.num_prompts:
        prompts = prompts[:args.num_prompts]

    # Remove randomness from tool execution
    for t in tools:
        t.delay = 0

    # --- Phase 1: Baseline (no cache) ---
    print("=== Phase 1: Baseline (temp=0, no cache) ===")
    baseline = {}
    cached_for = {}  # prompt -> the tool output that phase 2 will cache
    all_tool_results = []
    for prompt in prompts:
        output, tool_results, fr, has_tc = await run_prompt(client, args.model, prompt, tool_defs, tools)
        baseline[prompt] = output
        if tool_results:
            cached_for[prompt] = tool_results[0]["output"]
        all_tool_results.extend(tool_results)
        tc_str = f" (tool: {tool_results[0]['name']})" if tool_results else ""
        print(f"  {prompt[:60]}{tc_str}")
        print(f"    -> {(output or '(none)')[:100]}")

    # --- Phase 2: Populate cache with baseline's exact tool results ---
    print(f"\n=== Phase 2: POST {len(all_tool_results)} tool results to cache ===")
    cache_url = f"{args.api_base_url.rstrip('/')}/cache-tool-output"
    payload = [{"name": r["name"], "params": r["params"],
                "output": r["output"], "keep_alive": 600}
               for r in all_tool_results]
    resp = requests.post(cache_url, json=payload)
    print(f"  Status: {resp.status_code}")

    # --- Phase 3: Engine cache (same prompts, temp=0) ---
    print("\n=== Phase 3: Engine cache (temp=0, cache populated) ===")
    passed = 0
    failed = []
    exact_matches = 0
    for prompt in prompts:
        output, tool_results, fr, has_tc = await run_prompt(client, args.model, prompt, tool_defs, tools)
        rounds = len(tool_results)
        temp, condition = parse_tool_output(cached_for.get(prompt, ""))
        saw_temp, saw_cond = check_grounded(output, temp, condition)

        injected = (rounds == 0)
        grounded = saw_temp or saw_cond
        ok = injected and grounded
        if ok:
            passed += 1
        else:
            reason = ("no injection: fell back to a client round-trip"
                      if not injected else
                      f"not grounded: cached temp={temp} condition={condition} "
                      f"absent from the answer")
            failed.append((prompt, reason, output))
        if output == baseline[prompt]:
            exact_matches += 1

        signals = (f"injected={'Y' if injected else 'N'} "
                   f"temp={'Y' if saw_temp else '-'} "
                   f"cond={'Y' if saw_cond else '-'}")
        print(f"  [{'PASS' if ok else 'FAIL'}] {prompt[:52]:52s} "
              f"{signals}  (finish={fr}, rounds={rounds})")

    print(f"\n=== Gate: {passed}/{len(prompts)} passed ===")
    for prompt, reason, output in failed:
        print(f"  FAIL {prompt[:60]}")
        print(f"       {reason}")
        print(f"       got: {(output or '(none)')[:200]}")
    print(f"\n(informational) byte-identical to baseline: "
          f"{exact_matches}/{len(prompts)} — not a pass criterion; "
          f"the model is not bitwise reproducible.")
    return 0 if passed == len(prompts) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base-url", default="http://0.0.0.0:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-prompts", type=int, default=None)
    sys.exit(asyncio.run(main(parser.parse_args())))
