"""Test that engine-cache injection produces identical output to baseline at temp=0.

Flow:
  1. Send each prompt to the server (no cache) — baseline. Capture tool results.
  2. POST captured tool results to /v1/cache-tool-output.
  3. Send the same prompts again — engine cache should hit, inject, and produce
     identical final output.

Usage:
  python tests/test_tool_cache_match.py \
      --api-base-url http://0.0.0.0:8000/v1 \
      --model openai/gpt-oss-20b
"""
import argparse
import asyncio
import json
import sys
import importlib

import requests
from openai import AsyncOpenAI

# Import shared tools module, avoiding collision with tests/tools/
_spec = importlib.util.spec_from_file_location(
    "shared_tools",
    "/pscratch/sd/p/prajwal/SpecDec/spec-vllm/spec-tools/experiments/shared/tools.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
get_weather_tools = _mod.get_weather_tools
get_weather_tool_prompts = _mod.get_weather_tool_prompts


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
    all_tool_results = []
    for prompt in prompts:
        output, tool_results, fr, has_tc = await run_prompt(client, args.model, prompt, tool_defs, tools)
        baseline[prompt] = output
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
    matches = 0
    mismatches = 0
    for prompt in prompts:
        output, tool_results, fr, has_tc = await run_prompt(client, args.model, prompt, tool_defs, tools)
        bl = baseline[prompt]
        match = (output == bl)
        if match:
            matches += 1
            status = "MATCH"
        else:
            mismatches += 1
            status = "DIFF"
            if tool_results:
                status += f" ({len(tool_results)} round-trips)"

        print(f"  [{status}] {prompt[:60]}  (finish={fr}, has_tc={has_tc}, rounds={len(tool_results)})")
        if not match:
            print(f"    BL: {(bl or '(none)')}")
            print(f"    EC: {(output or '(none)')}")

    print(f"\n=== Results: {matches} match, {mismatches} diff out of {len(prompts)} ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base-url", default="http://0.0.0.0:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-prompts", type=int, default=None)
    asyncio.run(main(parser.parse_args()))
