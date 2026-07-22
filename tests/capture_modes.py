"""Capture baseline + engine-cache outputs (with lengths) for ONE injection mode.

The injection mode is a server-launch setting, so this script is run once per
server. It records, per prompt:
  - baseline: the natural multi-turn answer (cache empty -> no injection)
  - ec:       the engine-cache (injected) answer

…each with content, char/word counts, and completion_tokens. Pair two of these
JSON files (rollback + append) with report_modes.py for a 3-way comparison.

Usage:
  python tests/capture_modes.py \
      --api-base-url http://0.0.0.0:8000/v1 \
      --model openai/gpt-oss-20b \
      --mode rollback --out /tmp/rollback.json
"""
import argparse
import asyncio
import importlib.util
import json
import random

import requests
from openai import AsyncOpenAI

# Shared tools module (same one the match test uses).
_spec = importlib.util.spec_from_file_location(
    "shared_tools",
    "/pscratch/sd/p/prajwal/SpecDec/spec-vllm/spec-tools/experiments/shared/tools.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
get_weather_tools = _mod.get_weather_tools
get_weather_tool_prompts = _mod.get_weather_tool_prompts


def _record(response, rounds):
    """Build a record from the final response of a prompt."""
    msg = response.choices[0].message
    content = msg.content or ""
    usage = response.usage
    return {
        "content": content,
        "chars": len(content),
        "words": len(content.split()),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "finish_reason": response.choices[0].finish_reason,
        "has_tc": bool(msg.tool_calls),
        "rounds": rounds,
    }


async def run_prompt(client, model, prompt, tool_defs, tools):
    """Run a prompt to completion, executing tools client-side if needed.

    For baseline (no cache) this does the full 2-turn flow. For engine-cache
    the injected content arrives in the first response, so the loop exits
    immediately and no client-side tool call happens.
    """
    messages = [
        {"role": "system",
         "content": "You are a helpful assistant that may decide to call tools."},
        {"role": "user", "content": prompt},
    ]
    response = await client.chat.completions.create(
        model=model, messages=messages, tools=tool_defs,
        tool_choice="auto", max_completion_tokens=1024, temperature=0,
    )
    tool_results = []
    rounds = 0
    while (response.choices[0].finish_reason == "tool_calls"
           and response.choices[0].message.content is None):
        tc = response.choices[0].message.tool_calls[0]
        tool_name = tc.function.name
        tool_impl = next((t for t in tools if t.name == tool_name), None)
        if not tool_impl:
            break
        tool_args = json.loads(tc.function.arguments)
        rounds += 1
        result_str = tool_impl.call(**tool_args)
        tool_results.append(
            {"name": tool_name, "params": tool_args, "output": result_str})
        response = await client.chat.completions.create(
            model=model,
            messages=[
                *messages,
                {"role": "assistant",
                 "tool_calls": response.choices[0].message.tool_calls},
                {"role": "tool", "content": result_str,
                 "tool_call_id": tc.id, "name": tool_name},
            ],
            tools=tool_defs, tool_choice="auto",
            max_completion_tokens=1024, temperature=0,
        )
    return _record(response, rounds), tool_results


async def main(args):
    # The weather tool (tools.py) draws random temp/condition with no seed,
    # so two separate server runs would cache DIFFERENT data and could not be
    # compared. Seed the global RNG so Phase 1 produces identical tool outputs
    # across mode runs; Phase 3 (injection) does not call the tool.
    random.seed(args.tool_seed)

    client = AsyncOpenAI(api_key="dummy", base_url=args.api_base_url)
    tools = get_weather_tools()
    tool_defs = [t.get_tool_definition("llama-3.1") for t in tools]
    prompts = get_weather_tool_prompts()
    if args.num_prompts:
        prompts = prompts[:args.num_prompts]
    for t in tools:
        t.delay = 0  # deterministic tool execution

    records = {}
    all_tool_results = []

    print(f"=== Phase 1: baseline (mode={args.mode}, cache empty) ===")
    for prompt in prompts:
        rec, tr = await run_prompt(client, args.model, prompt, tool_defs, tools)
        records[prompt] = {"baseline": rec}
        all_tool_results.extend(tr)
        print(f"  [{rec['chars']:5d} ch] {prompt[:55]}")

    print(f"\n=== Phase 2: POST {len(all_tool_results)} tool results ===")
    cache_url = f"{args.api_base_url.rstrip('/')}/cache-tool-output"
    payload = [{"name": r["name"], "params": r["params"],
                "output": r["output"], "keep_alive": 600}
               for r in all_tool_results]
    resp = requests.post(cache_url, json=payload)
    print(f"  Status: {resp.status_code}")

    print(f"\n=== Phase 3: engine cache (mode={args.mode}, injected) ===")
    for prompt in prompts:
        rec, _ = await run_prompt(client, args.model, prompt, tool_defs, tools)
        records[prompt]["ec"] = rec
        print(f"  [{rec['chars']:5d} ch] {prompt[:55]}")

    out = {"mode": args.mode, "model": args.model, "records": records}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {len(records)} records to {args.out} (mode={args.mode})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api-base-url", default="http://0.0.0.0:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--mode", required=True, help="Label for this run, e.g. rollback")
    p.add_argument("--out", required=True, help="Output JSON path")
    p.add_argument("--num-prompts", type=int, default=None)
    p.add_argument("--tool-seed", type=int, default=0,
                   help="Seed for the tool's RNG; keep identical across modes "
                        "so both inject the same cached tool output.")
    asyncio.run(main(p.parse_args()))
