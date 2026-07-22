VLLM_LOGGING_LEVEL=DEBUG vllm serve openai/gpt-oss-20b --async-scheduling --enable-chunked-prefill --max-num-batched-tokens 128 --enable-auto-tool-choice --tool-call-parser openai --enable-log-requests --enable-log-outputs --speculative-config '{"method": "tool_speculator", "tool_call_parser": "openai", "tool_stop_token_id": 200012}' | tee tool.out 2>&1 &

=== Wait for server to start ===

pushd $SCRATCH/SpecDec/spec-vllm/
HOST="http://nid001168.chn.perlmutter.nersc.gov:8000"  bash spec-api-test.bash
python examples/online_serving/openai_chat_completion_client_with_tools.py
popd
