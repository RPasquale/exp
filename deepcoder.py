import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import traceback
import uuid
from pathlib import Path
from typing import Callable, List, Literal

import verifiers as vf
from deepcoder_utils.data_utils import (
    load_and_map_deepcoder_subset as load_and_map_deepcoder_subset_utils,
)
from deepcoder_utils.legacy.utils import (
    BASE_IMPORTS,
    clean_code_main_block,
    compare_stdout_results,
    extract_code_from_model,
    generate_cb_wrapper_script,
    process_input_output,
)
from verifiers.types import ChatMessage, Messages, ProcessedOutputs, State

logger = logging.getLogger("verifiers.deepcoder")
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))


PYTHON_EXECUTABLE = sys.executable or "python"


def _extract_fn(text: str) -> str:
    extracted_code = extract_code_from_model(text)
    return clean_code_main_block(extracted_code)


class CodeBlockParser(vf.Parser):
    """Parser to extract code from model responses after ThinkParser processing."""

    def __init__(
        self,
        extract_fn: Callable[[str], str] = _extract_fn,
        parse_think_tags: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.extract_fn = extract_fn
        self.parse_think_tags = parse_think_tags

    def parse(self, text: str) -> str:
        if self.parse_think_tags:
            text = text.split("</think>")[-1]
        return self.extract_fn(text.strip())


async def _run_subprocess(
    cmd: list[str],
    *,
    stdin_data: str | None = None,
    timeout: int,
) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin_data is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(
                stdin_data.encode("utf-8") if stdin_data is not None else None
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        process.kill()
        await process.communicate()
        return 1, "", "timeout"

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    return process.returncode or 0, stdout, stderr


async def _run_standard_input(
    generated_code: str,
    inputs: List,
    outputs: List,
    timeout_per_test: int,
    workspace: Path,
) -> dict[int, bool | None]:
    script_path = workspace / f"tmp_{uuid.uuid4().hex}.py"
    script_path.write_text(generated_code, encoding="utf-8")
    results: dict[int, bool | None] = {}

    for i, (test_inputs, test_outputs) in enumerate(zip(inputs, outputs)):
        if isinstance(test_inputs, list):
            formatted_inputs = "\n".join(str(item) for item in test_inputs)
        else:
            formatted_inputs = str(test_inputs)
        if isinstance(test_outputs, list):
            expected_outputs = "\n".join(str(item) for item in test_outputs)
        else:
            expected_outputs = str(test_outputs)

        rc, stdout, stderr = await _run_subprocess(
            [PYTHON_EXECUTABLE, str(script_path)],
            stdin_data=f"{formatted_inputs}\n",
            timeout=timeout_per_test,
        )
        if rc == 0:
            results[i] = compare_stdout_results(stdout, expected_outputs)
        else:
            if stderr:
                logger.error(f"Test case {i} failed: {stderr}")
            results[i] = None

    try:
        script_path.unlink()
    except FileNotFoundError:
        pass
    return results


async def _run_func_call(
    generated_code: str,
    fn_name: str,
    inputs: List,
    outputs: List,
    timeout_per_test: int,
    workspace: Path,
) -> dict[int, bool | None]:
    results: dict[int, bool | None] = {}

    for i, (test_inputs, test_outputs) in enumerate(zip(inputs, outputs)):
        wrapper_script = generate_cb_wrapper_script(
            generated_code, fn_name, test_inputs
        )
        script_path = workspace / f"test_script_{i}_{uuid.uuid4().hex}.py"
        script_path.write_text(wrapper_script, encoding="utf-8")

        rc, stdout, stderr = await _run_subprocess(
            [PYTHON_EXECUTABLE, str(script_path)], timeout=timeout_per_test
        )
        if rc == 0:
            try:
                result = json.loads(stdout.strip())
            except json.JSONDecodeError:
                logger.error(f"JSON decode error on test {i}: {stdout}")
                results[i] = False
                continue

            if result.get("success", False):
                exec_outputs = result.get("result")
                if isinstance(exec_outputs, tuple):
                    exec_outputs = list(exec_outputs)

                tmp_result = exec_outputs == test_outputs
                if isinstance(test_outputs, list):
                    tmp_result = tmp_result or (exec_outputs == test_outputs[0])

                try:
                    if isinstance(exec_outputs[0], tuple):
                        exec_outputs = [list(x) for x in exec_outputs]
                        tmp_result = tmp_result or (exec_outputs == test_outputs[0])
                except Exception:  # pragma: no cover - defensive
                    pass

                results[i] = bool(tmp_result)
                if not results[i]:
                    logger.error(
                        f"Incorrect output on test {i}: expected {test_outputs}, got {exec_outputs}"
                    )
            else:
                logger.error(
                    f"Sandboxed function call failed for test {i}: {result.get('error', 'Unknown error')}"
                )
                results[i] = False
        else:
            if stderr:
                logger.error(f"Execution error on test {i}: {stderr}")
            results[i] = None

        try:
            script_path.unlink()
        except FileNotFoundError:
            pass

    return results


async def run_test_cases(
    generated_code: str,
    info: dict,
    timeout_per_test: int,
    workspace: Path,
) -> tuple[bool, dict[int, bool | None]]:
    full_code = f"{BASE_IMPORTS}\n{generated_code}"
    tests = info["tests"]
    inputs = []
    outputs = []
    for raw_inputs, raw_outputs in zip(tests["inputs"], tests["outputs"]):
        parsed_inputs = json.loads(raw_inputs)
        parsed_outputs = json.loads(raw_outputs)
        processed_inputs, processed_outputs = process_input_output(
            parsed_inputs, parsed_outputs
        )
        inputs.append(processed_inputs)
        outputs.append(processed_outputs)

    if info["fn_name"] == "":
        results = await _run_standard_input(
            full_code,
            inputs=inputs,
            outputs=outputs,
            timeout_per_test=timeout_per_test,
            workspace=workspace,
        )
    else:
        if info["subset"] == "lcbv5":
            inputs = [
                [json.loads(line) for line in test_inputs.split("\n")]
                for test_inputs in inputs
            ]
            outputs = [json.loads(output) for output in outputs]
        results = await _run_func_call(
            full_code,
            fn_name=info["fn_name"],
            inputs=inputs,
            outputs=outputs,
            timeout_per_test=timeout_per_test,
            workspace=workspace,
        )

    logger.debug(
        "Code execution results for subset %s (idx %s): %s",
        info.get("subset"),
        info.get("subset_idx"),
        results,
    )
    has_results = bool(results)
    all_correct = has_results and all(value is True for value in results.values())
    return all_correct, results


class DeepCoderEnv(vf.MultiTurnEnv):
    def __init__(self, **kwargs):
        super().__init__(max_turns=10, **kwargs)

    async def env_response(
        self, messages: Messages, state: State, **kwargs
    ) -> tuple[Messages, State]:
        # No tools; environment does not add messages.
        if self.message_type == "chat":
            return [], state
        return "", state

    async def setup_state(self, state: State, **kwargs) -> State:
        workspace = Path(tempfile.mkdtemp(prefix="deepcoder-local-"))
        state["_deepcoder_tmpdir"] = workspace
        state["_deepcoder_verified"] = False
        return await super().setup_state(state, **kwargs)

    async def is_completed(self, messages: Messages, state: State, **kwargs) -> bool:
        completed = await super().is_completed(messages, state, **kwargs)
        if not completed and isinstance(messages, list):
            last_message = messages[-1]
            if last_message.get("role") == "assistant" and not last_message.get(
                "tool_calls"
            ):
                completed = True

        if completed and not state.get("_deepcoder_verified", False):
            workspace = Path(state.get("_deepcoder_tmpdir", tempfile.gettempdir()))
            info = state.get("info") or {}
            reward = -1.0
            error = ""
            sandbox_cleanup_needed = workspace.exists()
            if info:
                parsed_answer = self.parser.parse_answer(messages)
                if parsed_answer:
                    state["deepcoder_parsed_answer"] = parsed_answer
                    timeout_per_test = getattr(self.rubric, "timeout_per_test", 60)
                    try:
                        all_correct, test_results = await run_test_cases(
                            parsed_answer,
                            info=info,
                            timeout_per_test=timeout_per_test,
                            workspace=workspace,
                        )
                        state["deepcoder_results"] = test_results
                        reward = 1.0 if all_correct else 0.0
                    except Exception as exc:
                        logger.error(
                            "Error for subset %s (idx %s): %r",
                            info.get("subset"),
                            info.get("subset_idx"),
                            exc,
                        )
                        logger.error(traceback.format_exc())
                        reward = 0.0
                        error = f"{repr(exc)}\n\n{traceback.format_exc()}"
                else:
                    reward = 0.0
                    error = "Failed to parse solution from model response."
            state["_deepcoder_verified"] = True
            state["deepcoder_reward"] = reward
            state["deepcoder_error"] = error

            if sandbox_cleanup_needed:
                shutil.rmtree(workspace, ignore_errors=True)
            state.pop("_deepcoder_tmpdir", None)
        return completed

    def process_env_results_vllm(self, *args, **kwargs) -> ProcessedOutputs:
        processed_outputs = super().process_env_results_vllm(*args, **kwargs)
        if -1.0 in processed_outputs.rewards:
            for i in range(len(processed_outputs.rewards)):
                processed_outputs.completion_mask[i] = [
                    0
                    for _ in range(len(processed_outputs.completion_ids[i]))
                ]
        return processed_outputs


class DeepCoderRubric(vf.Rubric):
    """
    Environment for DeepCoder coding problems with executable verification.
    """

    def __init__(
        self,
        parser: CodeBlockParser,
        timeout_per_test: int = 12,
        max_num_tests: int = 15,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.parser = parser
        self.timeout_per_test = timeout_per_test
        self.max_num_tests = max_num_tests
        self.add_reward_func(self.deepcoder_reward_func, 1.0)

    async def deepcoder_reward_func(
        self,
        completion: str | List[ChatMessage],
        state: State,
        **kwargs,
    ) -> float:
        reward = state.get("deepcoder_reward")
        if reward is None:
            return 0.0
        return float(reward)


def load_environment(
    ds_name: str = "agentica-org/DeepCoder-Preview-Dataset",
    subsets: list[Literal["primeintellect", "taco", "lcbv5", "codeforces"]] = [
        "primeintellect",
        "taco",
        "lcbv5",
    ],
    map_funcs: list[Literal["primeintellect", "taco", "lcbv5", "codeforces", "fares"]]
    | None = None,
    split: Literal["train", "test"] = "train",
    shuffle: bool = False,
    ds_num_proc: int = max(1, os.cpu_count() // 2),
    parse_think_tags: bool = True,
    timeout_per_test: int = 12,
    max_num_tests: int = 15,
    **kwargs,
) -> vf.Environment:
    dataset = load_and_map_deepcoder_subset_utils(
        ds_name,
        subsets=subsets,
        map_funcs=map_funcs,
        max_num_tests=max_num_tests,
        split=split,
        shuffle=shuffle,
        num_proc=ds_num_proc,
    )

    parser = CodeBlockParser(parse_think_tags=parse_think_tags)
    rubric = DeepCoderRubric(
        parser,
        timeout_per_test=timeout_per_test,
        max_num_tests=max_num_tests,
        **kwargs,
    )

    vf_env = DeepCoderEnv(
        dataset=dataset,
        parser=parser,
        rubric=rubric,
    )
    return vf_env
