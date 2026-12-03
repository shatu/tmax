"""Unit tests for Vanillux2Agent's LLM call path (no server needed).

uv run python -m unittest Vanillux2Agent.test_agent
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from Vanillux2Agent import agent as agent_mod
from Vanillux2Agent.agent import Vanillux2Agent

API = "http://server:8000/v1"


class DPRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        agent_mod._DP_ACTIVE_TRIALS.clear()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def agent(self):
        return Vanillux2Agent(logs_dir=Path(self.tmp.name), model_name="openai/m", api_base=API)

    async def test_trial_turns_share_one_rank_and_trials_spread(self):
        with patch.dict(os.environ, {"EVAL_DP_SIZE": "2"}):
            a, b, c = self.agent(), self.agent(), self.agent()
            for ag in (a, b, c):
                ag._acquire_dp_rank()
            self.assertEqual(sorted([a._dp_rank, b._dp_rank, c._dp_rank]), [0, 0, 1])
            with patch.object(agent_mod.litellm, "acompletion", new_callable=AsyncMock) as call:
                for _ in range(3):
                    await a._query_with_retry("openai/m", [])
                await b._query_with_retry("openai/m", [])
            ranks = [kw.kwargs["extra_headers"]["X-Data-Parallel-Rank"] for kw in call.await_args_list]
            self.assertEqual(ranks[:3], [str(a._dp_rank)] * 3)
            self.assertEqual(ranks[3], str(b._dp_rank))
            # A finished trial frees its slot for the next one.
            freed = a._dp_rank
            a._release_dp_rank()
            d = self.agent()
            d._acquire_dp_rank()
            self.assertEqual(d._dp_rank, freed)

    async def test_no_header_without_dp(self):
        with patch.dict(os.environ, {"EVAL_DP_SIZE": "1"}):
            ag = self.agent()
            ag._acquire_dp_rank()
            with patch.object(agent_mod.litellm, "acompletion", new_callable=AsyncMock) as call:
                await ag._query_with_retry("openai/m", [])
            self.assertNotIn("extra_headers", call.await_args.kwargs)
            self.assertEqual(call.await_args.kwargs["api_base"], API)

    async def test_run_releases_rank_on_error(self):
        with patch.dict(os.environ, {"EVAL_DP_SIZE": "2"}):
            ag = self.agent()
            with patch.object(agent_mod.litellm, "acompletion", new=AsyncMock(side_effect=agent_mod.ABORT_EXCEPTIONS[1]("x", "openai", "m"))):
                with self.assertRaises(agent_mod.ABORT_EXCEPTIONS[1]):
                    await ag.run("do it", environment=None, context=_Ctx())
            self.assertEqual(agent_mod._DP_ACTIVE_TRIALS[API], [0, 0])


class _Ctx:
    cost_usd = n_input_tokens = n_output_tokens = None


if __name__ == "__main__":
    unittest.main()
