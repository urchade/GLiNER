import asyncio

from gliner.streaming import AsyncStreamingEngine


class EchoModel:
    def _run_session_items_batched(self, requests, return_exceptions):
        return [[{"text": request["text"]}] for request in requests]


def test_batch_that_is_not_full_runs_when_the_wait_times_out():
    async def run():
        engine = AsyncStreamingEngine(EchoModel(), batch_wait_timeout_ms=1.0)
        outputs = [
            await asyncio.wait_for(engine.append("session", text, ["person"]), timeout=5) for text in ("Hello", "world")
        ]
        await engine.close()
        return outputs

    assert asyncio.run(run()) == [[{"text": "Hello"}], [{"text": "world"}]]
