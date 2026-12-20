"""Repeat the work-rate comparison with the model's cached, generated header."""

from pathlib import Path

from qwen9b_tsp_workrate_anchor_20261122 import HEADER_IDS, AnchorRunner, main


class CachedAnchorRunner(AnchorRunner):
    def _at_anchor(self, case, layer=None, delta=None, *, donor=None, capture=()):
        torch = self.torch
        step = -1
        states, receipt = {}, {}
        changed = False
        watched = set(capture)
        if layer is not None:
            watched.add(layer)
        move = delta.cuda().float() if delta is not None else None
        source = donor.cuda() if donor is not None else None
        gold, lure = (self.answer_ids(case, name) for name in ("gold", "lure"))
        boundary = len(HEADER_IDS)
        if gold[:boundary] != HEADER_IDS or lure[:boundary] != HEADER_IDS:
            raise RuntimeError("Canonical answers use a different header")

        def mark_step(_module, _args, kwargs):
            nonlocal step
            step += 1
            if 1 <= step <= boundary:
                ids = kwargs["input_ids"]
                if ids.shape != (1, 1) or int(ids[0, 0]) != HEADER_IDS[step - 1]:
                    raise RuntimeError("Cached generation did not emit the expected header")

        def read_logits(_module, _inputs, output):
            if step == boundary:
                logits = output.logits[0, -1].float()
                receipt["first_token_margin"] = float(
                    logits[gold[boundary]] - logits[lure[boundary]]
                )

        def on_block(_module, _inputs, output, *, block):
            nonlocal changed
            if step != boundary:
                return output
            h = output if torch.is_tensor(output) else output[0]
            at_anchor = h[0, -1]
            if block in capture:
                states[block] = at_anchor.detach().float().cpu()
            if block != layer:
                return output
            if changed:
                raise RuntimeError("Cached generation invoked the receiver twice")
            result = h.clone()
            proposed = source if source is not None else at_anchor.float() + move
            result[0, -1] = proposed.to(h.dtype)
            edited = result[0, -1].float()
            receipt["actual_norm"] = float((edited - at_anchor.float()).norm())
            if source is not None:
                receipt["exact_donor"] = bool(torch.equal(edited, source.float()))
            changed = True
            return result if torch.is_tensor(output) else (result, *output[1:])

        handles = [
            self.model.register_forward_pre_hook(mark_step, with_kwargs=True),
            self.model.register_forward_hook(read_logits),
        ]
        for block in watched:

            def hook(module, inputs, output, *, block=block):
                return on_block(module, inputs, output, block=block)

            handles.append(self.blocks[block].register_forward_hook(hook))
        try:
            generated = self.answer_only(case)
        finally:
            for handle in handles:
                handle.remove()
        if "first_token_margin" not in receipt or (layer is not None and not changed):
            raise RuntimeError("Cached generation did not reach the receiver")
        if set(states) != set(capture):
            raise RuntimeError("Cached generation did not capture all requested layers")
        return {**generated, **receipt}, states

    def generate_at_anchor(self, case, layer=None, delta=None, *, donor=None):
        return self._at_anchor(case, layer, delta, donor=donor)[0]

    def capture_answer(self, case, layers):
        return self._at_anchor(case, capture=layers)[1]

    def margin(self, case):
        return self.generate_at_anchor(case)["first_token_margin"]


if __name__ == "__main__":
    main(CachedAnchorRunner, Path(__file__))
