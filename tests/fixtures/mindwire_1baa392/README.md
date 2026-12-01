# mindwire `1baa392` fixtures (drift test)

Source: `SpirrowGames/spirrow-mindwire`, commit `1baa39257ad3d13b7198fdefa77f9ac48dcef48f`
(merge of mindwire#633). Copied 2026-12-01 by Heisenberg (implementer, T-syntax-units-api) with
`git show 1baa392:<path>` from a mirror of that repository.

| copied into | from path @ 1baa392 | lines | blob sha @ 1baa392 |
|---|---|---|---|
| `mindwire_flatten.py` `ChatMessage` | `src/spirrow_mindwire/lexora/client.py` | 141-146 | `6fd63097af4d85256c0c9bf10bb7aaf1bb702465` |
| `mindwire_flatten.py` `flatten_for_lexora` | `src/spirrow_mindwire/naysayer/gate_input/capacity.py` | 114-121 | `b9807c73558ecd514ff75fe64cd27389c61c538b` |

The message lists in `tests/test_prompt_drift.py::MINDWIRE_FIXTURES` are every `ChatMessage(...)`
literal in mindwire's `tests/` at that commit (found with
`git grep -n "ChatMessage(" 1baa392 -- tests`):

| fixture id | from |
|---|---|
| `capacity-flatten` | `tests/test_gate_input_capacity.py:97` (blob `abdba6452c04b1d161b58a6b49e70f0163509784`) |
| `capacity-ascii-200k` | `tests/test_gate_input_capacity.py:101-102,107` (`_prompt("a" * 200_000)`) |
| `capacity-chars-limit` | `tests/test_gate_input_capacity.py:101-102,116` (`_prompt("a" * WIDENED_PROMPT_MAX_CHARS)`, 400 000) |
| `capacity-japanese-emoji` | `tests/test_gate_input_capacity.py:101-102,126-127` |
| `lexora-client-msgs` | `tests/test_lexora_client.py:61-65` |
| `smoke-critic` | `tests/test_naysayer_lexora_smoke.py:72-73,92-93` |
| `smoke-hi` | `tests/test_naysayer_lexora_smoke.py:114` |

Count asked for by design v2 Obj-1-5 (msg-1209): among these fixtures, a message with no `role`
appears **0** times and a message with `content=None` appears **0** times. Both are therefore
added as Lexora-side tests, with the expected value taken from the copy above:

- `content=None`: the copy gives `[user]\n` (`m.content or ''`); that is the expected prompt.
- no `role`: `ChatMessage` has no default for `role`, so the copy cannot be given such a message
  (it raises `TypeError` at construction, and `flatten_for_lexora` raises `AttributeError` on an
  object without `.role`). The expected value is that exception; mindwire's client always sends
  `{"role": m.role, "content": m.content}` (`client.py:374` @ 1baa392), so no such request comes
  from mindwire, and Lexora's `request_to_prompt` is left unchanged for it.
