"""Lexora's parse API, ``POST /v1/syntax/units`` (spirrow-lexora T-syntax-units-api).

The contract is the module docstring of mindwire's client,
``src/spirrow_mindwire/naysayer/gate_input/syntax_client.py`` at spirrow-mindwire ``1baa392``
(blob ``61a05db0f5e36abbfe84098c2db6ff73ae43041a``). Where this package and that file disagree,
this package is what gets fixed.

What is here so far is only what the contract text and the thread's opening message decide on
their own: the wire types and limits (:mod:`.contract`) and the serialized-body cap
(:mod:`.body_cap`). Unit selection, the worker pool and the route wait for the read-back of the
design v3.x clauses (design v3, msg-1211 Obj-2-1). Nothing here is mounted on the app yet.
"""
